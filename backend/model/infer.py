"""
Inference Module
================

Research Component: Model Inference Pipeline

Purpose:
- Load trained model and perform predictions
- Integrate with decision engine and active learning
- Provide clean API for vulnerability detection

Pipeline:
1. Preprocess contract code
2. Tokenize with CodeBERT tokenizer
3. Get model predictions (probability distribution)
4. Pass to decision engine for final decision
5. Trigger active learning if needed
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import logging
import uuid
from datetime import datetime
import json

from .assbert_model import (
    ASSBertClassifier,
    ASSBertTokenizer,
    create_assbert_model_and_tokenizer as create_model_and_tokenizer
)

# Backward compatibility aliases
CodeBERTVulnerabilityClassifier = ASSBertClassifier
CodeBERTTokenizer = ASSBertTokenizer

# Import decision engine and active learning
import sys
sys.path.append(str(Path(__file__).parent.parent))
from decision_engine import DecisionEngine, DecisionResult, get_decision_engine
from active_learning import ActiveLearningManager, get_active_learning_manager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VulnerabilityInference:
    """
    Vulnerability Inference Pipeline.
    
    Integrates:
    - CodeBERT model for predictions
    - Decision engine for classification decisions
    - Active learning for uncertainty handling
    
    Research Design:
    - Model outputs probability distribution
    - Decision engine makes explicit decisions
    - Active learning handles uncertain cases
    """
    
    # 5-class mapping aligned with the trained model's class_names.json:
    #   {"0": "dangerous delegatecall", "1": "integer overflow",
    #    "2": "reentrancy", "3": "timestamp dependency", "4": "safe"}
    CLASS_NAMES = {
        0: "Dangerous Delegatecall",
        1: "Integer Overflow",
        2: "Reentrancy",
        3: "Timestamp Dependency",
        4: "Safe"
    }
    
    NUM_CLASSES = 5
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        enable_active_learning: bool = True,
        enable_semi_supervised: bool = True
    ):
        """
        Initialize inference pipeline.
        
        Args:
            model_path: Path to trained model checkpoint
            device: Device for inference
            enable_active_learning: Whether to use active learning
            enable_semi_supervised: Whether to use semi-supervised mode
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self.enable_active_learning = enable_active_learning
        self.enable_semi_supervised = enable_semi_supervised
        self.using_colab_head_model = False
        self.colab_classifier_head = None
        
        # Initialize model and tokenizer with checkpoint-aligned class count.
        self.model, self.tokenizer = create_model_and_tokenizer(
            num_classes=self.NUM_CLASSES,
            device=self.device
        )
        
        # Track whether trained weights loaded successfully
        self.model_loaded = False
        
        # Load trained weights if available
        if model_path and Path(model_path).exists():
            self._load_model(model_path)

        # Synchronize class names with the decision engine using the
        # authoritative checkpoint labels (normalized to Title Case).
        self.decision_engine = get_decision_engine(
            class_names=self.CLASS_NAMES
        )
        
        # Initialize active learning manager
        self.active_learning = get_active_learning_manager() \
            if enable_active_learning else None
        
        # Set model to eval mode
        self.model.eval()
        
        # Inference statistics
        self.stats = {
            "total_inferences": 0,
            "auto_accepted": 0,
            "manual_review": 0,
            "active_learning_triggered": 0,
            "by_class": {name: 0 for name in self.CLASS_NAMES.values()}
        }
        
        # Analysis history (in-memory storage)
        self.analysis_history = []
        self.max_history_size = 1000  # Keep last 1000 analyses
        
        logger.info(
            f"Inference pipeline initialized on {self.device}, "
            f"AL={enable_active_learning}, SSL={enable_semi_supervised}"
        )
    
    def _load_model(self, path: str):
        """Load model checkpoint."""
        try:
            checkpoint = torch.load(path, map_location=self.device)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["model_state_dict"])
                num_classes = int(checkpoint.get("num_classes", self.NUM_CLASSES))
                self.NUM_CLASSES = num_classes

                # ── Priority 1: read authoritative class_names.json from checkpoint dir ──
                class_names_path = Path(path).parent / "class_names.json"
                if class_names_path.exists():
                    with open(class_names_path, "r", encoding="utf-8") as f:
                        raw = json.load(f)
                    import re
                    def _clean(v: str) -> str:
                        name = v.strip().rstrip("/").rstrip("\\").split("/")[-1].split("\\")[-1]
                        name = re.sub(r"\s*\([^)]*\)\s*$", "", name).strip()
                        return name.title()
                    self.CLASS_NAMES = {int(k): _clean(str(v)) for k, v in raw.items()}
                    logger.info(f"Class names loaded from {class_names_path}: {self.CLASS_NAMES}")
                elif num_classes == 4:
                    # ── Fallback: hardcoded 4-class order ──
                    self.CLASS_NAMES = {
                        0: "Dangerous Delegatecall",
                        1: "Integer Overflow",
                        2: "Reentrancy",
                        3: "Timestamp Dependency"
                    }
                else:
                    # ── Fallback: hardcoded 5-class order (matches models/solidity_model_colab) ──
                    self.CLASS_NAMES = {
                        0: "Dangerous Delegatecall",
                        1: "Integer Overflow",
                        2: "Reentrancy",
                        3: "Timestamp Dependency",
                        4: "Safe"
                    }

                self.model_loaded = True
                self.using_colab_head_model = False
                logger.info(f"Loaded ASSBert checkpoint from {path} ({num_classes} classes)")
            elif isinstance(checkpoint, dict) and all(str(k).startswith("net.") for k in checkpoint.keys()):
                # Colab-exported classifier head format:
                # net.0 (768->256), net.3 (256->128), net.6 (128->num_classes)
                out_features = int(checkpoint["net.6.weight"].shape[0])
                converted_state_dict = {
                    str(k).replace("net.", "", 1): v for k, v in checkpoint.items()
                }
                self.colab_classifier_head = nn.Sequential(
                    nn.Linear(768, 256),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(256, 128),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(128, out_features)
                ).to(self.device)
                self.colab_classifier_head.load_state_dict(converted_state_dict)
                self.colab_classifier_head.eval()

                class_names_path = Path(path).parent / "class_names.json"
                if class_names_path.exists():
                    with open(class_names_path, "r", encoding="utf-8") as f:
                        raw = json.load(f)
                    def _clean_class_name(raw_val: str) -> str:
                        import re
                        name = raw_val.strip().rstrip("/").rstrip("\\").split("/")[-1].split("\\")[-1]
                        name = re.sub(r"\s*\([^)]*\)\s*$", "", name).strip()
                        return name.title()
                    self.CLASS_NAMES = {
                        int(k): _clean_class_name(str(v)) for k, v in raw.items()
                    }
                else:
                    self.CLASS_NAMES = {i: f"Class_{i}" for i in range(out_features)}

                self.NUM_CLASSES = out_features
                self.model_loaded = True
                self.using_colab_head_model = True
                logger.info(f"Loaded Colab classifier-head checkpoint from {path}")
            else:
                raise ValueError("Unsupported checkpoint format")
        except Exception as e:
            self.model_loaded = False
            logger.warning(f"Could not load model from {path}: {e}")
            logger.info("Using base CodeBERT weights")

    def _get_class_index_by_name(self, target: str) -> Optional[int]:
        """Find class index by label text for robust mapping across checkpoints."""
        t = target.lower()
        for idx, name in self.CLASS_NAMES.items():
            n = str(name).lower()
            if t in n:
                return idx
        return None
    
    def preprocess(self, contract_code: str) -> str:
        """
        Preprocess smart contract code.
        
        Args:
            contract_code: Raw Solidity source code
            
        Returns:
            Cleaned code string
        """
        # Remove excessive whitespace
        lines = contract_code.strip().split('\n')
        cleaned = [line.strip() for line in lines if line.strip()]
        return ' '.join(cleaned)
    
    def _detect_vulnerability_keywords(self, code: str) -> Dict[str, float]:
        """
        Detect vulnerability-specific keywords in code.
        
        Returns confidence boosters for each vulnerability type based on 
        keyword presence. This helps correct model misclassifications.
        """
        if self.using_colab_head_model:
            return {}

        code_lower = code.lower()
        boosters = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
        
        # --- Delegatecall detection (class 0) ---
        delegatecall_patterns = [
            '.delegatecall(', 'delegatecall(', '.delegatecall{',
            '.delegatecall {', 'delegatecall('
        ]
        has_delegatecall = any(p in code_lower for p in delegatecall_patterns)
        
        if has_delegatecall:
            boosters[0] = 0.8
            boosters[1] = -0.3
            boosters[2] = -0.3
            boosters[4] = -0.3
        
        # --- Timestamp dependency detection (class 4) ---
        timestamp_patterns = [
            'block.timestamp', 'block.number', 'now',
            'block.difficulty', 'block.coinbase'
        ]
        timestamp_hits = sum(1 for p in timestamp_patterns if p in code_lower)
        # Check if real reentrancy call patterns exist (not .send/.transfer)
        real_reentrancy_calls = ['.call{value:', '.call.value(', 'msg.sender.call']
        has_real_reent = any(p in code_lower for p in real_reentrancy_calls)
        if timestamp_hits > 0 and not has_delegatecall:
            if has_real_reent:
                # Both timestamp and reentrancy present - modest boost
                boosters[4] = min(0.2 + timestamp_hits * 0.1, 0.4)
            else:
                # Timestamp is the dominant vulnerability signal
                boosters[4] = min(0.5 + timestamp_hits * 0.2, 0.85)
                boosters[0] = min(boosters[0], -0.4)
                boosters[1] = min(boosters[1], -0.2)
        
        # --- Integer overflow patterns (class 1) ---
        has_safemath = 'safemath' in code_lower or 'using safemath' in code_lower
        overflow_patterns = ['*=', '+=', '-=', '**', 'uint256', 'uint8']
        overflow_ctx_patterns = [
            'overflow', 'underflow', 'wraparound',
            'max_uint', 'type(uint'
        ]
        overflow_hits = sum(1 for p in overflow_patterns if p in code_lower)
        overflow_ctx = sum(1 for p in overflow_ctx_patterns if p in code_lower)
        
        if not has_safemath and (overflow_hits >= 2 or overflow_ctx >= 1):
            boost = min(0.2 + overflow_hits * 0.1 + overflow_ctx * 0.15, 0.6)
            if not has_delegatecall:
                boosters[1] = boost
        
        # --- Reentrancy patterns (class 2) ---
        # NOTE: .send() and .transfer() are gas-limited (2300) = safe from reentrancy
        # Only .call{value:} is actually vulnerable to reentrancy
        if not has_delegatecall:
            reentrancy_patterns = [
                '.call{value:', '.call.value(', '.call{value :',
                'msg.sender.call'
            ]
            reentrancy_ctx = ['withdraw', 'reentrancy', 'reentrant', 'mutex', 'lock']
            reent_hits = sum(1 for p in reentrancy_patterns if p in code_lower)
            reent_ctx = sum(1 for p in reentrancy_ctx if p in code_lower)
            
            if reent_hits > 0 or reent_ctx >= 2:
                boost = min(0.3 + reent_hits * 0.15 + reent_ctx * 0.1, 0.7)
                boosters[2] = boost
                # Suppress others when reentrancy is clear
                if reent_hits >= 1 and reent_ctx >= 1:
                    boosters[1] = min(boosters[1], -0.15)
                    boosters[4] = min(boosters[4], -0.15)
        
        return boosters
    
    def _validate_prediction(self, code: str, predicted_class: int, probabilities: np.ndarray) -> Tuple[int, np.ndarray]:
        """
        Cross-validate the model prediction against strong code patterns.
        
        If the code has unambiguous vulnerability markers (e.g., delegatecall keyword)
        but the model predicts something else, override to the correct class.
        This compensates for an incompletely trained model.
        """
        code_lower = code.lower()
        
        # Strong override: delegatecall keyword present but not predicted as class 0
        delegatecall_kw = ['.delegatecall(', 'delegatecall(', '.delegatecall{']
        if any(p in code_lower for p in delegatecall_kw) and predicted_class != 0:
            logger.debug(f"Override: delegatecall detected, switching from class {predicted_class} to 0")
            probabilities = probabilities.copy()
            probabilities[0] = max(probabilities[0], 0.65)
            probabilities = probabilities / probabilities.sum()
            predicted_class = 0
        
        # Strong override: clear external call pattern (.call{value:) with state change after
        call_value = ['.call{value:', '.call.value(', 'msg.sender.call']
        has_external_call = any(p in code_lower for p in call_value)
        has_state_after = False
        if has_external_call:
            # Check if state change happens after external call (reentrancy pattern)
            for pattern in call_value:
                pos = code_lower.find(pattern)
                if pos >= 0:
                    after_call = code_lower[pos:]
                    state_change_kw = ['balance', '=', 'balances[', 'mapping']
                    if any(kw in after_call for kw in state_change_kw):
                        has_state_after = True
                        break
        
        if has_external_call and has_state_after and predicted_class != 2:
            if not any(p in code_lower for p in delegatecall_kw):
                logger.debug(f"Override: reentrancy pattern detected, switching from class {predicted_class} to 2")
                probabilities = probabilities.copy()
                probabilities[2] = max(probabilities[2], 0.60)
                probabilities = probabilities / probabilities.sum()
                predicted_class = 2
        
        # Strong override: timestamp/block dependency with no real external call vulnerability
        timestamp_kw = ['block.timestamp', 'block.number']
        has_timestamp = any(p in code_lower for p in timestamp_kw)
        if has_timestamp and predicted_class != 4:
            # Only override if there's no stronger competing pattern
            has_delegatecall_here = any(p in code_lower for p in delegatecall_kw)
            if not has_external_call and not has_delegatecall_here:
                logger.debug(f"Override: timestamp dependency detected, switching from class {predicted_class} to 4")
                probabilities = probabilities.copy()
                probabilities[4] = max(probabilities[4], 0.65)
                probabilities = probabilities / probabilities.sum()
                predicted_class = 4
        
        return predicted_class, probabilities
    
    def predict(
        self,
        contract_code: str,
        return_all_probs: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Get raw model predictions.
        
        Args:
            contract_code: Smart contract source code
            return_all_probs: Return full probability distribution
            
        Returns:
            Dictionary with logits, probabilities, predicted class
        """
        # Preprocess and tokenize
        cleaned_code = self.preprocess(contract_code)
        encoded = self.tokenizer.tokenize(cleaned_code)
        
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        
        # Get model output
        with torch.no_grad():
            if self.using_colab_head_model and self.colab_classifier_head is not None:
                encoder_outputs = self.model.encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                cls_embedding = encoder_outputs.last_hidden_state[:, 0, :]
                logits = self.colab_classifier_head(cls_embedding)
                probs = torch.softmax(logits, dim=-1)
                probabilities = probs.cpu().numpy()[0]
                outputs = {"embeddings": cls_embedding}
            else:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_embeddings=True
                )
                probabilities = outputs["probabilities"].cpu().numpy()[0]
        
        # Removed hardcoded keyword boosters and pattern validations
        # because they force an artificial imbalance (e.g. predicting
        # Reentrancy indiscriminately on generic code features)
        # and hide the true output of the trained model.
        
        predicted_class = int(np.argmax(probabilities))
        
        confidence = float(probabilities[predicted_class])
        
        return {
            "probabilities": probabilities,
            "predicted_class": predicted_class,
            "predicted_label": self.CLASS_NAMES.get(predicted_class, "Unknown"),
            "confidence": confidence,
            "embeddings": outputs.get("embeddings"),
            "model_reliable": self.model_loaded
        }
    
    def analyze_contract(
        self,
        contract_code: str,
        contract_id: Optional[str] = None,
        use_semi_supervised: bool = True,
        use_active_learning: bool = True
    ) -> Dict:
        """
        Main analysis function - full pipeline.
        
        This is the primary API endpoint handler.
        
        Pipeline:
        1. Get model predictions
        2. Process through decision engine
        3. Handle active learning if triggered
        
        Args:
            contract_code: Smart contract source code
            contract_id: Optional unique identifier
            use_semi_supervised: Apply semi-supervised enhancements
            use_active_learning: Enable active learning
            
        Returns:
            Complete analysis result
        """
        # Generate ID if not provided
        if not contract_id:
            contract_id = str(uuid.uuid4())[:8]
        
        # Step 1: Get model predictions
        predictions = self.predict(contract_code)
        probabilities = predictions["probabilities"]
        
        # Step 2: Process through decision engine (EXPLICIT COMPONENT)
        decision_result = self.decision_engine.process(
            probabilities=probabilities,
            contract_id=contract_id
        )
        
        # Step 3: Handle active learning if triggered
        active_learning_info = None
        if (use_active_learning and 
            self.enable_active_learning and 
            self.active_learning and
            decision_result.active_learning_triggered):
            
            # Add to query pool
            query_sample = self.active_learning.add_to_query_pool(
                sample_id=contract_id,
                contract_code=contract_code,
                probabilities=probabilities,
                predicted_class=decision_result.predicted_class
            )
            
            active_learning_info = {
                "triggered": True,
                "sample_id": contract_id,
                "uncertainty_score": query_sample.uncertainty_score,
                "message": "Sample added to active learning queue for expert review"
            }
            
            self.stats["active_learning_triggered"] += 1
        
        # Update statistics
        self.stats["total_inferences"] += 1
        self.stats["by_class"][decision_result.predicted_label] += 1
        
        if decision_result.decision_outcome == "auto_accept":
            self.stats["auto_accepted"] += 1
        elif decision_result.decision_outcome == "manual_review":
            self.stats["manual_review"] += 1
        
        # Determine technology used
        technologies_used = []
        if use_semi_supervised and self.enable_semi_supervised:
            technologies_used.append("Semi-Supervised Learning")
        if use_active_learning and self.enable_active_learning:
            technologies_used.append("Active Learning")
        
        # Build complete response
        result = {
            "contract_id": contract_id,
            "timestamp": datetime.now().isoformat(),
            
            # Prediction results
            "prediction": {
                "vulnerability_type": decision_result.predicted_label,
                "class_index": decision_result.predicted_class,
                "confidence_score": decision_result.confidence_score,
                "probabilities": decision_result.probabilities
            },
            
            # Decision engine output (EXPLICIT)
            "decision": {
                "outcome": decision_result.decision_outcome,
                "risk_level": decision_result.risk_level,
                "explanation": decision_result.explanation,
                "uncertainty": {
                    "entropy": decision_result.uncertainty_entropy,
                    "margin": decision_result.uncertainty_margin
                }
            },
            
            # Active learning status
            "active_learning": active_learning_info or {
                "triggered": False,
                "message": "High confidence prediction - no expert review needed"
            },
            
            # Technology info
            "technology": {
                "model": "CodeBERT",
                "techniques": technologies_used,
                "device": self.device
            }
        }
        
        logger.info(
            f"Contract {contract_id}: {decision_result.predicted_label} "
            f"(conf={decision_result.confidence_score:.2%}, "
            f"decision={decision_result.decision_outcome})"
        )
        
        # Store in history
        history_entry = {
            "timestamp": result["timestamp"],
            "contract_id": contract_id,
            "prediction": decision_result.predicted_label,
            "confidence": decision_result.confidence_score,
            "risk_level": decision_result.risk_level,
            "decision_outcome": decision_result.decision_outcome,
            "explanation": decision_result.explanation,
            "code_length": len(contract_code),
            "technology_used": ", ".join(technologies_used) if technologies_used else "Supervised"
        }
        self.analysis_history.append(history_entry)
        
        # Trim history if needed
        if len(self.analysis_history) > self.max_history_size:
            self.analysis_history = self.analysis_history[-self.max_history_size:]
        
        return result
    
    def analyze_batch(
        self,
        contracts: List[str],
        contract_ids: Optional[List[str]] = None,
        use_semi_supervised: bool = True,
        use_active_learning: bool = True
    ) -> Dict:
        """
        Analyze multiple contracts.
        
        Args:
            contracts: List of contract source codes
            contract_ids: Optional list of IDs
            use_semi_supervised: Apply semi-supervised enhancements
            use_active_learning: Enable active learning
            
        Returns:
            Batch analysis results
        """
        results = []
        al_candidates = []
        
        for i, code in enumerate(contracts):
            contract_id = contract_ids[i] if contract_ids else None
            result = self.analyze_contract(
                contract_code=code,
                contract_id=contract_id,
                use_semi_supervised=use_semi_supervised,
                use_active_learning=use_active_learning
            )
            results.append(result)
            
            if result["active_learning"]["triggered"]:
                al_candidates.append(result["contract_id"])
        
        # Aggregate statistics
        class_counts = {}
        confidence_sum = 0
        
        for r in results:
            vuln_type = r["prediction"]["vulnerability_type"]
            class_counts[vuln_type] = class_counts.get(vuln_type, 0) + 1
            confidence_sum += r["prediction"]["confidence_score"]
        
        return {
            "batch_size": len(contracts),
            "results": results,
            "summary": {
                "vulnerability_distribution": class_counts,
                "average_confidence": confidence_sum / len(contracts),
                "active_learning_candidates": len(al_candidates),
                "candidate_ids": al_candidates
            },
            "technology": {
                "semi_supervised": use_semi_supervised,
                "active_learning": use_active_learning
            }
        }
    
    def get_statistics(self) -> Dict:
        """Get inference statistics."""
        return {
            "inference_stats": self.stats,
            "decision_thresholds": {
                "high_confidence": self.decision_engine.high_confidence_threshold,
                "low_confidence": self.decision_engine.low_confidence_threshold
            },
            "active_learning": self.active_learning.get_metrics() \
                if self.active_learning else None
        }
    
    def get_history(self, limit: int = 100) -> List[Dict]:
        """Get analysis history."""
        return self.analysis_history[-limit:] if limit else self.analysis_history
    
    def clear_history(self):
        """Clear analysis history."""
        self.analysis_history = []
    
    def update_decision_thresholds(
        self,
        high_confidence: Optional[float] = None,
        low_confidence: Optional[float] = None
    ):
        """Update decision engine thresholds."""
        self.decision_engine.update_thresholds(
            high_confidence=high_confidence,
            low_confidence=low_confidence
        )


# Singleton instance
_inference_instance: Optional[VulnerabilityInference] = None


def get_inference_engine(
    model_path: Optional[str] = None,
    enable_active_learning: bool = True,
    enable_semi_supervised: bool = True
) -> VulnerabilityInference:
    """
    Get or create inference engine instance.
    
    Args:
        model_path: Path to model checkpoint
        enable_active_learning: Enable AL
        enable_semi_supervised: Enable SSL
        
    Returns:
        VulnerabilityInference instance
    """
    global _inference_instance
    
    if _inference_instance is None:
        _inference_instance = VulnerabilityInference(
            model_path=model_path,
            enable_active_learning=enable_active_learning,
            enable_semi_supervised=enable_semi_supervised
        )
    
    return _inference_instance
