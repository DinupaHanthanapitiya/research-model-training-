"""
Decision Engine Module
======================

Research Component: Explicit Decision Layer (MANDATORY COMPONENT)

Purpose:
- Separate decision logic from model prediction
- Compute confidence metrics and uncertainty measures
- Make explainable decisions based on configurable thresholds
- Trigger active learning when appropriate

Decision Flow:
1. Receive class probabilities from model
2. Compute confidence score (max probability)
3. Compute uncertainty (entropy or margin)
4. Apply decision rules:
   - High confidence → AUTO_ACCEPT
   - Medium confidence → MANUAL_REVIEW
   - Low confidence → ACTIVE_LEARNING_TRIGGER

This module is EXPLICITLY SEPARATE from the model as per research requirements.
"""

import numpy as np
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _normalize_class_names(class_names: dict) -> dict:
    """
    Normalize class names to Title Case for consistency.

    Handles both dict and string keys, and strips path artefacts
    (e.g. "./Dataset/reentrancy (RE)/" → "Reentrancy").
    """
    import re
    normalized = {}
    for key, name in class_names.items():
        idx = int(key) if isinstance(key, str) else key
        # Strip folder-style paths and parenthetical suffixes
        clean = str(name).strip().rstrip("/").rstrip("\\")
        clean = clean.split("/")[-1].split("\\")[-1]
        clean = re.sub(r"\s*\([^)]*\)\s*$", "", clean).strip()
        # Title Case each word
        normalized[idx] = " ".join(word.capitalize() for word in clean.split())
    return normalized


class DecisionOutcome(Enum):
    """
    Possible decision outcomes from the decision engine.
    
    Research Design:
    - AUTO_ACCEPT: High confidence prediction, no expert needed
    - MANUAL_REVIEW: Medium confidence, expert should verify
    - ACTIVE_LEARNING_TRIGGER: Low confidence, add to AL query pool
    """
    AUTO_ACCEPT = "auto_accept"
    MANUAL_REVIEW = "manual_review"
    ACTIVE_LEARNING_TRIGGER = "active_learning_trigger"


class RiskLevel(Enum):
    """
    Risk level classification for vulnerability detection.
    """
    SAFE = "safe"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class DecisionResult:
    """
    Complete decision output from the decision engine.
    
    Attributes:
        predicted_class: Predicted vulnerability class index
        predicted_label: Human-readable vulnerability name
        confidence_score: Maximum probability (0-1)
        uncertainty_entropy: Shannon entropy of distribution
        uncertainty_margin: Difference between top-2 probabilities
        risk_level: Assessed risk level
        decision_outcome: Final decision (accept/review/AL)
        active_learning_triggered: Whether AL should be triggered
        probabilities: Full probability distribution
        explanation: Human-readable explanation of decision
    """
    predicted_class: int
    predicted_label: str
    confidence_score: float
    uncertainty_entropy: float
    uncertainty_margin: float
    risk_level: str
    decision_outcome: str
    active_learning_triggered: bool
    probabilities: Dict[str, float]
    explanation: str
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for API response."""
        return {
            "predicted_class": self.predicted_class,
            "predicted_label": self.predicted_label,
            "confidence_score": round(self.confidence_score, 4),
            "uncertainty": {
                "entropy": round(self.uncertainty_entropy, 4),
                "margin": round(self.uncertainty_margin, 4)
            },
            "risk_level": self.risk_level,
            "decision_outcome": self.decision_outcome,
            "active_learning_triggered": self.active_learning_triggered,
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
            "explanation": self.explanation
        }


class DecisionEngine:
    """
    Explicit Decision Component for Vulnerability Detection.
    
    Research Requirements:
    - MUST be separate from the model
    - MUST compute confidence and uncertainty
    - MUST provide explainable decisions
    - MUST support configurable thresholds
    
    Thresholds (Configurable):
    - High confidence: >= 0.85 → Auto-accept
    - Medium confidence: 0.60 - 0.85 → Manual review
    - Low confidence: < 0.60 → Trigger active learning
    
    5-class checkpoint configuration:
    - 0: Dangerous Delegatecall
    - 1: Integer Overflow
    - 2: Reentrancy
    - 3: Timestamp Dependency
    - 4: Safe
    """
    
    # Canonical 5-class checkpoint configuration used by inference/model artifacts.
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
        high_confidence_threshold: float = 0.85,
        low_confidence_threshold: float = 0.60,
        entropy_threshold: float = 1.0,
        num_classes: int = 5,
        class_names: dict = None  # Optional: pass checkpoint-sourced label mapping
    ):
        """
        Initialize decision engine with configurable thresholds.

        Args:
            high_confidence_threshold: Above this → auto-accept
            low_confidence_threshold: Below this → active learning
            entropy_threshold: High entropy also triggers AL
            num_classes: Number of vulnerability classes
            class_names: Optional custom class names loaded from checkpoint;
                         will be normalized to Title Case automatically.
        """
        self.high_confidence_threshold = high_confidence_threshold
        self.low_confidence_threshold = low_confidence_threshold
        self.entropy_threshold = entropy_threshold
        self.num_classes = num_classes

        # Apply checkpoint-sourced class names if provided (normalized)
        if class_names:
            self.CLASS_NAMES = _normalize_class_names(class_names)

        logger.info(
            f"Decision Engine initialized with thresholds: "
            f"high={high_confidence_threshold}, low={low_confidence_threshold}, "
            f"num_classes={num_classes}"
        )
        logger.info(f"Active class names: {self.CLASS_NAMES}")
    
    def compute_entropy(self, probabilities: np.ndarray) -> float:
        """
        Compute Shannon entropy of probability distribution.
        
        Higher entropy = more uncertainty = less confident model.
        
        Formula: H(p) = -Σ p_i * log(p_i)
        
        Args:
            probabilities: Probability distribution array
            
        Returns:
            Entropy value (0 = certain, higher = uncertain)
        """
        # Avoid log(0) by clipping
        probs = np.clip(probabilities, 1e-10, 1.0)
        entropy = -np.sum(probs * np.log(probs))
        return float(entropy)
    
    def compute_margin(self, probabilities: np.ndarray) -> float:
        """
        Compute margin between top-2 probabilities.
        
        Smaller margin = model is uncertain between classes.
        
        Args:
            probabilities: Probability distribution array
            
        Returns:
            Margin value (0-1, higher = more confident)
        """
        sorted_probs = np.sort(probabilities)[::-1]
        if len(sorted_probs) >= 2:
            margin = sorted_probs[0] - sorted_probs[1]
        else:
            margin = sorted_probs[0]
        return float(margin)
    
    def assess_risk_level(
        self,
        predicted_class: int,
        confidence: float
    ) -> RiskLevel:
        """
        Assess risk level based on prediction and confidence.
        
        5-class vulnerability mapping:
        0: Dangerous Delegatecall (Critical)
        1: Integer Overflow (High)
        2: Reentrancy (Critical)
        3: Timestamp Dependency (Medium)
        4: Safe (Safe)
        
        Args:
            predicted_class: Predicted vulnerability class
            confidence: Confidence score
            
        Returns:
            RiskLevel enum value
        """
        label = str(self.CLASS_NAMES.get(predicted_class, "")).lower()
        is_safe = "safe" in label and "unsafe" not in label
        is_critical = "reentrancy" in label or "delegatecall" in label
        is_high = "overflow" in label
        is_medium = "timestamp" in label
        
        if confidence >= self.high_confidence_threshold:
            if is_safe:
                return RiskLevel.SAFE
            if is_critical:
                return RiskLevel.CRITICAL
            elif is_high:
                return RiskLevel.HIGH
            elif is_medium:
                return RiskLevel.MEDIUM
            else:
                return RiskLevel.LOW
        elif confidence >= self.low_confidence_threshold:
            return RiskLevel.MEDIUM
        else:
            return RiskLevel.LOW  # Low confidence = uncertain
    
    def make_decision(
        self,
        confidence: float,
        entropy: float,
        margin: float
    ) -> Tuple[DecisionOutcome, str]:
        """
        Make decision based on confidence and uncertainty metrics.
        
        Decision Rules:
        1. High confidence (≥0.85) AND low entropy → AUTO_ACCEPT
        2. Low confidence (<0.60) OR high entropy → ACTIVE_LEARNING
        3. Otherwise → MANUAL_REVIEW
        
        Args:
            confidence: Max probability
            entropy: Shannon entropy
            margin: Top-2 margin
            
        Returns:
            Tuple of (DecisionOutcome, explanation_string)
        """
        # Rule 1: High confidence prediction
        if confidence >= self.high_confidence_threshold:
            if entropy < self.entropy_threshold:
                explanation = (
                    f"High confidence ({confidence:.1%}) with low uncertainty "
                    f"(entropy={entropy:.3f}). Prediction auto-accepted."
                )
                return DecisionOutcome.AUTO_ACCEPT, explanation
            else:
                explanation = (
                    f"High confidence ({confidence:.1%}) but high entropy "
                    f"({entropy:.3f}). Requires manual review."
                )
                return DecisionOutcome.MANUAL_REVIEW, explanation
        
        # Rule 2: Low confidence prediction → Active Learning
        if confidence < self.low_confidence_threshold:
            explanation = (
                f"Low confidence ({confidence:.1%}) below threshold "
                f"({self.low_confidence_threshold:.1%}). "
                f"Triggered active learning for expert labeling."
            )
            return DecisionOutcome.ACTIVE_LEARNING_TRIGGER, explanation
        
        # Rule 3: Medium confidence → Manual Review
        if margin < 0.2:
            explanation = (
                f"Medium confidence ({confidence:.1%}) with small margin "
                f"({margin:.3f}) between top classes. Manual review recommended."
            )
        else:
            explanation = (
                f"Medium confidence ({confidence:.1%}). "
                f"Manual expert review recommended for verification."
            )
        return DecisionOutcome.MANUAL_REVIEW, explanation
    
    def process(
        self,
        probabilities: np.ndarray,
        contract_id: Optional[str] = None
    ) -> DecisionResult:
        """
        Main processing function for the decision engine.
        
        This is the primary interface called by the inference pipeline.
        
        Args:
            probabilities: Model output probability distribution (5 classes)
            contract_id: Optional identifier for logging
            
        Returns:
            Complete DecisionResult with all metrics and decision
        """
        # Ensure numpy array
        if not isinstance(probabilities, np.ndarray):
            probabilities = np.array(probabilities)
        
        # Normalize if needed
        probabilities = probabilities / probabilities.sum()
        
        # Compute metrics
        predicted_class = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_class])
        entropy = self.compute_entropy(probabilities)
        margin = self.compute_margin(probabilities)
        
        # Get class name
        predicted_label = self.CLASS_NAMES.get(predicted_class, "Unknown")
        
        # Assess risk
        risk_level = self.assess_risk_level(predicted_class, confidence)
        
        # Make decision
        decision_outcome, explanation = self.make_decision(
            confidence, entropy, margin
        )
        
        # Build probability dictionary (handle variable number of classes)
        prob_dict = {}
        for i in range(len(probabilities)):
            class_name = self.CLASS_NAMES.get(i, f"Class_{i}")
            prob_dict[class_name] = float(probabilities[i])
        
        # Create result
        result = DecisionResult(
            predicted_class=predicted_class,
            predicted_label=predicted_label,
            confidence_score=confidence,
            uncertainty_entropy=entropy,
            uncertainty_margin=margin,
            risk_level=risk_level.value,
            decision_outcome=decision_outcome.value,
            active_learning_triggered=(
                decision_outcome == DecisionOutcome.ACTIVE_LEARNING_TRIGGER
            ),
            probabilities=prob_dict,
            explanation=explanation
        )
        
        # Log decision
        if contract_id:
            logger.info(
                f"Contract {contract_id}: {predicted_label} "
                f"(conf={confidence:.2%}, decision={decision_outcome.value})"
            )
        
        return result
    
    def batch_process(
        self,
        probabilities_batch: np.ndarray,
        contract_ids: Optional[List[str]] = None
    ) -> List[DecisionResult]:
        """
        Process a batch of predictions.
        
        Args:
            probabilities_batch: Array of shape (batch_size, num_classes)
            contract_ids: Optional list of identifiers
            
        Returns:
            List of DecisionResult objects
        """
        results = []
        
        for i, probs in enumerate(probabilities_batch):
            contract_id = contract_ids[i] if contract_ids else None
            result = self.process(probs, contract_id)
            results.append(result)
        
        return results
    
    def get_active_learning_candidates(
        self,
        results: List[DecisionResult]
    ) -> List[int]:
        """
        Extract indices of samples that triggered active learning.
        
        Args:
            results: List of DecisionResult objects
            
        Returns:
            List of indices for AL candidates
        """
        return [
            i for i, r in enumerate(results)
            if r.active_learning_triggered
        ]
    
    def update_thresholds(
        self,
        high_confidence: Optional[float] = None,
        low_confidence: Optional[float] = None,
        entropy: Optional[float] = None
    ):
        """
        Update decision thresholds dynamically.
        
        This allows threshold tuning based on research experiments.
        
        Args:
            high_confidence: New high confidence threshold
            low_confidence: New low confidence threshold
            entropy: New entropy threshold
        """
        if high_confidence is not None:
            self.high_confidence_threshold = high_confidence
        if low_confidence is not None:
            self.low_confidence_threshold = low_confidence
        if entropy is not None:
            self.entropy_threshold = entropy
            
        logger.info(
            f"Thresholds updated: high={self.high_confidence_threshold}, "
            f"low={self.low_confidence_threshold}, entropy={self.entropy_threshold}"
        )


# Singleton instance for API use
_decision_engine_instance: Optional[DecisionEngine] = None


def get_decision_engine(
    high_confidence: float = 0.85,
    low_confidence: float = 0.60,
    entropy: float = 1.0,
    class_names: dict = None
) -> DecisionEngine:
    """
    Get or create decision engine instance.

    Args:
        high_confidence: High confidence threshold
        low_confidence: Low confidence threshold
        entropy: Entropy threshold
        class_names: Optional checkpoint-sourced label mapping (normalized automatically)

    Returns:
        DecisionEngine instance
    """
    global _decision_engine_instance

    if _decision_engine_instance is None:
        _decision_engine_instance = DecisionEngine(
            high_confidence_threshold=high_confidence,
            low_confidence_threshold=low_confidence,
            entropy_threshold=entropy,
            class_names=class_names
        )
    elif class_names is not None:
        # Re-sync class names if a new mapping is provided after first init
        _decision_engine_instance.CLASS_NAMES = _normalize_class_names(class_names)
        logger.info(f"Decision engine class names updated: {_decision_engine_instance.CLASS_NAMES}")

    return _decision_engine_instance
