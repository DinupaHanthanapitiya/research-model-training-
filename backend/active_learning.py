"""
Active Learning Module
======================

Research Component: Uncertainty-Based Sample Selection

Purpose:
- Select most informative samples for expert labeling
- Reduce total labeling cost while maintaining accuracy
- Support iterative retraining with newly labeled data

Active Learning Strategies:
1. Uncertainty Sampling: Select samples with highest uncertainty
2. Margin Sampling: Select samples with smallest margin between top-2 classes
3. Entropy Sampling: Select samples with highest entropy
4. Query-by-Committee (optional): Ensemble disagreement

Research Goal:
"Reduce expert labeling cost while maintaining high detection accuracy"
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum
from datetime import datetime
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SamplingStrategy(Enum):
    """Active learning sampling strategies."""
    UNCERTAINTY = "uncertainty"  # Lowest confidence
    MARGIN = "margin"            # Smallest top-2 margin
    ENTROPY = "entropy"          # Highest entropy
    RANDOM = "random"            # Baseline comparison


@dataclass
class QuerySample:
    """
    A sample queried for expert labeling.
    
    Attributes:
        sample_id: Unique identifier
        contract_code: Smart contract source code
        predicted_class: Model's prediction
        confidence: Confidence score
        uncertainty_score: Score used for selection
        queried_at: Timestamp of query
        labeled: Whether expert has labeled
        expert_label: Label provided by expert (if labeled)
        labeled_at: Timestamp of labeling
    """
    sample_id: str
    contract_code: str
    predicted_class: int
    predicted_label: str
    confidence: float
    uncertainty_score: float
    queried_at: str = field(default_factory=lambda: datetime.now().isoformat())
    labeled: bool = False
    expert_label: Optional[int] = None
    expert_label_name: Optional[str] = None
    labeled_at: Optional[str] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for API/storage."""
        return {
            "sample_id": self.sample_id,
            "contract_code": self.contract_code[:500] + "..." if len(self.contract_code) > 500 else self.contract_code,
            "predicted_class": self.predicted_class,
            "predicted_label": self.predicted_label,
            "confidence": round(self.confidence, 4),
            "uncertainty_score": round(self.uncertainty_score, 4),
            "queried_at": self.queried_at,
            "labeled": self.labeled,
            "expert_label": self.expert_label,
            "expert_label_name": self.expert_label_name,
            "labeled_at": self.labeled_at
        }


@dataclass
class ActiveLearningMetrics:
    """Metrics tracking for active learning process."""
    total_samples_seen: int = 0
    total_queries_made: int = 0
    total_labels_received: int = 0
    labeling_cost_saved: float = 0.0  # Percentage
    accuracy_with_al: float = 0.0
    accuracy_without_al: float = 0.0
    
    def to_dict(self) -> Dict:
        return {
            "total_samples_seen": self.total_samples_seen,
            "total_queries_made": self.total_queries_made,
            "total_labels_received": self.total_labels_received,
            "labeling_cost_saved_percent": round(self.labeling_cost_saved * 100, 2),
            "accuracy_with_active_learning": round(self.accuracy_with_al * 100, 2),
            "accuracy_without_active_learning": round(self.accuracy_without_al * 100, 2)
        }


class ActiveLearningManager:
    """
    Active Learning Manager for Smart Contract Vulnerability Detection.
    
    Research Design:
    - Maintains pool of unlabeled samples
    - Uses uncertainty sampling to select informative samples
    - Tracks expert labels and supports iterative retraining
    - Measures labeling cost reduction
    
    Key Methods:
    - compute_uncertainty_scores(): Calculate sample informativeness
    - query_samples(): Select top-k most informative samples
    - submit_expert_label(): Record expert annotations
    - get_newly_labeled_data(): Retrieve data for retraining
    """
    
    # 5-class checkpoint configuration (matches models/solidity_model_colab/class_names.json)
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
        strategy: SamplingStrategy = SamplingStrategy.UNCERTAINTY,
        query_batch_size: int = 10,
        uncertainty_threshold: float = 0.60,
        storage_path: Optional[str] = None
    ):
        """
        Initialize Active Learning Manager.
        
        Args:
            strategy: Sampling strategy to use
            query_batch_size: Number of samples to query per iteration
            uncertainty_threshold: Threshold below which to query
            storage_path: Path to persist query pool
        """
        self.strategy = strategy
        self.query_batch_size = query_batch_size
        self.uncertainty_threshold = uncertainty_threshold
        self.storage_path = Path(storage_path) if storage_path else None
        
        # Query pool: samples waiting for expert labels
        self.query_pool: Dict[str, QuerySample] = {}
        
        # Labeled pool: samples that have been labeled
        self.labeled_pool: Dict[str, QuerySample] = {}
        
        # Metrics tracking
        self.metrics = ActiveLearningMetrics()
        
        # Load existing data if available
        if self.storage_path and self.storage_path.exists():
            self._load_state()
        
        logger.info(
            f"Active Learning Manager initialized with strategy={strategy.value}, "
            f"batch_size={query_batch_size}"
        )
    
    def compute_uncertainty_score(
        self,
        probabilities: np.ndarray,
        strategy: Optional[SamplingStrategy] = None
    ) -> float:
        """
        Compute uncertainty score based on sampling strategy.
        
        Higher score = more uncertain = more informative for labeling.
        
        Args:
            probabilities: Probability distribution from model
            strategy: Override default strategy
            
        Returns:
            Uncertainty score (higher = more uncertain)
        """
        strat = strategy or self.strategy
        probs = np.array(probabilities)
        
        if strat == SamplingStrategy.UNCERTAINTY:
            # 1 - max_prob: higher when less confident
            return float(1.0 - np.max(probs))
        
        elif strat == SamplingStrategy.MARGIN:
            # Small margin = uncertain between classes
            sorted_probs = np.sort(probs)[::-1]
            margin = sorted_probs[0] - sorted_probs[1]
            return float(1.0 - margin)  # Invert: higher = more uncertain
        
        elif strat == SamplingStrategy.ENTROPY:
            # Shannon entropy: higher = more uncertain
            probs_clipped = np.clip(probs, 1e-10, 1.0)
            entropy = -np.sum(probs_clipped * np.log(probs_clipped))
            # Normalize by max entropy (log(num_classes))
            max_entropy = np.log(len(probs))
            return float(entropy / max_entropy)
        
        elif strat == SamplingStrategy.RANDOM:
            return float(np.random.random())
        
        else:
            return float(1.0 - np.max(probs))
    
    def should_query(
        self,
        confidence: float,
        entropy: Optional[float] = None
    ) -> bool:
        """
        Determine if a sample should be queried for expert labeling.
        
        Args:
            confidence: Model confidence score
            entropy: Optional entropy value
            
        Returns:
            True if sample should be queried
        """
        return confidence < self.uncertainty_threshold
    
    def add_to_query_pool(
        self,
        sample_id: str,
        contract_code: str,
        probabilities: np.ndarray,
        predicted_class: int
    ) -> QuerySample:
        """
        Add a sample to the query pool for expert labeling.
        
        Args:
            sample_id: Unique identifier for the sample
            contract_code: Smart contract source code
            probabilities: Model output probabilities
            predicted_class: Model's predicted class
            
        Returns:
            Created QuerySample object
        """
        uncertainty_score = self.compute_uncertainty_score(probabilities)
        confidence = float(np.max(probabilities))
        
        query_sample = QuerySample(
            sample_id=sample_id,
            contract_code=contract_code,
            predicted_class=predicted_class,
            predicted_label=self.CLASS_NAMES.get(predicted_class, "Unknown"),
            confidence=confidence,
            uncertainty_score=uncertainty_score
        )
        
        self.query_pool[sample_id] = query_sample
        self.metrics.total_queries_made += 1
        
        logger.info(
            f"Added sample {sample_id} to query pool "
            f"(uncertainty={uncertainty_score:.3f})"
        )
        
        return query_sample
    
    def query_samples(
        self,
        n_samples: Optional[int] = None
    ) -> List[QuerySample]:
        """
        Get top-n most informative samples for expert labeling.
        
        Samples are ranked by uncertainty score and returned
        in order of informativeness.
        
        Args:
            n_samples: Number of samples to query (default: batch_size)
            
        Returns:
            List of QuerySample objects sorted by uncertainty
        """
        n = n_samples or self.query_batch_size
        
        # Get unlabeled samples from pool
        unlabeled = [
            s for s in self.query_pool.values()
            if not s.labeled
        ]
        
        if not unlabeled:
            logger.info("No unlabeled samples in query pool")
            return []
        
        # Sort by uncertainty score (descending)
        sorted_samples = sorted(
            unlabeled,
            key=lambda x: x.uncertainty_score,
            reverse=True
        )
        
        # Return top-n
        selected = sorted_samples[:n]
        
        logger.info(
            f"Querying {len(selected)} samples for expert labeling "
            f"(pool size: {len(unlabeled)})"
        )
        
        return selected
    
    def submit_expert_label(
        self,
        sample_id: str,
        expert_label: int,
        expert_notes: Optional[str] = None
    ) -> bool:
        """
        Submit expert label for a queried sample.
        
        Args:
            sample_id: ID of the sample to label
            expert_label: Expert-provided class label (0-3)
            expert_notes: Optional expert notes
            
        Returns:
            True if label was recorded successfully
        """
        if sample_id not in self.query_pool:
            logger.warning(f"Sample {sample_id} not found in query pool")
            return False
        
        sample = self.query_pool[sample_id]
        
        if sample.labeled:
            logger.warning(f"Sample {sample_id} already labeled")
            return False
        
        # Update sample with expert label
        sample.labeled = True
        sample.expert_label = expert_label
        sample.expert_label_name = self.CLASS_NAMES.get(expert_label, "Unknown")
        sample.labeled_at = datetime.now().isoformat()
        
        # Move to labeled pool
        self.labeled_pool[sample_id] = sample
        
        # Update metrics
        self.metrics.total_labels_received += 1
        
        logger.info(
            f"Expert label received for {sample_id}: "
            f"{sample.expert_label_name} (predicted: {sample.predicted_label})"
        )
        
        # Save state
        if self.storage_path:
            self._save_state()
        
        return True
    
    def get_newly_labeled_data(
        self,
        since: Optional[str] = None
    ) -> List[Tuple[str, int]]:
        """
        Get newly labeled data for retraining.
        
        Args:
            since: ISO timestamp to filter labels after
            
        Returns:
            List of (contract_code, label) tuples
        """
        labeled_data = []
        
        for sample in self.labeled_pool.values():
            if sample.labeled and sample.expert_label is not None:
                if since is None or (sample.labeled_at and sample.labeled_at > since):
                    labeled_data.append((
                        sample.contract_code,
                        sample.expert_label
                    ))
        
        logger.info(f"Retrieved {len(labeled_data)} newly labeled samples")
        return labeled_data
    
    def get_query_pool_status(self) -> Dict:
        """
        Get current status of the query pool.
        
        Returns:
            Dictionary with pool statistics
        """
        total = len(self.query_pool)
        labeled = sum(1 for s in self.query_pool.values() if s.labeled)
        pending = total - labeled
        
        return {
            "total_in_pool": total,
            "labeled": labeled,
            "pending_labels": pending,
            "labeled_pool_size": len(self.labeled_pool),
            "strategy": self.strategy.value,
            "batch_size": self.query_batch_size
        }
    
    def get_metrics(self) -> Dict:
        """Get active learning metrics."""
        # Calculate cost savings
        if self.metrics.total_samples_seen > 0:
            self.metrics.labeling_cost_saved = 1.0 - (
                self.metrics.total_labels_received / 
                self.metrics.total_samples_seen
            )
        
        return self.metrics.to_dict()
    
    def calculate_labeling_cost_reduction(
        self,
        total_dataset_size: int
    ) -> Dict:
        """
        Calculate labeling cost reduction compared to full labeling.
        
        Args:
            total_dataset_size: Size of full dataset
            
        Returns:
            Cost reduction statistics
        """
        labels_used = self.metrics.total_labels_received
        
        if total_dataset_size == 0:
            return {"error": "Invalid dataset size"}
        
        cost_reduction = 1.0 - (labels_used / total_dataset_size)
        
        return {
            "total_dataset_size": total_dataset_size,
            "labels_requested": labels_used,
            "labels_saved": total_dataset_size - labels_used,
            "cost_reduction_percent": round(cost_reduction * 100, 2),
            "annotation_effort_percent": round((1 - cost_reduction) * 100, 2)
        }
    
    def clear_query_pool(self):
        """Clear the query pool (for testing/reset)."""
        self.query_pool.clear()
        logger.info("Query pool cleared")
    
    def _save_state(self):
        """Persist state to storage."""
        if not self.storage_path:
            return
        
        state = {
            "query_pool": {
                k: v.to_dict() for k, v in self.query_pool.items()
            },
            "labeled_pool": {
                k: v.to_dict() for k, v in self.labeled_pool.items()
            },
            "metrics": self.metrics.to_dict()
        }
        
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.storage_path, 'w') as f:
            json.dump(state, f, indent=2)
    
    def _load_state(self):
        """Load state from storage."""
        if not self.storage_path or not self.storage_path.exists():
            return
        
        try:
            with open(self.storage_path, 'r') as f:
                state = json.load(f)
            logger.info(f"Loaded state from {self.storage_path}")
        except Exception as e:
            logger.error(f"Failed to load state: {e}")

    def export_to_csv(self, output_path: str = "./data/labeling_progress.csv") -> str:
        """
        Export labeled and unlabeled samples to CSV file.
        
        This creates a CSV showing:
        - Sample ID
        - Contract code (truncated)
        - Model prediction
        - Confidence
        - Expert label (if labeled)
        - Status (labeled/unlabeled)
        
        Args:
            output_path: Path to save CSV file
            
        Returns:
            Path to saved CSV file
        """
        import csv
        from pathlib import Path
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        rows = []
        
        # Add samples from query pool (unlabeled waiting for expert)
        for sample_id, sample in self.query_pool.items():
            rows.append({
                "sample_id": sample.sample_id,
                "contract_code": sample.contract_code[:200] + "..." if len(sample.contract_code) > 200 else sample.contract_code,
                "model_prediction": sample.predicted_label,
                "model_confidence": round(sample.confidence, 4),
                "uncertainty_score": round(sample.uncertainty_score, 4),
                "expert_label": sample.expert_label_name if sample.labeled else "",
                "status": "labeled" if sample.labeled else "unlabeled",
                "queried_at": sample.queried_at,
                "labeled_at": sample.labeled_at or ""
            })
        
        # Add samples from labeled pool
        for sample_id, sample in self.labeled_pool.items():
            if sample_id not in self.query_pool:  # Avoid duplicates
                rows.append({
                    "sample_id": sample.sample_id,
                    "contract_code": sample.contract_code[:200] + "..." if len(sample.contract_code) > 200 else sample.contract_code,
                    "model_prediction": sample.predicted_label,
                    "model_confidence": round(sample.confidence, 4),
                    "uncertainty_score": round(sample.uncertainty_score, 4),
                    "expert_label": sample.expert_label_name or "",
                    "status": "labeled",
                    "queried_at": sample.queried_at,
                    "labeled_at": sample.labeled_at or ""
                })
        
        # Write CSV
        if rows:
            with open(output_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            
            logger.info(f"Exported {len(rows)} samples to {output_file}")
        else:
            # Create empty CSV with headers
            with open(output_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "sample_id", "contract_code", "model_prediction", 
                    "model_confidence", "uncertainty_score", "expert_label",
                    "status", "queried_at", "labeled_at"
                ])
            logger.info(f"Created empty CSV at {output_file}")
        
        return str(output_file)
    
    def get_labeling_summary(self) -> Dict:
        """
        Get summary of labeling progress.
        
        Returns:
            Dictionary with labeling statistics
        """
        total_queried = len(self.query_pool)
        labeled_count = sum(1 for s in self.query_pool.values() if s.labeled)
        unlabeled_count = total_queried - labeled_count
        
        # Count by prediction class
        predictions_dist = {}
        for sample in self.query_pool.values():
            label = sample.predicted_label
            predictions_dist[label] = predictions_dist.get(label, 0) + 1
        
        # Count by expert label
        expert_labels_dist = {}
        for sample in self.query_pool.values():
            if sample.labeled and sample.expert_label_name:
                label = sample.expert_label_name
                expert_labels_dist[label] = expert_labels_dist.get(label, 0) + 1
        
        return {
            "total_samples_queried": total_queried,
            "labeled_by_expert": labeled_count,
            "awaiting_expert_label": unlabeled_count,
            "labeling_progress_percent": round(labeled_count / total_queried * 100, 1) if total_queried > 0 else 0,
            "model_predictions_distribution": predictions_dist,
            "expert_labels_distribution": expert_labels_dist
        }


# Singleton instance
_active_learning_instance: Optional[ActiveLearningManager] = None


def get_active_learning_manager(
    strategy: str = "uncertainty",
    batch_size: int = 10,
    threshold: float = 0.60
) -> ActiveLearningManager:
    """
    Get or create Active Learning Manager instance.
    
    Args:
        strategy: Sampling strategy name
        batch_size: Query batch size
        threshold: Uncertainty threshold
        
    Returns:
        ActiveLearningManager instance
    """
    global _active_learning_instance
    
    if _active_learning_instance is None:
        _active_learning_instance = ActiveLearningManager(
            strategy=SamplingStrategy(strategy),
            query_batch_size=batch_size,
            uncertainty_threshold=threshold,
            storage_path="./data/active_learning_state.json"
        )
    
    return _active_learning_instance
