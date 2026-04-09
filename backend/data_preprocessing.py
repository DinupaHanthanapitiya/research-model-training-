"""
Data Preprocessing Module with SMOTE Integration
=================================================

Research Component: Handling Imbalanced Dataset

Purpose:
- Load and preprocess smart contract vulnerability dataset
- Apply SMOTE to balance minority classes
- Split data into train/test sets properly
- Handle text data with TF-IDF for SMOTE compatibility

Key Innovation:
    SMOTE cannot directly work with text data. We use two approaches:
    1. TF-IDF vectorization for SMOTE application
    2. After SMOTE, map back to augmented training indices
    
Dataset Classes (4 vulnerability types from balanced 10k SMOTE dataset):
    - 0: Reentrancy
    - 1: Integer Overflow  
    - 2: Timestamp Dependency
    - 3: Dangerous Delegatecall

Pipeline:
    Raw Data → Split (Train/Test) → TF-IDF → SMOTE → Balanced Training Set
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging
from collections import Counter

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

# Import SMOTE from imbalanced-learn
try:
    from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
    from imblearn.combine import SMOTEENN, SMOTETomek
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    print("WARNING: imbalanced-learn not installed. Run: pip install imbalanced-learn")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# VULNERABILITY CLASSES CONFIGURATION (4-CLASS SYSTEM)
# ============================================================================

VULNERABILITY_CLASSES = {
    0: "Reentrancy",
    1: "Integer Overflow",
    2: "Timestamp Dependency",
    3: "Dangerous Delegatecall"
}

VULNERABILITY_TO_IDX = {v: k for k, v in VULNERABILITY_CLASSES.items()}

NUM_CLASSES = 4


@dataclass
class DatasetStatistics:
    """Statistics about the dataset."""
    total_samples: int
    class_distribution: Dict[str, int]
    imbalance_ratio: float  # max_class / min_class
    minority_class: str
    majority_class: str
    
    def to_dict(self) -> Dict:
        return {
            "total_samples": self.total_samples,
            "class_distribution": self.class_distribution,
            "imbalance_ratio": round(self.imbalance_ratio, 2),
            "minority_class": self.minority_class,
            "majority_class": self.majority_class
        }
    
    def print_summary(self):
        print("\n" + "="*60)
        print("DATASET STATISTICS")
        print("="*60)
        print(f"Total Samples: {self.total_samples}")
        print(f"Imbalance Ratio: {self.imbalance_ratio:.2f}x")
        print(f"Majority Class: {self.majority_class}")
        print(f"Minority Class: {self.minority_class}")
        print("\nClass Distribution:")
        for class_name, count in sorted(self.class_distribution.items(), 
                                         key=lambda x: x[1], reverse=True):
            pct = count / self.total_samples * 100
            bar = "█" * int(pct / 2)
            print(f"  {class_name:25s}: {count:5d} ({pct:5.1f}%) {bar}")
        print("="*60)


@dataclass
class SMOTEConfig:
    """Configuration for SMOTE oversampling."""
    strategy: str = "auto"  # 'auto', 'minority', 'not majority', or dict
    k_neighbors: int = 5
    random_state: int = 42
    sampling_strategy: str = "auto"  # or dict like {0: 1000, 1: 1000, ...}
    
    # Advanced options
    use_borderline: bool = False  # Use BorderlineSMOTE
    use_adasyn: bool = False      # Use ADASYN instead
    combine_with_undersampling: bool = False  # Use SMOTEENN or SMOTETomek
    
    # Target sample count (for research requirements)
    target_samples_per_class: Optional[int] = None  # If set, oversample ALL classes to this count
    min_total_samples: Optional[int] = None  # Alternative: minimum total dataset size


class SmartContractDataPreprocessor:
    """
    Data Preprocessor with SMOTE Integration for Smart Contract Vulnerability Detection.
    
    Handles:
    1. Loading and cleaning dataset
    2. Label encoding
    3. Train/Test splitting
    4. SMOTE application for class balancing
    5. Statistics computation
    
    Usage:
        preprocessor = SmartContractDataPreprocessor()
        train_data, test_data, stats = preprocessor.load_and_prepare(
            dataset_path="dataset/SC_combined_cleaned.csv",
            apply_smote=True
        )
    """
    
    def __init__(
        self,
        max_features: int = 5000,  # TF-IDF features for SMOTE
        max_seq_length: int = 512,
        random_state: int = 42
    ):
        self.max_features = max_features
        self.max_seq_length = max_seq_length
        self.random_state = random_state
        
        # Label encoder
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(list(VULNERABILITY_CLASSES.values()))
        
        # TF-IDF vectorizer for SMOTE
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            token_pattern=r'\b\w+\b',
            lowercase=True,
            stop_words=None  # Keep code tokens
        )
        
        logger.info(f"Preprocessor initialized with {max_features} TF-IDF features")
    
    def load_dataset(
        self,
        dataset_path: str,
        sample_limit: Optional[int] = None
    ) -> Tuple[List[str], List[str], List[str]]:
        """
        Load dataset from CSV file.
        
        Args:
            dataset_path: Path to CSV file
            sample_limit: Optional limit on samples (for testing)
            
        Returns:
            Tuple of (filenames, codes, labels)
        """
        logger.info(f"Loading dataset from {dataset_path}")
        
        df = pd.read_csv(dataset_path)
        
        if sample_limit:
            df = df.head(sample_limit)
        
        # Clean data
        df = df.dropna(subset=['code', 'label'])
        df = df[df['code'].str.strip() != '']
        
        # Normalize labels (handle path-style labels)
        df['label'] = df['label'].apply(self._normalize_label)
        
        # Filter to known classes
        known_classes = set(VULNERABILITY_CLASSES.values())
        df = df[df['label'].isin(known_classes)]
        
        logger.info(f"Loaded {len(df)} samples")
        
        return (
            df['filename'].tolist(),
            df['code'].tolist(),
            df['label'].tolist()
        )
    
    def _normalize_label(self, label: str) -> str:
        """
        Normalize label format (handle path-style labels).
        
        Maps to 4-class system:
        - Reentrancy
        - Integer Overflow
        - Timestamp Dependency
        - Dangerous Delegatecall
        """
        if '/' in label:
            # Extract from path like '/content/.../reentrancy (RE)/'
            parts = label.strip('/').split('/')
            for part in parts:
                part_lower = part.lower()
                if 'reentrancy' in part_lower:
                    return 'Reentrancy'
                elif 'integer' in part_lower or 'overflow' in part_lower:
                    return 'Integer Overflow'
                elif 'timestamp' in part_lower:
                    return 'Timestamp Dependency'
                elif 'delegatecall' in part_lower:
                    return 'Dangerous Delegatecall'
        return label
    
    def compute_statistics(
        self,
        labels: List[str]
    ) -> DatasetStatistics:
        """Compute dataset statistics."""
        counter = Counter(labels)
        
        max_class = max(counter.items(), key=lambda x: x[1])
        min_class = min(counter.items(), key=lambda x: x[1])
        
        return DatasetStatistics(
            total_samples=len(labels),
            class_distribution=dict(counter),
            imbalance_ratio=max_class[1] / min_class[1] if min_class[1] > 0 else float('inf'),
            minority_class=min_class[0],
            majority_class=max_class[0]
        )
    
    def split_dataset(
        self,
        codes: List[str],
        labels: List[str],
        test_size: float = 0.2,
        stratify: bool = True
    ) -> Tuple[List[str], List[str], List[str], List[str]]:
        """
        Split dataset into train and test sets.
        
        Args:
            codes: List of contract codes
            labels: List of labels
            test_size: Proportion for test set
            stratify: Whether to stratify by class
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        stratify_labels = labels if stratify else None
        
        X_train, X_test, y_train, y_test = train_test_split(
            codes, labels,
            test_size=test_size,
            random_state=self.random_state,
            stratify=stratify_labels
        )
        
        logger.info(f"Split: {len(X_train)} train, {len(X_test)} test")
        
        return X_train, X_test, y_train, y_test
    
    def apply_smote(
        self,
        X_train: List[str],
        y_train: List[str],
        config: Optional[SMOTEConfig] = None
    ) -> Tuple[List[str], List[str], Dict]:
        """
        Apply SMOTE to balance the training dataset.
        
        Since SMOTE works with numerical data, we:
        1. Convert text to TF-IDF vectors
        2. Apply SMOTE to generate synthetic samples
        3. For synthetic samples, we duplicate nearest neighbor text
        
        Args:
            X_train: List of training contract codes
            y_train: List of training labels
            config: SMOTE configuration
            
        Returns:
            X_balanced, y_balanced, smote_info
        """
        if not SMOTE_AVAILABLE:
            logger.warning("SMOTE not available. Returning original data.")
            return X_train, y_train, {"applied": False, "reason": "imbalanced-learn not installed"}
        
        config = config or SMOTEConfig()
        
        logger.info("Applying SMOTE for class balancing...")
        
        # Step 1: Convert text to TF-IDF vectors
        logger.info("  - Converting text to TF-IDF vectors...")
        X_tfidf = self.tfidf_vectorizer.fit_transform(X_train)
        
        # Encode labels
        y_encoded = self.label_encoder.transform(y_train)
        
        # Step 2: Check if SMOTE is needed (class imbalance)
        counter_before = Counter(y_train)
        min_samples = min(counter_before.values())
        
        # SMOTE requires k_neighbors < min_samples
        k_neighbors = min(config.k_neighbors, min_samples - 1)
        if k_neighbors < 1:
            logger.warning(f"  - Not enough samples for SMOTE (min_samples={min_samples})")
            return X_train, y_train, {"applied": False, "reason": "insufficient samples"}
        
        # Step 2.5: Calculate custom sampling strategy if target is specified
        sampling_strategy = "auto"  # Default: balance to majority class
        
        if config.target_samples_per_class is not None:
            # Create sampling strategy dict to oversample ALL classes to target
            target = config.target_samples_per_class
            counter_encoded = Counter(y_encoded)
            sampling_strategy = {}
            for class_idx in range(NUM_CLASSES):
                current_count = counter_encoded.get(class_idx, 0)
                if current_count > 0:
                    # Set target (must be >= current count for SMOTE)
                    sampling_strategy[class_idx] = max(target, current_count)
            logger.info(f"  - Custom sampling strategy: {target} samples per class")
        elif config.min_total_samples is not None:
            # Calculate per-class target from total
            target = config.min_total_samples // NUM_CLASSES
            counter_encoded = Counter(y_encoded)
            sampling_strategy = {}
            for class_idx in range(NUM_CLASSES):
                current_count = counter_encoded.get(class_idx, 0)
                if current_count > 0:
                    sampling_strategy[class_idx] = max(target, current_count)
            logger.info(f"  - Targeting {config.min_total_samples} total samples ({target} per class)")
        
        # Step 3: Select SMOTE variant
        if config.use_adasyn:
            sampler = ADASYN(
                sampling_strategy=sampling_strategy,
                random_state=config.random_state,
                n_neighbors=k_neighbors
            )
            logger.info("  - Using ADASYN sampler")
        elif config.use_borderline:
            sampler = BorderlineSMOTE(
                sampling_strategy=sampling_strategy,
                random_state=config.random_state,
                k_neighbors=k_neighbors
            )
            logger.info("  - Using BorderlineSMOTE sampler")
        elif config.combine_with_undersampling:
            sampler = SMOTETomek(
                random_state=config.random_state,
                smote=SMOTE(sampling_strategy=sampling_strategy, k_neighbors=k_neighbors, random_state=config.random_state)
            )
            logger.info("  - Using SMOTETomek (SMOTE + Tomek links)")
        else:
            sampler = SMOTE(
                sampling_strategy=sampling_strategy,
                random_state=config.random_state,
                k_neighbors=k_neighbors
            )
            logger.info(f"  - Using standard SMOTE (k={k_neighbors})")
        
        # Step 4: Apply SMOTE
        try:
            X_resampled, y_resampled = sampler.fit_resample(X_tfidf, y_encoded)
        except Exception as e:
            logger.error(f"  - SMOTE failed: {e}")
            return X_train, y_train, {"applied": False, "reason": str(e)}
        
        # Step 5: Map back to text
        # For synthetic samples, find nearest original sample
        logger.info("  - Mapping synthetic samples back to text...")
        
        n_original = len(X_train)
        n_resampled = X_resampled.shape[0]
        n_synthetic = n_resampled - n_original
        
        X_balanced = list(X_train)  # Original samples
        y_balanced = list(y_train)
        
        # For synthetic samples, find nearest neighbor in original data
        if n_synthetic > 0:
            from sklearn.metrics.pairwise import cosine_similarity
            
            # Get synthetic sample vectors
            X_synthetic = X_resampled[n_original:]
            y_synthetic = y_resampled[n_original:]
            
            # Find nearest original sample for each synthetic
            for i in range(n_synthetic):
                synthetic_vec = X_synthetic[i:i+1]
                synthetic_label = y_synthetic[i]
                
                # Find original samples with same class
                same_class_indices = [
                    j for j, label in enumerate(y_encoded) 
                    if label == synthetic_label
                ]
                
                if same_class_indices:
                    # Compute similarity to same-class samples
                    same_class_vecs = X_tfidf[same_class_indices]
                    similarities = cosine_similarity(synthetic_vec, same_class_vecs)[0]
                    nearest_idx = same_class_indices[np.argmax(similarities)]
                    
                    # Use the nearest original text (with slight augmentation marker)
                    X_balanced.append(X_train[nearest_idx])
                    y_balanced.append(y_train[nearest_idx])
        
        # Step 6: Compute statistics
        counter_after = Counter(y_balanced)
        
        smote_info = {
            "applied": True,
            "original_samples": n_original,
            "synthetic_samples": n_synthetic,
            "total_samples": len(X_balanced),
            "distribution_before": dict(counter_before),
            "distribution_after": dict(counter_after),
            "k_neighbors_used": k_neighbors,
            "sampler_type": type(sampler).__name__
        }
        
        logger.info(f"  - SMOTE complete: {n_original} → {len(X_balanced)} samples")
        logger.info(f"  - Synthetic samples added: {n_synthetic}")
        
        return X_balanced, y_balanced, smote_info
    
    def load_and_prepare(
        self,
        dataset_path: str,
        test_size: float = 0.2,
        apply_smote: bool = True,
        smote_config: Optional[SMOTEConfig] = None,
        sample_limit: Optional[int] = None
    ) -> Tuple[Dict, Dict, DatasetStatistics, Dict]:
        """
        Complete data preparation pipeline.
        
        Pipeline:
        1. Load dataset
        2. Split into train/test
        3. Apply SMOTE to training data only
        4. Return prepared data
        
        Args:
            dataset_path: Path to CSV dataset
            test_size: Proportion for test set
            apply_smote: Whether to apply SMOTE
            smote_config: SMOTE configuration
            sample_limit: Optional limit on samples
            
        Returns:
            train_data: {codes, labels, filenames}
            test_data: {codes, labels, filenames}
            stats: Dataset statistics
            smote_info: Information about SMOTE application
        """
        # Step 1: Load dataset
        filenames, codes, labels = self.load_dataset(dataset_path, sample_limit)
        
        # Step 2: Compute original statistics
        original_stats = self.compute_statistics(labels)
        original_stats.print_summary()
        
        # Step 3: Split dataset
        X_train, X_test, y_train, y_test = self.split_dataset(
            codes, labels, test_size=test_size
        )
        
        # Also split filenames for tracking
        train_indices = [i for i, c in enumerate(codes) if c in X_train]
        test_indices = [i for i, c in enumerate(codes) if c in X_test]
        train_filenames = [filenames[i] for i in train_indices[:len(X_train)]]
        test_filenames = [filenames[i] for i in test_indices[:len(X_test)]]
        
        # Step 4: Apply SMOTE to training data only
        smote_info = {"applied": False}
        if apply_smote:
            X_train, y_train, smote_info = self.apply_smote(
                X_train, y_train, smote_config
            )
            
            # Extend filenames for synthetic samples
            if smote_info.get("applied"):
                n_synthetic = len(X_train) - len(train_filenames)
                train_filenames.extend([f"synthetic_{i}.sol" for i in range(n_synthetic)])
        
        # Step 5: Compute final statistics
        train_stats = self.compute_statistics(y_train)
        
        if smote_info.get("applied"):
            print("\n" + "="*60)
            print("AFTER SMOTE BALANCING")
            print("="*60)
            train_stats.print_summary()
        
        # Step 6: Encode labels
        y_train_encoded = self.label_encoder.transform(y_train)
        y_test_encoded = self.label_encoder.transform(y_test)
        
        train_data = {
            "codes": X_train,
            "labels": y_train,
            "labels_encoded": y_train_encoded.tolist(),
            "filenames": train_filenames
        }
        
        test_data = {
            "codes": X_test,
            "labels": y_test,
            "labels_encoded": y_test_encoded.tolist(),
            "filenames": test_filenames
        }
        
        return train_data, test_data, original_stats, smote_info
    
    def get_label_encoder(self) -> LabelEncoder:
        """Get the label encoder."""
        return self.label_encoder
    
    def decode_labels(self, encoded_labels: List[int]) -> List[str]:
        """Decode encoded labels back to string."""
        return self.label_encoder.inverse_transform(encoded_labels)


# ============================================================================
# EVALUATION METRICS
# ============================================================================

def compute_evaluation_metrics(
    y_true: List[int],
    y_pred: List[int],
    y_prob: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None
) -> Dict:
    """
    Compute comprehensive evaluation metrics.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_prob: Prediction probabilities (optional)
        class_names: Names of classes
        
    Returns:
        Dictionary with metrics
    """
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        classification_report,
        confusion_matrix,
        roc_auc_score
    )
    
    class_names = class_names or list(VULNERABILITY_CLASSES.values())
    
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average='macro', zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average='weighted', zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average='macro', zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average='weighted', zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average='macro', zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }
    
    # Per-class metrics
    per_class_precision = precision_score(y_true, y_pred, average=None, zero_division=0)
    per_class_recall = recall_score(y_true, y_pred, average=None, zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    metrics["per_class"] = {}
    for i, class_name in enumerate(class_names):
        if i < len(per_class_precision):
            metrics["per_class"][class_name] = {
                "precision": per_class_precision[i],
                "recall": per_class_recall[i],
                "f1": per_class_f1[i]
            }
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()
    
    # ROC-AUC if probabilities available
    if y_prob is not None:
        try:
            metrics["roc_auc_macro"] = roc_auc_score(
                y_true, y_prob, multi_class='ovr', average='macro'
            )
            metrics["roc_auc_weighted"] = roc_auc_score(
                y_true, y_prob, multi_class='ovr', average='weighted'
            )
        except Exception as e:
            metrics["roc_auc_note"] = str(e)
    
    # Full classification report
    metrics["classification_report"] = classification_report(
        y_true, y_pred, 
        target_names=class_names[:len(set(y_true))],
        zero_division=0
    )
    
    return metrics


def print_evaluation_report(metrics: Dict):
    """Print formatted evaluation report."""
    print("\n" + "="*70)
    print("EVALUATION METRICS")
    print("="*70)
    
    print(f"\n{'Metric':<30} {'Value':>15}")
    print("-"*45)
    print(f"{'Accuracy':<30} {metrics['accuracy']:>15.4f}")
    print(f"{'Precision (Macro)':<30} {metrics['precision_macro']:>15.4f}")
    print(f"{'Precision (Weighted)':<30} {metrics['precision_weighted']:>15.4f}")
    print(f"{'Recall (Macro)':<30} {metrics['recall_macro']:>15.4f}")
    print(f"{'Recall (Weighted)':<30} {metrics['recall_weighted']:>15.4f}")
    print(f"{'F1-Score (Macro)':<30} {metrics['f1_macro']:>15.4f}")
    print(f"{'F1-Score (Weighted)':<30} {metrics['f1_weighted']:>15.4f}")
    
    if 'roc_auc_macro' in metrics:
        print(f"{'ROC-AUC (Macro)':<30} {metrics['roc_auc_macro']:>15.4f}")
    
    print("\n" + "-"*70)
    print("PER-CLASS METRICS")
    print("-"*70)
    print(f"{'Class':<30} {'Precision':>12} {'Recall':>12} {'F1':>12}")
    print("-"*70)
    
    for class_name, class_metrics in metrics.get("per_class", {}).items():
        print(f"{class_name:<30} {class_metrics['precision']:>12.4f} {class_metrics['recall']:>12.4f} {class_metrics['f1']:>12.4f}")
    
    print("\n" + "="*70)
    print("CLASSIFICATION REPORT")
    print("="*70)
    print(metrics.get("classification_report", "N/A"))


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_class_weights(labels: List[str]) -> Dict[int, float]:
    """
    Compute class weights for weighted loss function.
    
    Alternative to SMOTE - can be used together or separately.
    """
    from sklearn.utils.class_weight import compute_class_weight
    
    label_encoder = LabelEncoder()
    label_encoder.fit(list(VULNERABILITY_CLASSES.values()))
    y_encoded = label_encoder.transform(labels)
    
    classes = np.unique(y_encoded)
    weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=y_encoded
    )
    
    return {int(c): float(w) for c, w in zip(classes, weights)}


# ============================================================================
# MAIN - Demo Usage
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("SMOTE DATA PREPROCESSING DEMO")
    print("="*70)
    
    # Initialize preprocessor
    preprocessor = SmartContractDataPreprocessor()
    
    # Load and prepare data with SMOTE
    train_data, test_data, stats, smote_info = preprocessor.load_and_prepare(
        dataset_path="dataset/SC_combined_cleaned.csv",
        test_size=0.2,
        apply_smote=True,
        sample_limit=5000  # Limit for demo
    )
    
    print("\n" + "="*70)
    print("SMOTE INFORMATION")
    print("="*70)
    for key, value in smote_info.items():
        print(f"  {key}: {value}")
    
    print("\n" + "="*70)
    print("FINAL DATA SUMMARY")
    print("="*70)
    print(f"Training samples: {len(train_data['codes'])}")
    print(f"Test samples: {len(test_data['codes'])}")
    print(f"Number of classes: {NUM_CLASSES}")
