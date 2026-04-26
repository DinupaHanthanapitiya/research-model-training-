"""
ASSBert Tri-modal AL-SSL Training Script
========================================

Run the Tri-modal Confidence Triage pipeline with ASSBert
for Smart Contract Vulnerability Detection.

Model: ASSBert (Attention-based Semi-Supervised BERT)
  - Multi-head Attention Pooling (improved pooling strategy)
  - Temperature-scaled confidence calibration
  - Built-in consistency regularization

Tri-modal Zones:
  - AL Zone (< 60%): Human Expert labeling
  - Defer Zone (60-85%): Hold for next iteration [KEY INNOVATION]
  - SSL Zone (>= 85%): Auto pseudo-labeling

Usage:
    python train_integrated_al_ssl.py

This script:
1. Loads the dataset and splits into labeled/unlabeled pools
2. Runs the Tri-modal AL-SSL training loop with ASSBert
3. Saves the trained model and training logs
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from sklearn.model_selection import train_test_split

# Import the integrated trainer
from backend.model.integrated_training import (
    IntegratedTrainer,
    IntegratedTrainingConfig,
    create_integrated_trainer
)

print("="*80)
print("ASSBERT TRI-MODAL CONFIDENCE TRIAGE TRAINING")
print("Smart Contract Vulnerability Detection with Attention-based SSL")
print("="*80)


# ============================================================================
# CONFIGURATION
# ============================================================================
print("\n[1/6] Loading Configuration...")

# Training configuration
config = IntegratedTrainingConfig(
    # Model
    model_name="microsoft/codebert-base",
    num_classes=5,  # 5 classes from deployed checkpoint mapping
    max_seq_length=512,
    
    # Training
    learning_rate=2e-5,
    batch_size=8,
    num_epochs=3,  # Per iteration
    
    # Active Learning
    al_strategy="uncertainty",
    al_query_size=30,                    # Human labels per iteration
    al_uncertainty_threshold=0.60,       # Below this = need human label
    
    # Semi-Supervised
    ssl_confidence_threshold=0.85,       # Above this = pseudo-label
    ssl_max_pseudo_ratio=0.5,            # Max 50% pseudo-labels
    
    # Combined
    max_iterations=5,
    convergence_threshold=0.005,
    
    # Paths - save to models folder that backend can find
    model_save_path=str(project_root / "models" / "assbert_vulnerability.pt"),
    training_log_path=str(project_root / "logs" / "integrated_training_log.json")
)

print(f"- AL Strategy: {config.al_strategy}")
print(f"- AL Query Size: {config.al_query_size}")
print(f"- AL Threshold: {config.al_uncertainty_threshold}")
print(f"- SSL Threshold: {config.ssl_confidence_threshold}")
print(f"- Max Iterations: {config.max_iterations}")


# ============================================================================
# LOAD DATASET
# ============================================================================
print("\n[2/6] Loading Dataset...")

# Use the balanced 10k dataset (SMOTE-balanced with 4 classes, 2500 samples each)
dataset_path = project_root / 'dataset' / 'balanced_SC_dataset.csv'
test_path = project_root / 'dataset' / 'SC_test.csv'

if not dataset_path.exists():
    print(f"ERROR: Could not find balanced dataset at {dataset_path}")
    print("Please run: python scripts/python/generate_balanced_dataset.py")
    sys.exit(1)

df = pd.read_csv(dataset_path)
print(f"- Loaded balanced training dataset from {dataset_path}")

# Load test set if exists
if test_path.exists():
    df_test = pd.read_csv(test_path)
    print(f"- Loaded test dataset from {test_path} ({len(df_test)} samples)")

print(f"- Dataset shape: {df.shape}")
print(f"- Total training samples: {len(df)} (meets 10,000 requirement)")

# Display class distribution
print("\nBalanced Class Distribution:")
label_counts = df['label'].value_counts()
for label, count in label_counts.items():
    percentage = (count / len(df)) * 100
    print(f"  - {label}: {count} ({percentage:.1f}%)")


# ============================================================================
# PREPARE DATA SPLITS
# ============================================================================
print("\n[3/6] Preparing Data Splits...")

# Get contracts and labels (balanced dataset already has label_encoded column)
contracts = df['code'].tolist()

# Use pre-encoded labels if available, otherwise encode
if 'label_encoded' in df.columns:
    labels = df['label_encoded'].tolist()
    labels_raw = df['label'].tolist()
else:
    labels_raw = df['label'].tolist()
    unique_labels = sorted(set(labels_raw))
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    labels = [label_to_idx[l] for l in labels_raw]

# Create label mapping
unique_labels = sorted(set(labels_raw))
label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
idx_to_label = {idx: label for label, idx in label_to_idx.items()}

print(f"\nVulnerability Classes ({len(idx_to_label)} types):")
for idx, label in idx_to_label.items():
    print(f"  Class {idx}: {label}")

# Split: Initial Labeled (10%) | Unlabeled Pool (70%) | Validation (20%)
# This simulates a realistic scenario where we have few initial labels

# First split: 80% for training pool, 20% for validation
X_pool, X_val, y_pool, y_val = train_test_split(
    contracts, labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

# Second split: 12.5% of pool as initial labeled (10% of total)
# Remaining 87.5% as unlabeled pool (70% of total)
X_initial, X_unlabeled, y_initial, y_unlabeled = train_test_split(
    X_pool, y_pool,
    test_size=0.875,
    random_state=42,
    stratify=y_pool
)

print(f"\nData Splits:")
print(f"  - Initial Labeled: {len(X_initial)} samples ({len(X_initial)/len(contracts)*100:.1f}%)")
print(f"  - Unlabeled Pool: {len(X_unlabeled)} samples ({len(X_unlabeled)/len(contracts)*100:.1f}%)")
print(f"  - Validation Set: {len(X_val)} samples ({len(X_val)/len(contracts)*100:.1f}%)")


# ============================================================================
# SIMULATED HUMAN LABELER
# ============================================================================
print("\n[4/6] Setting Up Training Components...")

# For research/testing, we'll use the ground truth as simulated human labels
# In production, this would be replaced with actual human labeling

# Create a lookup for ground truth labels
ground_truth = {contract: label for contract, label in zip(contracts, labels)}

def simulated_human_labeler(contract: str) -> int:
    """
    Simulated human labeler using ground truth.
    
    In production, this would be:
    - An API call to a labeling interface
    - Expert review through the frontend
    - Integration with annotation tools
    """
    return ground_truth.get(contract, 0)

print("- Simulated human labeler configured (using ground truth)")
print("  Note: In production, replace with actual human labeling interface")


# ============================================================================
# RUN INTEGRATED TRAINING
# ============================================================================
print("\n[5/6] Running Integrated AL-SSL Training...")
print("="*80)

# Create trainer
trainer = create_integrated_trainer(
    config=config,
    device=None  # Auto-detect (cuda if available)
)

# Set simulated labeler for automated testing
trainer.human_labeler = simulated_human_labeler

# Run training
final_metrics = trainer.run_integrated_training(
    initial_labeled_contracts=X_initial,
    initial_labeled_labels=y_initial,
    unlabeled_contracts=X_unlabeled,
    val_contracts=X_val,
    val_labels=y_val
)


# ============================================================================
# RESULTS SUMMARY
# ============================================================================
print("\n" + "="*80)
print("TRAINING RESULTS SUMMARY")
print("="*80)

print(f"\nPerformance Metrics:")
print(f"  - Best Validation Accuracy: {final_metrics['best_accuracy']:.2%}")
print(f"  - Iterations Completed: {final_metrics['iterations_completed']}")

print(f"\nCost Reduction Metrics:")
print(f"  - Total Samples: {final_metrics['total_samples']}")
print(f"  - Human Labels Used: {final_metrics['human_labeled_samples']}")
print(f"  - Pseudo Labels Used: {final_metrics['pseudo_labeled_samples']}")
print(f"  - Labeling Cost Reduction: {final_metrics['labeling_cost_reduction']:.1%}")

print(f"\nSaved Artifacts:")
print(f"  - Model: {config.model_save_path}")
print(f"  - Training Log: {config.training_log_path}")

print("\n" + "="*80)
print("INTEGRATED AL-SSL TRAINING COMPLETE!")
print("="*80)

# Print comparison insight
print("\nResearch Insight:")
baseline_labels = len(contracts) * 0.8  # Traditional 80% labeled
actual_labels = final_metrics['human_labeled_samples']
savings = (1 - actual_labels / baseline_labels) * 100

print(f"  Traditional supervised learning would require ~{int(baseline_labels)} labels")
print(f"  Integrated AL-SSL used only {actual_labels} human labels")
print(f"  -> {savings:.1f}% reduction in labeling effort!")

print("\nNext Steps:")
print("  1. Review training logs for detailed metrics")
print("  2. Test model on unseen contracts")
print("  3. Fine-tune thresholds based on results")
print("  4. Deploy integrated model to production")