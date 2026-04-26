"""
Balance Predicted Dataset using SMOTE
======================================

Purpose:
    Apply SMOTE to balance the predicted labels in a predicted dataset
    The predicted dataset has class imbalance that needs to be corrected
    
    Input:  predicted_labeled.csv with imbalanced predicted_label column
    Output: balanced_predicted_labeled.csv with balanced predicted_label column

Classes (based on predictions):
    - Reentrancy: 488 → target samples
    - Integer Overflow: 442 → target samples
    - Timestamp Dependency: 57 → target samples
    - Safe: 8 → target samples
    - Dangerous Delegatecall: 5 → target samples

Usage:
    python scripts/python/balance_predicted_dataset_smote.py
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
from datetime import datetime
from typing import Tuple, Dict

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from backend.data_preprocessing import SmartContractDataPreprocessor, SMOTEConfig

# ============================================================================
# CONFIGURATION
# ============================================================================

INPUT_PATH = str(project_root / "backend" / "dataset" / "balanced_1000_predicted_labeled.csv")
OUTPUT_PATH = str(project_root / "backend" / "dataset" / "balanced_1000_predicted_labeled_smote_balanced.csv")

# SMOTE Configuration - Balance to majority class
SMOTE_CONFIG = SMOTEConfig(
    strategy="auto",           # Auto-balance to majority class
    k_neighbors=5,
    random_state=42,
    sampling_strategy="auto"   # Will balance all minorities to majority
)

# Alternatively, target specific number of samples per class
# SMOTE_CONFIG = SMOTEConfig(
#     target_samples_per_class=488  # Balance all classes to 488 samples each
# )


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def load_predicted_dataset(file_path: str) -> Tuple[pd.DataFrame, int]:
    """Load predicted dataset and return info."""
    print(f"Loading predicted dataset from: {file_path}")
    df = pd.read_csv(file_path)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    return df, len(df)


def analyze_distribution(df: pd.DataFrame, label_column: str) -> Dict:
    """Analyze class distribution."""
    distribution = df[label_column].value_counts().to_dict()
    total = len(df)
    
    print(f"\n{'='*60}")
    print(f"DISTRIBUTION ANALYSIS: {label_column}")
    print(f"{'='*60}")
    
    for label, count in sorted(distribution.items(), key=lambda x: x[1], reverse=True):
        pct = count / total * 100
        bar = "█" * int(pct / 2)
        print(f"  {label:25s}: {count:5d} ({pct:5.1f}%) {bar}")
    
    print(f"{'='*60}\n")
    
    return distribution


def balance_with_smote(
    df: pd.DataFrame,
    code_column: str = "code",
    label_column: str = "predicted_label",
    config: SMOTEConfig = None
) -> Tuple[list, list, Dict]:
    """
    Apply SMOTE to balance the dataset.
    
    Args:
        df: DataFrame with code and label columns
        code_column: Column containing code
        label_column: Column to balance on
        config: SMOTE configuration
        
    Returns:
        balanced_codes, balanced_labels, smote_info
    """
    # Extract codes and labels
    codes = df[code_column].tolist()
    labels = df[label_column].tolist()
    
    # Initialize preprocessor
    print("\nInitializing preprocessor...")
    preprocessor = SmartContractDataPreprocessor(max_features=5000)
    
    # Apply SMOTE
    print("Applying SMOTE for balancing...")
    balanced_codes, balanced_labels, smote_info = preprocessor.apply_smote(
        codes, labels, config or SMOTE_CONFIG
    )
    
    return balanced_codes, balanced_labels, smote_info


def create_balanced_dataset(
    original_df: pd.DataFrame,
    balanced_codes: list,
    balanced_labels: list,
    code_column: str = "code",
    label_column: str = "predicted_label"
) -> pd.DataFrame:
    """
    Create balanced dataset with original columns preserved.
    
    Args:
        original_df: Original dataset
        balanced_codes: Balanced codes from SMOTE
        balanced_labels: Balanced labels from SMOTE
        code_column: Code column name
        label_column: Label column to balance
        
    Returns:
        Balanced DataFrame
    """
    print("\nCreating balanced dataset...")
    
    # Create result dataframe with balanced data
    result_df = pd.DataFrame({
        code_column: balanced_codes,
        label_column: balanced_labels
    })
    
    # Add other columns from original_df where available (using nearest match)
    # For synthetic samples created by SMOTE, we use a simple duplicate marker
    result_df['is_synthetic'] = False
    
    # Mark synthetic samples
    n_original = len(original_df)
    if len(result_df) > n_original:
        result_df.loc[n_original:, 'is_synthetic'] = True
    
    print(f"Original samples: {n_original}")
    print(f"Synthetic samples: {len(result_df) - n_original}")
    print(f"Total balanced samples: {len(result_df)}")
    
    return result_df


def save_balanced_dataset(df: pd.DataFrame, output_path: str) -> None:
    """Save balanced dataset to CSV."""
    print(f"\nSaving balanced dataset to: {output_path}")
    df.to_csv(output_path, index=False)
    print(f"✓ Saved {len(df)} balanced samples")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution pipeline."""
    
    print("\n" + "="*80)
    print("BALANCE PREDICTED DATASET USING SMOTE")
    print("="*80 + "\n")
    
    # Step 1: Load dataset
    df, original_count = load_predicted_dataset(INPUT_PATH)
    
    # Step 2: Analyze original distribution
    original_dist = analyze_distribution(df, "predicted_label")
    
    # Step 3: Apply SMOTE
    balanced_codes, balanced_labels, smote_info = balance_with_smote(
        df,
        code_column="code",
        label_column="predicted_label",
        config=SMOTE_CONFIG
    )
    
    # Step 4: Print SMOTE info
    print("\nSMOTE Information:")
    print(f"  - Applied: {smote_info['applied']}")
    if smote_info['applied']:
        print(f"  - Original samples: {smote_info['original_samples']}")
        print(f"  - Synthetic samples: {smote_info['synthetic_samples']}")
        print(f"  - Total samples: {smote_info['total_samples']}")
        print(f"  - Sampler type: {smote_info['sampler_type']}")
        print(f"  - K-neighbors: {smote_info['k_neighbors_used']}")
    
    # Step 5: Create balanced dataset
    balanced_df = create_balanced_dataset(
        df,
        balanced_codes,
        balanced_labels,
        code_column="code",
        label_column="predicted_label"
    )
    
    # Step 6: Analyze balanced distribution
    balanced_dist = analyze_distribution(balanced_df, "predicted_label")
    
    # Step 7: Save balanced dataset
    save_balanced_dataset(balanced_df, OUTPUT_PATH)
    
    # Step 8: Print summary
    print("\n" + "="*80)
    print("BALANCING COMPLETE")
    print("="*80)
    print(f"Original dataset: {len(df)} samples")
    print(f"Balanced dataset: {len(balanced_df)} samples")
    print(f"Synthetic samples added: {len(balanced_df) - len(df)}")
    print(f"Output file: {OUTPUT_PATH}")
    print("="*80 + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
