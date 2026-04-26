"""
Prepare Balanced Dataset with SMOTE
====================================

This script:
1. Cleans the SC_4label.csv dataset
2. Removes unneeded metadata (file extensions, paths, etc.)
3. Applies SMOTE to balance the 4 vulnerability classes
4. Creates a balanced dataset of ~10,000 samples

Target: ~2500 samples per class (4 classes × 2500 = 10,000 total)

Classes:
    0: Reentrancy
    1: Integer Overflow
    2: Timestamp Dependency
    3: Dangerous Delegatecall
"""

import pandas as pd
import numpy as np
import re
import json
from pathlib import Path
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Import SMOTE
try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    print("ERROR: imbalanced-learn not installed. Run: pip install imbalanced-learn")
    exit(1)


# ============================================================================
# CONFIGURATION
# ============================================================================

# 4-class vulnerability configuration
VULNERABILITY_CLASSES = {
    0: "Reentrancy",
    1: "Integer Overflow",
    2: "Timestamp Dependency",
    3: "Dangerous Delegatecall"
}

VULNERABILITY_TO_IDX = {v: k for k, v in VULNERABILITY_CLASSES.items()}
NUM_CLASSES = 4
TARGET_SAMPLES_PER_CLASS = 2500  # For ~10,000 total samples

# Get project root
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent


# ============================================================================
# LABEL CLEANING
# ============================================================================

def clean_label(label: str) -> str:
    """
    Clean path-style labels to proper class names.
    
    Examples:
        '/content/drive/My Drive/SC_Dataset/reentrancy (RE)/' -> 'Reentrancy'
        '/content/drive/My Drive/SC_Dataset/integer overflow (OF)/' -> 'Integer Overflow'
    """
    label_lower = str(label).lower()
    
    if 'reentrancy' in label_lower:
        return 'Reentrancy'
    elif 'integer' in label_lower or 'overflow' in label_lower:
        return 'Integer Overflow'
    elif 'timestamp' in label_lower:
        return 'Timestamp Dependency'
    elif 'delegatecall' in label_lower:
        return 'Dangerous Delegatecall'
    else:
        # Return original if no match (will be filtered out)
        return str(label)


def clean_code(code: str) -> str:
    """
    Clean smart contract code by removing unnecessary content.
    
    Removes:
    - File extensions (.sol, .txt)
    - Repository links (GitHub URLs, etc.)
    - File paths
    - Excessive whitespace
    """
    if not isinstance(code, str):
        return ""
    
    # Remove GitHub URLs and paths
    code = re.sub(r'https?://[^\s]+', '', code)
    code = re.sub(r'github\.com[^\s]*', '', code)
    
    # Remove file paths (common patterns)
    code = re.sub(r'/content/[^\s]*', '', code)
    code = re.sub(r'/drive/[^\s]*', '', code)
    code = re.sub(r'[A-Za-z]:\\[^\s]*', '', code)  # Windows paths
    
    # Remove standalone .sol, .txt references but keep pragma/contract names
    code = re.sub(r'\b\d+\.sol\b', '', code)  # Remove "36375.sol" etc.
    
    # Remove excessive whitespace
    code = re.sub(r'\n{3,}', '\n\n', code)
    code = re.sub(r'[ \t]+', ' ', code)
    
    # Trim
    code = code.strip()
    
    return code


def clean_filename(filename: str) -> str:
    """Clean filename - keep only essential info."""
    if not isinstance(filename, str):
        return "unknown.sol"
    
    # Extract just the filename without path
    filename = Path(filename).name if '/' in filename or '\\' in filename else filename
    
    # Ensure .sol extension
    if not filename.lower().endswith('.sol'):
        filename = filename + '.sol'
    
    return filename


# ============================================================================
# DATASET LOADING AND CLEANING
# ============================================================================

def load_and_clean_dataset(dataset_path: Path) -> pd.DataFrame:
    """Load and clean the raw dataset."""
    
    print("=" * 70)
    print("LOADING AND CLEANING DATASET")
    print("=" * 70)
    
    # Load dataset
    df = pd.read_csv(dataset_path)
    print(f"\nOriginal dataset: {len(df)} samples")
    print(f"Columns: {list(df.columns)}")
    
    # Clean labels
    print("\nCleaning labels...")
    df['label_original'] = df['label']  # Keep original for reference
    df['label'] = df['label'].apply(clean_label)
    
    # Show label distribution
    print("\nLabel distribution after cleaning:")
    for label, count in df['label'].value_counts().items():
        print(f"  {label}: {count}")
    
    # Filter to only valid classes
    valid_classes = set(VULNERABILITY_CLASSES.values())
    df = df[df['label'].isin(valid_classes)]
    print(f"\nFiltered to valid classes: {len(df)} samples")
    
    # Clean code
    print("\nCleaning contract code...")
    df['code'] = df['code'].apply(clean_code)
    
    # Remove empty codes
    df = df[df['code'].str.strip() != '']
    print(f"After removing empty codes: {len(df)} samples")
    
    # Clean filenames
    df['filename'] = df['filename'].apply(clean_filename)
    
    # Create label_encoded column (for 4-class system)
    df['label_encoded'] = df['label'].map(VULNERABILITY_TO_IDX)
    
    # Remove duplicates (by code content)
    df_dedup = df.drop_duplicates(subset=['code'], keep='first')
    print(f"After deduplication: {len(df_dedup)} samples")
    
    return df_dedup


# ============================================================================
# SMOTE BALANCING
# ============================================================================

def apply_smote_balancing(df: pd.DataFrame, target_per_class: int = TARGET_SAMPLES_PER_CLASS) -> pd.DataFrame:
    """
    Apply SMOTE to balance the dataset.
    
    Strategy:
    1. Convert code to TF-IDF vectors
    2. Apply SMOTE to generate synthetic samples
    3. Map synthetic samples back to nearest original text
    """
    
    print("\n" + "=" * 70)
    print("APPLYING SMOTE BALANCING")
    print("=" * 70)
    
    codes = df['code'].tolist()
    labels = df['label_encoded'].tolist()
    filenames = df['filename'].tolist()
    original_labels = df['label'].tolist()
    
    print(f"\nOriginal distribution:")
    original_counter = Counter(original_labels)
    for label, count in sorted(original_counter.items()):
        print(f"  {label}: {count}")
    
    # Step 1: TF-IDF vectorization
    print("\nConverting to TF-IDF vectors...")
    tfidf = TfidfVectorizer(max_features=5000, token_pattern=r'\b\w+\b')
    X_tfidf = tfidf.fit_transform(codes)
    y = np.array(labels)
    
    # Step 2: Calculate sampling strategy
    # Oversample ALL classes to target_per_class
    current_counts = Counter(labels)
    sampling_strategy = {}
    for class_idx in range(NUM_CLASSES):
        current = current_counts.get(class_idx, 0)
        if current > 0:
            # Target is at least current (SMOTE can only oversample)
            sampling_strategy[class_idx] = max(target_per_class, current)
    
    print(f"\nSampling strategy (target per class: {target_per_class}):")
    for idx, target in sampling_strategy.items():
        current = current_counts.get(idx, 0)
        print(f"  {VULNERABILITY_CLASSES[idx]}: {current} → {target}")
    
    # Step 3: Apply SMOTE
    min_samples = min(current_counts.values())
    k_neighbors = min(5, min_samples - 1)
    
    if k_neighbors < 1:
        print(f"\nWARNING: Not enough samples for SMOTE (min class has {min_samples})")
        print("Proceeding without SMOTE")
        return df
    
    print(f"\nApplying SMOTE (k_neighbors={k_neighbors})...")
    smote = SMOTE(
        sampling_strategy=sampling_strategy,
        k_neighbors=k_neighbors,
        random_state=42
    )
    
    X_resampled, y_resampled = smote.fit_resample(X_tfidf, y)
    
    n_original = len(codes)
    n_total = X_resampled.shape[0]
    n_synthetic = n_total - n_original
    
    print(f"\nSMOTE results:")
    print(f"  Original samples: {n_original}")
    print(f"  Synthetic samples: {n_synthetic}")
    print(f"  Total samples: {n_total}")
    
    # Step 4: Map synthetic samples back to text
    print("\nMapping synthetic samples to nearest original text...")
    
    balanced_codes = list(codes)  # Start with original
    balanced_labels = list(original_labels)
    balanced_labels_encoded = list(labels)
    balanced_filenames = list(filenames)
    
    if n_synthetic > 0:
        X_synthetic = X_resampled[n_original:]
        y_synthetic = y_resampled[n_original:]
        
        for i in range(n_synthetic):
            synthetic_vec = X_synthetic[i:i+1]
            synthetic_class = y_synthetic[i]
            
            # Find original samples with same class
            same_class_indices = [j for j, lbl in enumerate(labels) if lbl == synthetic_class]
            
            if same_class_indices:
                same_class_vecs = X_tfidf[same_class_indices]
                similarities = cosine_similarity(synthetic_vec, same_class_vecs)[0]
                nearest_idx = same_class_indices[np.argmax(similarities)]
                
                balanced_codes.append(codes[nearest_idx])
                balanced_labels.append(VULNERABILITY_CLASSES[synthetic_class])
                balanced_labels_encoded.append(synthetic_class)
                balanced_filenames.append(f"synthetic_{i}_{VULNERABILITY_CLASSES[synthetic_class].replace(' ', '_').lower()}.sol")
    
    # Create balanced DataFrame
    balanced_df = pd.DataFrame({
        'filename': balanced_filenames,
        'code': balanced_codes,
        'label': balanced_labels,
        'label_encoded': balanced_labels_encoded
    })
    
    # Print final distribution
    print(f"\nFinal distribution:")
    final_counter = Counter(balanced_df['label'].tolist())
    total = len(balanced_df)
    for label, count in sorted(final_counter.items()):
        pct = count / total * 100
        bar = "█" * int(pct / 2)
        print(f"  {label}: {count} ({pct:.1f}%) {bar}")
    
    print(f"\nTotal samples: {total}")
    
    return balanced_df


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("SMART CONTRACT VULNERABILITY DATASET PREPARATION")
    print("=" * 70)
    print(f"Target: {NUM_CLASSES} vulnerability classes")
    print(f"Target samples per class: {TARGET_SAMPLES_PER_CLASS}")
    print(f"Expected total: ~{NUM_CLASSES * TARGET_SAMPLES_PER_CLASS}")
    
    # Input path
    input_path = PROJECT_ROOT / "dataset" / "SC_4label.csv"
    
    if not input_path.exists():
        print(f"\nERROR: Dataset not found at {input_path}")
        return
    
    # Step 1: Load and clean
    df_cleaned = load_and_clean_dataset(input_path)
    
    # Step 2: Apply SMOTE
    df_balanced = apply_smote_balancing(df_cleaned, TARGET_SAMPLES_PER_CLASS)
    
    # Step 3: Shuffle
    df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Step 4: Save outputs
    output_path = PROJECT_ROOT / "dataset" / "balanced_SC_dataset.csv"
    df_balanced.to_csv(output_path, index=False)
    print(f"\n✓ Saved balanced dataset: {output_path}")
    
    # Also save a cleaned version of the original (without SMOTE)
    cleaned_path = PROJECT_ROOT / "dataset" / "SC_4label_cleaned.csv"
    df_cleaned.to_csv(cleaned_path, index=False)
    print(f"✓ Saved cleaned original: {cleaned_path}")
    
    # Save summary
    summary = {
        "source_file": str(input_path),
        "output_file": str(output_path),
        "num_classes": NUM_CLASSES,
        "classes": VULNERABILITY_CLASSES,
        "original_samples": len(df_cleaned),
        "balanced_samples": len(df_balanced),
        "target_per_class": TARGET_SAMPLES_PER_CLASS,
        "distribution": df_balanced['label'].value_counts().to_dict()
    }
    
    summary_path = PROJECT_ROOT / "dataset" / "dataset_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Saved summary: {summary_path}")
    
    # Step 5: Create train/test split
    print("\n" + "=" * 70)
    print("CREATING TRAIN/TEST SPLIT")
    print("=" * 70)
    
    train_df, test_df = train_test_split(
        df_balanced, 
        test_size=0.2, 
        stratify=df_balanced['label_encoded'],
        random_state=42
    )
    
    train_path = PROJECT_ROOT / "dataset" / "SC_train.csv"
    test_path = PROJECT_ROOT / "dataset" / "SC_test.csv"
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"✓ Training set: {len(train_df)} samples -> {train_path}")
    print(f"✓ Test set: {len(test_df)} samples -> {test_path}")
    
    print("\n" + "=" * 70)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 70)
    print(f"\nFinal dataset ready for training:")
    print(f"  - Total samples: {len(df_balanced)}")
    print(f"  - Training samples: {len(train_df)}")
    print(f"  - Test samples: {len(test_df)}")
    print("\nNext step: Update model configuration to use 4 classes")
    print("Then run: python scripts/python/train_with_smote.py")


if __name__ == "__main__":
    main()
