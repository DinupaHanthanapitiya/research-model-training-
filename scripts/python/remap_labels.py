#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Remap label encodings to match model expectations
Original labels: 1, 4, 5, 6, 8
Target labels:   0, 1, 2, 3, 4
"""

import pandas as pd
import sys
from pathlib import Path

# Mapping from original labels to model labels
LABEL_MAPPING = {
    1: 0,  # Dangerous Delegatecall
    4: 1,  # Integer Overflow
    5: 2,  # Reentrancy
    8: 3,  # Safe
    6: 4,  # Timestamp Dependency
}

CLASS_NAMES = {
    0: "Dangerous Delegatecall",
    1: "Integer Overflow",
    2: "Reentrancy",
    3: "Safe",
    4: "Timestamp Dependency",
}

def remap_labels(input_csv, output_csv, limit=100):
    """Read CSV, remap labels, and save to new file."""
    print(f"[...] Reading {input_csv}...")
    df = pd.read_csv(input_csv)
    
    print(f"[OK] Loaded {len(df)} rows")
    print(f"[...] Original labels in file: {sorted(df['label_encoded'].unique())}")
    
    # Limit to 100 rows if more exist
    if len(df) > limit:
        df = df.head(limit)
        print(f"[OK] Limited to first {limit} rows")
    
    # Remap labels
    df['label_encoded'] = df['label_encoded'].map(LABEL_MAPPING)
    
    # Replace old 'label' column with numeric label for compatibility
    df['label'] = df['label_encoded'].copy()
    
    # Add class name column
    df['label_name'] = df['label_encoded'].map(CLASS_NAMES)
    
    print(f"[OK] Remapped labels to: {sorted(df['label_encoded'].unique())}")
    print(f"\nLabel Distribution:")
    for label in sorted(df['label_encoded'].unique()):
        count = (df['label_encoded'] == label).sum()
        name = CLASS_NAMES.get(label, f"Unknown_{label}")
        print(f"  {label} ({name:<25}): {count:>3} samples")
    
    # Save
    df.to_csv(output_csv, index=False)
    print(f"\n[OK] Saved to: {output_csv}")
    print(f"[OK] Total rows: {len(df)}")
    
    return df

if __name__ == "__main__":
    input_file = "dataset/balanced_4000_per_class (1).csv"
    output_file = "dataset/balanced_100_dataset_remapped.csv"
    
    if not Path(input_file).exists():
        print(f"[ERROR] Input file not found: {input_file}")
        sys.exit(1)
    
    remap_labels(input_file, output_file, limit=100)
