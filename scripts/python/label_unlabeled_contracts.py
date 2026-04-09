"""
Label Unlabeled Smart Contracts
===============================

After training the ASSBert model on the balanced dataset, this script:
1. Loads the trained model
2. Reads unlabeled .sol files from a directory
3. Predicts vulnerability labels using the trained model
4. Saves newly labeled data to CSV for iterative training

Usage:
    python scripts/python/label_unlabeled_contracts.py

Input:
    - Trained model: models/assbert_vulnerability.pt
    - Unlabeled contracts: data/unlabeled/ (create this folder with .sol files)

Output:
    - dataset/newly_labeled_contracts.csv
"""

import os
import sys
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from backend.model.assbert_model import create_assbert_model_and_tokenizer
from backend.model.infer import InferencePipeline

# Configuration
UNLABELED_DIR = project_root / "data" / "unlabeled"
OUTPUT_PATH = project_root / "dataset" / "newly_labeled_contracts.csv"
MODEL_PATH = project_root / "models" / "assbert_vulnerability.pt"

# 6 Vulnerability Classes (matching balanced dataset)
VULNERABILITY_CLASSES = {
    0: "Dangerous Delegatecall",
    1: "Ether Equality",
    2: "Integer Overflow",
    3: "Reentrancy",
    4: "Timestamp Dependency",
    5: "Unchecked Call"
}

# Confidence thresholds for labeling
HIGH_CONFIDENCE_THRESHOLD = 0.85  # Auto-label with high confidence
MEDIUM_CONFIDENCE_THRESHOLD = 0.60  # May need review


def load_unlabeled_contracts(directory: Path) -> list:
    """Load all .sol files from the unlabeled directory."""
    contracts = []
    
    if not directory.exists():
        print(f"Creating unlabeled contracts directory: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
        print("Please add .sol files to this directory and run again.")
        return contracts
    
    sol_files = list(directory.glob("**/*.sol"))
    
    if not sol_files:
        print(f"No .sol files found in {directory}")
        print("Please add unlabeled smart contract files (.sol) to label.")
        return contracts
    
    print(f"Found {len(sol_files)} unlabeled .sol files")
    
    for sol_file in sol_files:
        try:
            with open(sol_file, 'r', encoding='utf-8', errors='ignore') as f:
                code = f.read()
            contracts.append({
                'filename': sol_file.name,
                'filepath': str(sol_file),
                'code': code
            })
        except Exception as e:
            print(f"  Warning: Could not read {sol_file}: {e}")
    
    return contracts


def label_contracts(contracts: list, inference_pipeline) -> pd.DataFrame:
    """Label contracts using the trained model."""
    results = []
    
    print(f"\nLabeling {len(contracts)} contracts...")
    
    for contract in tqdm(contracts, desc="Labeling"):
        try:
            # Run inference
            prediction = inference_pipeline.predict(contract['code'])
            
            label_idx = prediction['class_idx']
            label_name = VULNERABILITY_CLASSES.get(label_idx, f"Unknown_{label_idx}")
            confidence = prediction['confidence']
            
            # Determine confidence level
            if confidence >= HIGH_CONFIDENCE_THRESHOLD:
                confidence_level = "HIGH"
                auto_label = True
            elif confidence >= MEDIUM_CONFIDENCE_THRESHOLD:
                confidence_level = "MEDIUM"
                auto_label = True
            else:
                confidence_level = "LOW"
                auto_label = False
            
            results.append({
                'filename': contract['filename'],
                'filepath': contract['filepath'],
                'code': contract['code'],
                'label': label_name,
                'label_encoded': label_idx,
                'confidence': round(confidence, 4),
                'confidence_level': confidence_level,
                'auto_labeled': auto_label,
                'needs_review': not auto_label,
                'labeled_at': datetime.now().isoformat()
            })
            
        except Exception as e:
            print(f"  Error labeling {contract['filename']}: {e}")
            results.append({
                'filename': contract['filename'],
                'filepath': contract['filepath'],
                'code': contract['code'],
                'label': 'ERROR',
                'label_encoded': -1,
                'confidence': 0.0,
                'confidence_level': 'ERROR',
                'auto_labeled': False,
                'needs_review': True,
                'labeled_at': datetime.now().isoformat()
            })
    
    return pd.DataFrame(results)


def main():
    print("="*70)
    print("LABELING UNLABELED SMART CONTRACTS")
    print("Using Trained ASSBert Model")
    print("="*70)
    
    # Step 1: Check for trained model
    print("\n[1/4] Loading Trained Model...")
    
    if not MODEL_PATH.exists():
        print(f"ERROR: Trained model not found at {MODEL_PATH}")
        print("\nPlease train the model first:")
        print("  python scripts/python/train_integrated_al_ssl.py")
        sys.exit(1)
    
    # Load model and tokenizer
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"- Using device: {device}")
    
    model, tokenizer = create_assbert_model_and_tokenizer(
        num_classes=4,
        device=device
    )
    
    # Load trained weights
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    print(f"- Loaded trained model from {MODEL_PATH}")
    
    # Create inference pipeline
    inference_pipeline = InferencePipeline(
        model=model,
        tokenizer=tokenizer,
        device=device
    )
    
    # Step 2: Load unlabeled contracts
    print("\n[2/4] Loading Unlabeled Contracts...")
    contracts = load_unlabeled_contracts(UNLABELED_DIR)
    
    if not contracts:
        print("\nNo contracts to label. Exiting.")
        print(f"Add .sol files to: {UNLABELED_DIR}")
        sys.exit(0)
    
    # Step 3: Label contracts
    print("\n[3/4] Running Vulnerability Detection...")
    df_labeled = label_contracts(contracts, inference_pipeline)
    
    # Step 4: Save results
    print("\n[4/4] Saving Labeled Data...")
    df_labeled.to_csv(OUTPUT_PATH, index=False)
    print(f"- Saved to: {OUTPUT_PATH}")
    
    # Summary
    print("\n" + "="*70)
    print("LABELING SUMMARY")
    print("="*70)
    
    print(f"\nTotal contracts labeled: {len(df_labeled)}")
    
    print("\nVulnerability Distribution:")
    for label, count in df_labeled['label'].value_counts().items():
        pct = count / len(df_labeled) * 100
        print(f"  - {label}: {count} ({pct:.1f}%)")
    
    print("\nConfidence Levels:")
    for level, count in df_labeled['confidence_level'].value_counts().items():
        pct = count / len(df_labeled) * 100
        print(f"  - {level}: {count} ({pct:.1f}%)")
    
    # Auto-labeled stats
    auto_labeled = df_labeled['auto_labeled'].sum()
    needs_review = df_labeled['needs_review'].sum()
    print(f"\nAuto-labeled (high/medium confidence): {auto_labeled}")
    print(f"Needs human review (low confidence): {needs_review}")
    
    # Extract high-confidence labels for training
    high_conf = df_labeled[df_labeled['confidence_level'] == 'HIGH']
    if len(high_conf) > 0:
        high_conf_path = project_root / "dataset" / "high_confidence_labels.csv"
        high_conf[['filename', 'code', 'label', 'label_encoded']].to_csv(
            high_conf_path, index=False
        )
        print(f"\nHigh-confidence labels saved to: {high_conf_path}")
        print(f"These {len(high_conf)} samples can be added to training data!")
    
    print("\n" + "="*70)
    print("LABELING COMPLETE")
    print("="*70)
    
    print("\nNext Steps:")
    print("  1. Review low-confidence predictions manually")
    print("  2. Add verified labels to the training dataset")
    print("  3. Re-train model with expanded dataset")


if __name__ == "__main__":
    main()
