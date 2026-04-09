"""
Train ASSBert Model on Balanced Dataset
========================================

This script trains the ASSBert model on the pre-balanced dataset
created by prepare_balanced_dataset.py.

Dataset: balanced_SC_dataset.csv (10,000 samples, 4 classes)

Classes:
    0: Reentrancy
    1: Integer Overflow
    2: Timestamp Dependency
    3: Dangerous Delegatecall

Usage:
    python scripts/python/train_balanced_model.py
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from typing import Dict, List, Optional, Tuple
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Import model
from backend.model.assbert_model import (
    ASSBertClassifier,
    ASSBertTokenizer,
    create_assbert_model_and_tokenizer
)


# ============================================================================
# CONFIGURATION
# ============================================================================

# 4 Vulnerability Classes (must match dataset labels)
VULNERABILITY_CLASSES = {
    0: "Reentrancy",
    1: "Integer Overflow",
    2: "Timestamp Dependency",
    3: "Dangerous Delegatecall"
}

NUM_CLASSES = 4

class TrainingConfig:
    """Training configuration."""
    
    # Dataset
    dataset_path: str = str(project_root / "dataset" / "balanced_SC_dataset.csv")
    test_size: float = 0.2
    
    # Model
    model_name: str = "microsoft/codebert-base"
    num_classes: int = NUM_CLASSES
    max_seq_length: int = 512
    
    # Training
    batch_size: int = 8
    learning_rate: float = 2e-5
    num_epochs: int = 5
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    
    # Paths
    model_save_path: str = str(project_root / "models" / "assbert_vulnerability.pt")
    
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================================
# DATASET
# ============================================================================

class SmartContractDataset(Dataset):
    """Dataset for Smart Contract Vulnerability Detection."""
    
    def __init__(
        self,
        codes: List[str],
        labels: List[int],
        tokenizer: ASSBertTokenizer,
        max_length: int = 512
    ):
        self.codes = codes
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.codes)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        code = self.codes[idx]
        label = self.labels[idx]
        
        # Tokenize (includes preprocessing)
        encoded = self.tokenizer.tokenize(code)
        
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }


# ============================================================================
# TRAINER
# ============================================================================

class Trainer:
    """Trainer for ASSBert Model."""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device(config.device)
        
        print("=" * 70)
        print("ASSBERT TRAINING ON BALANCED DATASET")
        print("=" * 70)
        print(f"Device: {self.device}")
        print(f"Number of classes: {config.num_classes}")
        print(f"Dataset: {config.dataset_path}")
        
        # Initialize model and tokenizer
        print("\nInitializing Model...")
        self.model, self.tokenizer = create_assbert_model_and_tokenizer(
            model_name=config.model_name,
            num_classes=config.num_classes,
            device=str(self.device)
        )
        
        self.model = self.model.to(self.device)
        
        # Training state
        self.best_accuracy = 0.0
        self.training_history = []
    
    def load_data(self) -> Tuple[DataLoader, DataLoader]:
        """Load and prepare data."""
        print("\nLoading Dataset...")
        df = pd.read_csv(self.config.dataset_path)
        print(f"Total samples: {len(df)}")
        
        # Verify label distribution
        print("\nLabel distribution:")
        for label, count in df['label'].value_counts().items():
            print(f"  {label}: {count}")
        
        # Get codes and labels
        codes = df['code'].tolist()
        labels = df['label_encoded'].astype(int).tolist()
        
        # Verify all labels are in valid range
        assert all(0 <= l < NUM_CLASSES for l in labels), f"Invalid labels found!"
        
        # Split into train/test
        train_codes, test_codes, train_labels, test_labels = train_test_split(
            codes, labels,
            test_size=self.config.test_size,
            stratify=labels,
            random_state=42
        )
        
        print(f"\nTrain samples: {len(train_codes)}")
        print(f"Test samples: {len(test_codes)}")
        
        # Create datasets
        train_dataset = SmartContractDataset(
            train_codes, train_labels, self.tokenizer, self.config.max_seq_length
        )
        test_dataset = SmartContractDataset(
            test_codes, test_labels, self.tokenizer, self.config.max_seq_length
        )
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=0
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=0
        )
        
        return train_loader, test_loader
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        optimizer: optim.Optimizer,
        criterion: nn.Module
    ) -> float:
        """Train one epoch."""
        self.model.train()
        total_loss = 0.0
        
        for batch in tqdm(train_loader, desc="Training"):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            optimizer.zero_grad()
            
            outputs = self.model(input_ids, attention_mask)
            logits = outputs["logits"]
            
            loss = criterion(logits, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.gradient_clip
            )
            
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def evaluate(self, test_loader: DataLoader) -> Dict:
        """Evaluate model."""
        self.model.eval()
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluating"):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                outputs = self.model(input_ids, attention_mask)
                preds = outputs["predicted_class"].cpu().numpy()
                
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        
        # Classification report
        class_names = [VULNERABILITY_CLASSES[i] for i in range(NUM_CLASSES)]
        report = classification_report(
            all_labels, all_preds,
            target_names=class_names,
            output_dict=True
        )
        
        return {
            "accuracy": accuracy,
            "f1_score": f1,
            "classification_report": report
        }
    
    def save_model(self, path: str, metrics: Dict):
        """Save model checkpoint."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "config": {
                "num_classes": self.config.num_classes,
                "model_name": self.config.model_name,
                "max_seq_length": self.config.max_seq_length
            },
            "class_names": VULNERABILITY_CLASSES,
            "metrics": metrics,
            "timestamp": datetime.now().isoformat()
        }
        
        torch.save(checkpoint, path)
        print(f"Model saved to {path}")
    
    def train(self):
        """Full training loop."""
        # Load data
        train_loader, test_loader = self.load_data()
        
        # Setup training
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        print("\n" + "=" * 70)
        print("STARTING TRAINING")
        print("=" * 70)
        
        for epoch in range(self.config.num_epochs):
            print(f"\nEpoch {epoch + 1}/{self.config.num_epochs}")
            print("-" * 50)
            
            # Train
            train_loss = self.train_epoch(train_loader, optimizer, criterion)
            print(f"Training Loss: {train_loss:.4f}")
            
            # Evaluate
            metrics = self.evaluate(test_loader)
            print(f"Test Accuracy: {metrics['accuracy']:.4f}")
            print(f"Test F1 Score: {metrics['f1_score']:.4f}")
            
            # Save best model
            if metrics['accuracy'] > self.best_accuracy:
                self.best_accuracy = metrics['accuracy']
                self.save_model(self.config.model_save_path, metrics)
                print(f"New best model saved! Accuracy: {self.best_accuracy:.4f}")
            
            # Log history
            self.training_history.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "test_accuracy": metrics['accuracy'],
                "test_f1": metrics['f1_score']
            })
        
        # Print final results
        print("\n" + "=" * 70)
        print("TRAINING COMPLETE")
        print("=" * 70)
        print(f"Best Accuracy: {self.best_accuracy:.4f}")
        print(f"Model saved to: {self.config.model_save_path}")
        
        # Print class-wise performance
        final_metrics = self.evaluate(test_loader)
        print("\nPer-class Performance:")
        for class_name in VULNERABILITY_CLASSES.values():
            if class_name in final_metrics['classification_report']:
                stats = final_metrics['classification_report'][class_name]
                print(f"  {class_name}:")
                print(f"    Precision: {stats['precision']:.3f}")
                print(f"    Recall: {stats['recall']:.3f}")
                print(f"    F1-score: {stats['f1-score']:.3f}")


def main():
    config = TrainingConfig()
    
    # Check if dataset exists
    if not Path(config.dataset_path).exists():
        print(f"ERROR: Dataset not found at {config.dataset_path}")
        print("Please run: python scripts/python/prepare_balanced_dataset.py")
        return
    
    # Ensure models directory exists
    os.makedirs(project_root / "models", exist_ok=True)
    
    # Create trainer and run
    trainer = Trainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
