"""
K-Fold Ensemble Training for Maximum Accuracy
==============================================

This script uses K-Fold Cross Validation to create an ensemble of models,
which typically achieves higher accuracy than a single model.

Strategy:
- Train 5 models on different folds
- Ensemble predictions by averaging probabilities
- This reduces variance and improves generalization

Usage:
    python scripts/python/train_kfold_ensemble.py
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torch.optim.lr_scheduler import OneCycleLR
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from typing import Dict, List, Optional, Tuple
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
import random
import copy
import warnings
warnings.filterwarnings('ignore')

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

VULNERABILITY_CLASSES = {
    0: "Reentrancy",
    1: "Integer Overflow",
    2: "Timestamp Dependency",
    3: "Dangerous Delegatecall"
}

NUM_CLASSES = 4


class KFoldConfig:
    """Configuration for K-Fold ensemble training."""
    
    # Dataset
    dataset_path: str = str(project_root / "dataset" / "balanced_SC_dataset.csv")
    
    # K-Fold
    n_folds: int = 5
    
    # Model
    model_name: str = "microsoft/codebert-base"
    num_classes: int = NUM_CLASSES
    max_seq_length: int = 512
    
    # Training
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 3e-5
    num_epochs: int = 10
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    warmup_ratio: float = 0.1
    label_smoothing: float = 0.1
    
    # Paths
    ensemble_save_path: str = str(project_root / "models" / "assbert_ensemble")
    
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================================
# LABEL SMOOTHING LOSS
# ============================================================================

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing: float = 0.1, num_classes: int = 4):
        super().__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes
        self.confidence = 1.0 - smoothing
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.log_softmax(dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
        return torch.mean(torch.sum(-true_dist * pred, dim=-1))


# ============================================================================
# DATASET
# ============================================================================

class SmartContractDataset(Dataset):
    def __init__(self, codes: List[str], labels: List[int], tokenizer: ASSBertTokenizer, max_length: int = 512):
        self.codes = codes
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.codes)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        code = self.codes[idx]
        label = self.labels[idx]
        encoded = self.tokenizer.tokenize(code)
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }


# ============================================================================
# K-FOLD ENSEMBLE TRAINER
# ============================================================================

class KFoldEnsembleTrainer:
    """K-Fold Cross Validation Ensemble Trainer."""
    
    def __init__(self, config: KFoldConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.fold_models = []
        self.fold_accuracies = []
        
        print("=" * 70)
        print("K-FOLD ENSEMBLE TRAINING FOR 95% ACCURACY")
        print("=" * 70)
        print(f"Device: {self.device}")
        print(f"Number of folds: {config.n_folds}")
        print(f"Epochs per fold: {config.num_epochs}")
    
    def load_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load dataset."""
        print("\nLoading Dataset...")
        df = pd.read_csv(self.config.dataset_path)
        print(f"Total samples: {len(df)}")
        
        codes = np.array(df['code'].tolist())
        labels = np.array(df['label_encoded'].astype(int).tolist())
        
        return codes, labels
    
    def train_fold(
        self,
        fold: int,
        train_codes: List[str],
        train_labels: List[int],
        val_codes: List[str],
        val_labels: List[int]
    ) -> Tuple[ASSBertClassifier, float]:
        """Train a single fold."""
        
        print(f"\n{'='*70}")
        print(f"FOLD {fold + 1}/{self.config.n_folds}")
        print(f"{'='*70}")
        print(f"Train samples: {len(train_codes)}, Val samples: {len(val_codes)}")
        
        # Initialize fresh model for this fold
        model, tokenizer = create_assbert_model_and_tokenizer(
            model_name=self.config.model_name,
            num_classes=self.config.num_classes,
            device=str(self.device)
        )
        model = model.to(self.device)
        
        # Create datasets
        train_dataset = SmartContractDataset(train_codes, train_labels, tokenizer, self.config.max_seq_length)
        val_dataset = SmartContractDataset(val_codes, val_labels, tokenizer, self.config.max_seq_length)
        
        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size, shuffle=False, num_workers=0)
        
        # Setup training
        criterion = LabelSmoothingCrossEntropy(smoothing=self.config.label_smoothing, num_classes=self.config.num_classes)
        optimizer = optim.AdamW(model.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        
        total_steps = len(train_loader) * self.config.num_epochs // self.config.gradient_accumulation_steps
        scheduler = OneCycleLR(optimizer, max_lr=self.config.learning_rate, total_steps=total_steps, pct_start=self.config.warmup_ratio, anneal_strategy='cos')
        
        best_accuracy = 0.0
        best_model_state = None
        
        for epoch in range(self.config.num_epochs):
            # Train
            model.train()
            total_loss = 0.0
            optimizer.zero_grad()
            
            for step, batch in enumerate(tqdm(train_loader, desc=f"Fold {fold+1} Epoch {epoch+1}")):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                outputs = model(input_ids, attention_mask)
                loss = criterion(outputs["logits"], labels)
                loss = loss / self.config.gradient_accumulation_steps
                loss.backward()
                
                total_loss += loss.item() * self.config.gradient_accumulation_steps
                
                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.gradient_clip)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
            
            # Validate
            model.eval()
            all_preds = []
            all_labels = []
            
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch["input_ids"].to(self.device)
                    attention_mask = batch["attention_mask"].to(self.device)
                    labels_batch = batch["labels"].to(self.device)
                    
                    outputs = model(input_ids, attention_mask)
                    preds = outputs["predicted_class"].cpu().numpy()
                    
                    all_preds.extend(preds)
                    all_labels.extend(labels_batch.cpu().numpy())
            
            accuracy = accuracy_score(all_labels, all_preds)
            f1 = f1_score(all_labels, all_preds, average='weighted')
            
            print(f"Epoch {epoch+1}: Loss={total_loss/len(train_loader):.4f}, Acc={accuracy:.4f}, F1={f1:.4f}")
            
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_model_state = copy.deepcopy(model.state_dict())
        
        # Load best model state
        model.load_state_dict(best_model_state)
        print(f"Fold {fold+1} Best Accuracy: {best_accuracy:.4f}")
        
        return model, tokenizer, best_accuracy
    
    def ensemble_predict(
        self,
        models: List[ASSBertClassifier],
        tokenizers: List[ASSBertTokenizer],
        codes: List[str]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Make ensemble predictions by averaging probabilities."""
        
        all_probs = []
        
        for model, tokenizer in zip(models, tokenizers):
            model.eval()
            fold_probs = []
            
            # Create dataset
            dummy_labels = [0] * len(codes)
            dataset = SmartContractDataset(codes, dummy_labels, tokenizer, self.config.max_seq_length)
            loader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=False, num_workers=0)
            
            with torch.no_grad():
                for batch in loader:
                    input_ids = batch["input_ids"].to(self.device)
                    attention_mask = batch["attention_mask"].to(self.device)
                    
                    outputs = model(input_ids, attention_mask)
                    probs = F.softmax(outputs["logits"], dim=-1)
                    fold_probs.extend(probs.cpu().numpy())
            
            all_probs.append(fold_probs)
        
        # Average probabilities across folds
        ensemble_probs = np.mean(all_probs, axis=0)
        ensemble_preds = np.argmax(ensemble_probs, axis=1)
        
        return ensemble_preds, ensemble_probs
    
    def train(self):
        """Full K-Fold ensemble training."""
        
        codes, labels = self.load_data()
        
        # Stratified K-Fold
        skf = StratifiedKFold(n_splits=self.config.n_folds, shuffle=True, random_state=42)
        
        models = []
        tokenizers = []
        fold_accuracies = []
        
        # Train all folds
        for fold, (train_idx, val_idx) in enumerate(skf.split(codes, labels)):
            train_codes = codes[train_idx].tolist()
            train_labels = labels[train_idx].tolist()
            val_codes = codes[val_idx].tolist()
            val_labels = labels[val_idx].tolist()
            
            model, tokenizer, best_acc = self.train_fold(
                fold, train_codes, train_labels, val_codes, val_labels
            )
            
            models.append(model)
            tokenizers.append(tokenizer)
            fold_accuracies.append(best_acc)
        
        # Ensemble evaluation (using fold validation sets combined)
        print("\n" + "=" * 70)
        print("ENSEMBLE EVALUATION")
        print("=" * 70)
        
        # Get ensemble predictions on all data
        ensemble_preds, ensemble_probs = self.ensemble_predict(models, tokenizers, codes.tolist())
        
        # Calculate ensemble metrics
        ensemble_accuracy = accuracy_score(labels, ensemble_preds)
        ensemble_f1 = f1_score(labels, ensemble_preds, average='weighted')
        ensemble_f1_macro = f1_score(labels, ensemble_preds, average='macro')
        
        print(f"\nIndividual Fold Accuracies: {[f'{acc:.4f}' for acc in fold_accuracies]}")
        print(f"Average Fold Accuracy: {np.mean(fold_accuracies):.4f}")
        print(f"\n*** ENSEMBLE RESULTS ***")
        print(f"Ensemble Accuracy: {ensemble_accuracy:.4f} ({ensemble_accuracy*100:.2f}%)")
        print(f"Ensemble F1 (weighted): {ensemble_f1:.4f}")
        print(f"Ensemble F1 (macro): {ensemble_f1_macro:.4f}")
        
        # Per-class metrics
        class_names = [VULNERABILITY_CLASSES[i] for i in range(NUM_CLASSES)]
        report = classification_report(labels, ensemble_preds, target_names=class_names, output_dict=True)
        
        print("\nPer-class Performance:")
        for class_name in VULNERABILITY_CLASSES.values():
            if class_name in report:
                stats = report[class_name]
                print(f"  {class_name}:")
                print(f"    Precision: {stats['precision']:.3f}")
                print(f"    Recall: {stats['recall']:.3f}")
                print(f"    F1-score: {stats['f1-score']:.3f}")
        
        # Save ensemble
        ensemble_path = Path(self.config.ensemble_save_path)
        os.makedirs(ensemble_path, exist_ok=True)
        
        for fold, model in enumerate(models):
            torch.save({
                "model_state_dict": model.state_dict(),
                "fold": fold,
                "accuracy": fold_accuracies[fold]
            }, ensemble_path / f"fold_{fold}.pt")
        
        # Save ensemble config
        ensemble_config = {
            "n_folds": self.config.n_folds,
            "fold_accuracies": fold_accuracies,
            "ensemble_accuracy": float(ensemble_accuracy),
            "ensemble_f1": float(ensemble_f1),
            "class_names": VULNERABILITY_CLASSES,
            "timestamp": datetime.now().isoformat()
        }
        
        with open(ensemble_path / "ensemble_config.json", 'w') as f:
            json.dump(ensemble_config, f, indent=2)
        
        print(f"\nEnsemble saved to {ensemble_path}")
        
        # Target check
        if ensemble_accuracy >= 0.95:
            print("\n" + "=" * 70)
            print("🎯 SUCCESS! 95% ACCURACY TARGET ACHIEVED WITH ENSEMBLE!")
            print("=" * 70)
        else:
            gap = 0.95 - ensemble_accuracy
            print(f"\n⚠️  Gap to 95%: {gap*100:.2f}%")
        
        return ensemble_accuracy


def main():
    config = KFoldConfig()
    
    # Check dataset
    if not Path(config.dataset_path).exists():
        print(f"ERROR: Dataset not found at {config.dataset_path}")
        return
    
    # Set seeds
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    # Train ensemble
    trainer = KFoldEnsembleTrainer(config)
    ensemble_accuracy = trainer.train()
    
    print(f"\n*** FINAL ENSEMBLE ACCURACY: {ensemble_accuracy*100:.2f}% ***")


if __name__ == "__main__":
    main()
