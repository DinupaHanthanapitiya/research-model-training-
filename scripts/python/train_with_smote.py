"""
ASSBert Training with SMOTE Integration
=======================================

Complete Training Pipeline for Smart Contract Vulnerability Detection
with SMOTE-balanced dataset and Tri-modal Confidence Triage.

Pipeline:
    1. Load Dataset (4 vulnerability classes)
    2. Split into Train/Test (stratified)
    3. Apply SMOTE to Training Data ONLY (if needed)
    4. Train ASSBert Model
    5. Evaluate with comprehensive metrics
    6. Integrate with Decision Engine & Active Learning

Classes:
    - 0: Reentrancy
    - 1: Integer Overflow
    - 2: Timestamp Dependency
    - 3: Dangerous Delegatecall

Usage:
    python scripts/python/train_with_smote.py

Requirements:
    pip install imbalanced-learn scikit-learn torch transformers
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

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Import custom modules
from backend.data_preprocessing import (
    SmartContractDataPreprocessor,
    SMOTEConfig,
    VULNERABILITY_CLASSES,
    NUM_CLASSES,
    compute_evaluation_metrics,
    print_evaluation_report,
    get_class_weights
)

from backend.model.assbert_model import (
    ASSBertClassifier,
    create_assbert_model_and_tokenizer
)

# Try to import decision engine and active learning
try:
    from backend.decision_engine import DecisionEngine, get_decision_engine
    from backend.active_learning import ActiveLearningManager, get_active_learning_manager
    MODULES_AVAILABLE = True
except ImportError:
    MODULES_AVAILABLE = False


# ============================================================================
# CONFIGURATION
# ============================================================================

class TrainingConfig:
    """Training configuration."""
    
    # Dataset - Use pre-balanced dataset (SMOTE already applied)
    dataset_path: str = str(project_root / "dataset" / "balanced_SC_dataset.csv")
    test_size: float = 0.2
    sample_limit: Optional[int] = None  # Set to int for quick testing
    
    # SMOTE - Not needed if using pre-balanced dataset
    apply_smote: bool = False  # Already balanced via prepare_balanced_dataset.py
    smote_k_neighbors: int = 5
    use_class_weights: bool = True  # Use weighted loss for extra balancing
    
    # Model
    model_name: str = "microsoft/codebert-base"
    num_classes: int = NUM_CLASSES  # 4 classes
    max_seq_length: int = 512
    hidden_size: int = 768
    dropout_rate: float = 0.3
    
    # Training
    batch_size: int = 8
    learning_rate: float = 2e-5
    num_epochs: int = 5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    
    # Tri-modal thresholds
    al_threshold: float = 0.60   # Below = Active Learning
    ssl_threshold: float = 0.85  # Above = Semi-Supervised
    
    # Paths
    model_save_path: str = str(project_root / "models" / "assbert_vulnerability.pt")
    log_path: str = str(project_root / "logs" / "training_log.json")
    
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    def to_dict(self) -> Dict:
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}


# ============================================================================
# DATASET CLASS
# ============================================================================

class SmartContractDataset(Dataset):
    """PyTorch Dataset for Smart Contract Vulnerability Detection."""
    
    def __init__(
        self,
        codes: List[str],
        labels: List[int],
        tokenizer,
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
        
        # Tokenize
        encoded = self.tokenizer.tokenize(code)
        
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }


# ============================================================================
# TRAINER CLASS
# ============================================================================

class SMOTETrainer:
    """
    Trainer with SMOTE Integration for Imbalanced Data.
    
    Features:
    - SMOTE preprocessing for balanced training
    - Weighted loss function support
    - Comprehensive evaluation metrics
    - Decision Engine integration
    - Active Learning support
    """
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device(config.device)
        
        print("="*70)
        print("SMOTE-INTEGRATED ASSBERT TRAINER")
        print("="*70)
        print(f"Device: {self.device}")
        print(f"Number of classes: {config.num_classes}")
        
        # Initialize model and tokenizer
        print("\n[1/5] Initializing Model...")
        self.model, self.tokenizer = create_assbert_model_and_tokenizer(
            model_name=config.model_name,
            num_classes=config.num_classes,
            device=str(self.device)
        )
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # Initialize preprocessor
        self.preprocessor = SmartContractDataPreprocessor()
        
        # Training state
        self.training_history = []
        self.best_accuracy = 0.0
        self.class_weights = None
        
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def prepare_data(self) -> Tuple[DataLoader, DataLoader, Dict]:
        """
        Prepare training and test data with SMOTE.
        
        Returns:
            train_loader, test_loader, data_info
        """
        print("\n[2/5] Preparing Data with SMOTE...")
        
        # SMOTE configuration
        smote_config = SMOTEConfig(
            k_neighbors=self.config.smote_k_neighbors,
            random_state=42
        )
        
        # Load and prepare data
        train_data, test_data, stats, smote_info = self.preprocessor.load_and_prepare(
            dataset_path=self.config.dataset_path,
            test_size=self.config.test_size,
            apply_smote=self.config.apply_smote,
            smote_config=smote_config,
            sample_limit=self.config.sample_limit
        )
        
        # Compute class weights if needed
        if self.config.use_class_weights:
            self.class_weights = get_class_weights(train_data['labels'])
            print("\nClass Weights:")
            for idx, weight in self.class_weights.items():
                class_name = VULNERABILITY_CLASSES.get(idx, f"Class {idx}")
                print(f"  {class_name}: {weight:.4f}")
        
        # Create datasets
        train_dataset = SmartContractDataset(
            codes=train_data['codes'],
            labels=train_data['labels_encoded'],
            tokenizer=self.tokenizer,
            max_length=self.config.max_seq_length
        )
        
        test_dataset = SmartContractDataset(
            codes=test_data['codes'],
            labels=test_data['labels_encoded'],
            tokenizer=self.tokenizer,
            max_length=self.config.max_seq_length
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        data_info = {
            "train_samples": len(train_dataset),
            "test_samples": len(test_dataset),
            "smote_info": smote_info,
            "original_stats": stats.to_dict()
        }
        
        print(f"\nDataLoaders created:")
        print(f"  - Training batches: {len(train_loader)}")
        print(f"  - Test batches: {len(test_loader)}")
        
        return train_loader, test_loader, data_info
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        optimizer: optim.Optimizer,
        criterion: nn.Module,
        epoch: int
    ) -> Dict:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0
        correct = 0
        total = 0
        
        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}",
            leave=True
        )
        
        for batch in progress_bar:
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            logits = outputs['logits']
            loss = criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.gradient_clip
            )
            optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            predictions = logits.argmax(dim=-1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': loss.item(),
                'acc': correct / total
            })
        
        return {
            'loss': total_loss / len(train_loader),
            'accuracy': correct / total
        }
    
    def evaluate(
        self,
        test_loader: DataLoader,
        criterion: nn.Module
    ) -> Tuple[Dict, np.ndarray, np.ndarray, np.ndarray]:
        """
        Evaluate model on test set.
        
        Returns:
            metrics, y_true, y_pred, y_prob
        """
        self.model.eval()
        
        all_labels = []
        all_predictions = []
        all_probabilities = []
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluating", leave=False):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                logits = outputs['logits']
                probabilities = outputs['probabilities']
                
                loss = criterion(logits, labels)
                total_loss += loss.item()
                
                predictions = logits.argmax(dim=-1)
                
                all_labels.extend(labels.cpu().numpy())
                all_predictions.extend(predictions.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        y_true = np.array(all_labels)
        y_pred = np.array(all_predictions)
        y_prob = np.array(all_probabilities)
        
        # Compute comprehensive metrics
        class_names = [VULNERABILITY_CLASSES[i] for i in range(self.config.num_classes)]
        metrics = compute_evaluation_metrics(
            y_true=y_true.tolist(),
            y_pred=y_pred.tolist(),
            y_prob=y_prob,
            class_names=class_names
        )
        metrics['loss'] = total_loss / len(test_loader)
        
        return metrics, y_true, y_pred, y_prob
    
    def analyze_confidence_zones(
        self,
        y_prob: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict:
        """
        Analyze predictions by confidence zone (Tri-modal Triage).
        
        Zones:
        - AL Zone (< 60%): Would need human expert
        - Defer Zone (60-85%): Would be held
        - SSL Zone (>= 85%): Would be auto-labeled
        """
        confidences = np.max(y_prob, axis=1)
        
        al_mask = confidences < self.config.al_threshold
        defer_mask = (confidences >= self.config.al_threshold) & (confidences < self.config.ssl_threshold)
        ssl_mask = confidences >= self.config.ssl_threshold
        
        def zone_stats(mask, name):
            if mask.sum() == 0:
                return {"count": 0, "accuracy": 0, "avg_confidence": 0}
            
            zone_correct = (y_pred[mask] == y_true[mask]).sum()
            zone_total = mask.sum()
            
            return {
                "count": int(zone_total),
                "percentage": float(zone_total / len(y_true) * 100),
                "accuracy": float(zone_correct / zone_total),
                "avg_confidence": float(confidences[mask].mean())
            }
        
        zones = {
            "al_zone": zone_stats(al_mask, "Active Learning"),
            "defer_zone": zone_stats(defer_mask, "Defer"),
            "ssl_zone": zone_stats(ssl_mask, "Semi-Supervised")
        }
        
        # Compute cost savings
        total = len(y_true)
        human_labels_needed = zones["al_zone"]["count"]
        auto_labels_possible = zones["ssl_zone"]["count"]
        
        zones["cost_analysis"] = {
            "total_samples": total,
            "human_labels_needed": human_labels_needed,
            "human_label_percentage": human_labels_needed / total * 100,
            "auto_labels_possible": auto_labels_possible,
            "deferred_for_later": zones["defer_zone"]["count"],
            "labeling_cost_reduction": (1 - human_labels_needed / total) * 100
        }
        
        return zones
    
    def train(self) -> Dict:
        """
        Complete training pipeline.
        
        Returns:
            Training results and metrics
        """
        print("\n" + "="*70)
        print("STARTING TRAINING PIPELINE")
        print("="*70)
        
        # Prepare data with SMOTE
        train_loader, test_loader, data_info = self.prepare_data()
        
        # Setup loss function
        print("\n[3/5] Setting up Training...")
        if self.class_weights and self.config.use_class_weights:
            weights = torch.tensor(
                [self.class_weights.get(i, 1.0) for i in range(self.config.num_classes)]
            ).float().to(self.device)
            criterion = nn.CrossEntropyLoss(weight=weights)
            print("Using weighted CrossEntropyLoss")
        else:
            criterion = nn.CrossEntropyLoss()
        
        # Setup optimizer
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        # Setup scheduler
        total_steps = len(train_loader) * self.config.num_epochs
        warmup_steps = int(total_steps * self.config.warmup_ratio)
        
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.config.learning_rate,
            total_steps=total_steps,
            pct_start=self.config.warmup_ratio
        )
        
        print(f"Total steps: {total_steps}")
        print(f"Warmup steps: {warmup_steps}")
        
        # Training loop
        print("\n[4/5] Training...")
        print("-"*70)
        
        best_metrics = None
        
        for epoch in range(self.config.num_epochs):
            # Train
            train_metrics = self.train_epoch(
                train_loader, optimizer, criterion, epoch
            )
            
            # Evaluate
            eval_metrics, y_true, y_pred, y_prob = self.evaluate(
                test_loader, criterion
            )
            
            # Analyze confidence zones
            zone_analysis = self.analyze_confidence_zones(y_prob, y_true, y_pred)
            
            # Log
            epoch_log = {
                "epoch": epoch + 1,
                "train_loss": train_metrics['loss'],
                "train_accuracy": train_metrics['accuracy'],
                "val_loss": eval_metrics['loss'],
                "val_accuracy": eval_metrics['accuracy'],
                "val_f1_macro": eval_metrics['f1_macro'],
                "val_f1_weighted": eval_metrics['f1_weighted'],
                "zone_analysis": zone_analysis
            }
            self.training_history.append(epoch_log)
            
            print(f"\nEpoch {epoch+1}/{self.config.num_epochs}")
            print(f"  Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['accuracy']:.4f}")
            print(f"  Val Loss: {eval_metrics['loss']:.4f}, Val Acc: {eval_metrics['accuracy']:.4f}")
            print(f"  Val F1 (Macro): {eval_metrics['f1_macro']:.4f}, Val F1 (Weighted): {eval_metrics['f1_weighted']:.4f}")
            print(f"  Zones - AL: {zone_analysis['al_zone']['count']}, Defer: {zone_analysis['defer_zone']['count']}, SSL: {zone_analysis['ssl_zone']['count']}")
            
            # Save best model
            if eval_metrics['accuracy'] > self.best_accuracy:
                self.best_accuracy = eval_metrics['accuracy']
                best_metrics = eval_metrics
                self._save_model(epoch + 1, eval_metrics)
            
            scheduler.step()
        
        # Final evaluation
        print("\n[5/5] Final Evaluation...")
        print("="*70)
        
        final_metrics, y_true, y_pred, y_prob = self.evaluate(test_loader, criterion)
        zone_analysis = self.analyze_confidence_zones(y_prob, y_true, y_pred)
        
        # Print evaluation report
        print_evaluation_report(final_metrics)
        
        # Print zone analysis
        print("\n" + "="*70)
        print("TRI-MODAL CONFIDENCE TRIAGE ANALYSIS")
        print("="*70)
        for zone_name, zone_data in zone_analysis.items():
            if zone_name != "cost_analysis":
                print(f"\n{zone_name.upper().replace('_', ' ')}:")
                for k, v in zone_data.items():
                    print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")
        
        print("\n" + "-"*70)
        print("COST ANALYSIS:")
        for k, v in zone_analysis["cost_analysis"].items():
            print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")
        
        # Save training log
        self._save_training_log(data_info, final_metrics, zone_analysis)
        
        return {
            "best_accuracy": self.best_accuracy,
            "final_metrics": final_metrics,
            "zone_analysis": zone_analysis,
            "data_info": data_info,
            "training_history": self.training_history
        }
    
    def _save_model(self, epoch: int, metrics: Dict):
        """Save model checkpoint."""
        save_path = Path(self.config.model_save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "config": self.config.to_dict(),
            "metrics": {
                "accuracy": metrics['accuracy'],
                "f1_macro": metrics['f1_macro'],
                "f1_weighted": metrics['f1_weighted']
            },
            "class_names": VULNERABILITY_CLASSES,
            "num_classes": self.config.num_classes
        }
        
        torch.save(checkpoint, save_path)
        print(f"  Model saved to {save_path}")
    
    def _save_training_log(self, data_info: Dict, metrics: Dict, zones: Dict):
        """Save training log to JSON."""
        log_path = Path(self.config.log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        log = {
            "timestamp": datetime.now().isoformat(),
            "config": self.config.to_dict(),
            "data_info": data_info,
            "final_metrics": {
                k: v for k, v in metrics.items() 
                if k not in ['confusion_matrix', 'classification_report', 'per_class']
            },
            "zone_analysis": zones,
            "training_history": self.training_history,
            "best_accuracy": self.best_accuracy
        }
        
        with open(log_path, 'w') as f:
            json.dump(log, f, indent=2, default=str)
        
        print(f"Training log saved to {log_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main training function."""
    print("="*70)
    print("SMART CONTRACT VULNERABILITY DETECTION")
    print("ASSBert + SMOTE + Tri-modal Confidence Triage")
    print("="*70)
    print(f"Timestamp: {datetime.now().isoformat()}")
    
    # Create configuration
    config = TrainingConfig()
    
    # For quick testing, uncomment:
    # config.sample_limit = 1000
    # config.num_epochs = 2
    
    print("\nConfiguration:")
    for key, value in config.to_dict().items():
        print(f"  {key}: {value}")
    
    # Create trainer and train
    trainer = SMOTETrainer(config)
    results = trainer.train()
    
    # Summary
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70)
    print(f"Best Accuracy: {results['best_accuracy']:.4f}")
    print(f"Final F1 (Macro): {results['final_metrics']['f1_macro']:.4f}")
    print(f"Final F1 (Weighted): {results['final_metrics']['f1_weighted']:.4f}")
    print(f"Labeling Cost Reduction: {results['zone_analysis']['cost_analysis']['labeling_cost_reduction']:.1f}%")
    print(f"\nModel saved to: {config.model_save_path}")
    print(f"Log saved to: {config.log_path}")
    
    return results


if __name__ == "__main__":
    main()
