"""
Semi-Supervised Training Module
===============================

Research Component: Semi-Supervised Learning with Pseudo-Labeling

Purpose:
- Train with small labeled dataset + large unlabeled dataset
- Use pseudo-labeling (self-training) to leverage unlabeled data
- Reduce expert labeling cost while maintaining accuracy

Algorithm: Pseudo-Labeling with Confidence Thresholding
1. Train initial model on labeled data
2. Predict on unlabeled data
3. Select high-confidence predictions as pseudo-labels
4. Retrain on labeled + pseudo-labeled data
5. Iterate until convergence

Research Goal:
"Reduce expert labeling cost while maintaining high detection accuracy"
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging
from pathlib import Path
from tqdm import tqdm

from .assbert_model import (
    ASSBertClassifier,
    ASSBertTokenizer,
    create_assbert_model_and_tokenizer as create_model_and_tokenizer
)

# Backward compatibility aliases (legacy naming)
CodeBERTVulnerabilityClassifier = ASSBertClassifier  # Deprecated: Use ASSBertClassifier
CodeBERTTokenizer = ASSBertTokenizer  # Deprecated: Use ASSBertTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for semi-supervised training."""
    # Model config
    model_name: str = "microsoft/codebert-base"
    num_classes: int = 5  # 5 classes from deployed checkpoint mapping
    max_seq_length: int = 512
    
    # Training hyperparameters
    learning_rate: float = 2e-5
    batch_size: int = 8
    num_epochs: int = 10
    warmup_steps: int = 100
    weight_decay: float = 0.01
    
    # Semi-supervised config
    pseudo_label_threshold: float = 0.85  # Confidence threshold
    pseudo_label_ratio: float = 0.5       # Max ratio of pseudo-labels
    self_training_iterations: int = 3     # Number of iterations
    
    # Paths
    model_save_path: str = "./models/assbert_vulnerability.pt"
    
    def to_dict(self) -> Dict:
        return self.__dict__


class SmartContractDataset(Dataset):
    """
    Dataset for smart contract vulnerability detection.
    
    Supports both labeled and unlabeled data modes.
    """
    
    def __init__(
        self,
        contracts: List[str],
        labels: Optional[List[int]] = None,
        tokenizer: Optional[CodeBERTTokenizer] = None,
        max_length: int = 512
    ):
        """
        Initialize dataset.
        
        Args:
            contracts: List of smart contract source codes
            labels: List of vulnerability labels (None for unlabeled)
            tokenizer: CodeBERT tokenizer
            max_length: Maximum sequence length
        """
        self.contracts = contracts
        self.labels = labels
        self.is_labeled = labels is not None
        self.tokenizer = tokenizer or CodeBERTTokenizer(max_length=max_length)
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.contracts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        contract = self.contracts[idx]
        
        # Tokenize
        encoded = self.tokenizer.tokenize(contract)
        
        item = {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "idx": torch.tensor(idx)
        }
        
        if self.is_labeled:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return item


class PseudoLabeledDataset(Dataset):
    """
    Dataset with pseudo-labels from unlabeled data.
    
    Stores original unlabeled samples with model-assigned labels.
    """
    
    def __init__(
        self,
        contracts: List[str],
        pseudo_labels: List[int],
        confidences: List[float],
        tokenizer: CodeBERTTokenizer
    ):
        self.contracts = contracts
        self.pseudo_labels = pseudo_labels
        self.confidences = confidences
        self.tokenizer = tokenizer
    
    def __len__(self) -> int:
        return len(self.contracts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        contract = self.contracts[idx]
        encoded = self.tokenizer.tokenize(contract)
        
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.pseudo_labels[idx], dtype=torch.long),
            "confidence": torch.tensor(self.confidences[idx]),
            "idx": torch.tensor(idx)
        }


class SemiSupervisedTrainer:
    """
    Semi-Supervised Trainer with Pseudo-Labeling.
    
    Research Design:
    - Phase 1: Train on labeled data only (supervised)
    - Phase 2: Generate pseudo-labels for unlabeled data
    - Phase 3: Retrain on labeled + pseudo-labeled data
    - Iterate until convergence or max iterations
    
    Key Features:
    - Confidence-based pseudo-label selection
    - Curriculum learning: gradually add pseudo-labels
    - Tracks labeled vs unlabeled data separately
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
        config: Optional[TrainingConfig] = None,
        device: Optional[str] = None
    ):
        """
        Initialize trainer.
        
        Args:
            config: Training configuration
            device: Training device (cuda/cpu)
        """
        self.config = config or TrainingConfig()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize model and tokenizer
        self.model, self.tokenizer = create_model_and_tokenizer(
            model_name=self.config.model_name,
            num_classes=self.config.num_classes,
            device=self.device
        )
        
        # Training state
        self.current_iteration = 0
        self.training_history: List[Dict] = []
        
        logger.info(
            f"Semi-Supervised Trainer initialized on {self.device}"
        )
    
    def train_supervised(
        self,
        labeled_dataset: SmartContractDataset,
        val_dataset: Optional[SmartContractDataset] = None,
        num_epochs: Optional[int] = None
    ) -> Dict:
        """
        Phase 1: Supervised training on labeled data only.
        
        Args:
            labeled_dataset: Dataset with labels
            val_dataset: Optional validation dataset
            num_epochs: Override number of epochs
            
        Returns:
            Training metrics dictionary
        """
        logger.info("=" * 50)
        logger.info("Phase 1: Supervised Training on Labeled Data")
        logger.info(f"Labeled samples: {len(labeled_dataset)}")
        logger.info("=" * 50)
        
        epochs = num_epochs or self.config.num_epochs
        
        # Create data loader
        train_loader = DataLoader(
            labeled_dataset,
            batch_size=self.config.batch_size,
            shuffle=True
        )
        
        # Optimizer and loss
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        criterion = nn.CrossEntropyLoss()
        
        # Training loop
        self.model.train()
        best_loss = float('inf')
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            correct = 0
            total = 0
            
            progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            
            for batch in progress:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                # Forward pass
                optimizer.zero_grad()
                outputs = self.model(input_ids, attention_mask)
                logits = outputs["logits"]
                
                # Compute loss
                loss = criterion(logits, labels)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                # Track metrics
                epoch_loss += loss.item()
                _, predicted = torch.max(logits, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                progress.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "acc": f"{100*correct/total:.1f}%"
                })
            
            avg_loss = epoch_loss / len(train_loader)
            accuracy = correct / total
            
            logger.info(
                f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Accuracy={accuracy:.2%}"
            )
            
            if avg_loss < best_loss:
                best_loss = avg_loss
        
        metrics = {
            "phase": "supervised",
            "epochs": epochs,
            "final_loss": avg_loss,
            "final_accuracy": accuracy,
            "labeled_samples": len(labeled_dataset)
        }
        
        self.training_history.append(metrics)
        return metrics
    
    def generate_pseudo_labels(
        self,
        unlabeled_dataset: SmartContractDataset,
        threshold: Optional[float] = None
    ) -> Tuple[List[str], List[int], List[float]]:
        """
        Phase 2: Generate pseudo-labels for unlabeled data.
        
        Uses model predictions on unlabeled data, keeping only
        high-confidence predictions as pseudo-labels.
        
        Args:
            unlabeled_dataset: Dataset without labels
            threshold: Confidence threshold (default from config)
            
        Returns:
            Tuple of (contracts, pseudo_labels, confidences)
        """
        threshold = threshold or self.config.pseudo_label_threshold
        
        logger.info("=" * 50)
        logger.info("Phase 2: Generating Pseudo-Labels")
        logger.info(f"Unlabeled samples: {len(unlabeled_dataset)}")
        logger.info(f"Confidence threshold: {threshold}")
        logger.info("=" * 50)
        
        self.model.eval()
        
        loader = DataLoader(
            unlabeled_dataset,
            batch_size=self.config.batch_size,
            shuffle=False
        )
        
        selected_contracts = []
        selected_labels = []
        selected_confidences = []
        
        total_above_threshold = 0
        
        with torch.no_grad():
            for batch in tqdm(loader, desc="Generating pseudo-labels"):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                indices = batch["idx"]
                
                outputs = self.model(input_ids, attention_mask)
                probabilities = outputs["probabilities"]
                
                # Get predictions and confidences
                confidences, predictions = torch.max(probabilities, dim=1)
                
                # Select high-confidence samples
                for i, (conf, pred, idx) in enumerate(
                    zip(confidences, predictions, indices)
                ):
                    if conf.item() >= threshold:
                        contract = unlabeled_dataset.contracts[idx.item()]
                        selected_contracts.append(contract)
                        selected_labels.append(pred.item())
                        selected_confidences.append(conf.item())
                        total_above_threshold += 1
        
        selection_rate = total_above_threshold / len(unlabeled_dataset)
        
        logger.info(
            f"Selected {total_above_threshold}/{len(unlabeled_dataset)} "
            f"({selection_rate:.1%}) samples as pseudo-labeled"
        )
        
        # Log class distribution
        if selected_labels:
            unique, counts = np.unique(selected_labels, return_counts=True)
            logger.info("Pseudo-label distribution:")
            for cls, count in zip(unique, counts):
                logger.info(f"  {self.CLASS_NAMES[cls]}: {count}")
        
        return selected_contracts, selected_labels, selected_confidences
    
    def train_with_pseudo_labels(
        self,
        labeled_dataset: SmartContractDataset,
        pseudo_labeled_dataset: PseudoLabeledDataset,
        num_epochs: Optional[int] = None
    ) -> Dict:
        """
        Phase 3: Train on combined labeled + pseudo-labeled data.
        
        Args:
            labeled_dataset: Original labeled dataset
            pseudo_labeled_dataset: Dataset with pseudo-labels
            num_epochs: Override number of epochs
            
        Returns:
            Training metrics
        """
        logger.info("=" * 50)
        logger.info("Phase 3: Training with Pseudo-Labels")
        logger.info(f"Labeled: {len(labeled_dataset)}")
        logger.info(f"Pseudo-labeled: {len(pseudo_labeled_dataset)}")
        logger.info("=" * 50)
        
        epochs = num_epochs or self.config.num_epochs // 2
        
        # Combine datasets
        combined_dataset = ConcatDataset([
            labeled_dataset,
            pseudo_labeled_dataset
        ])
        
        train_loader = DataLoader(
            combined_dataset,
            batch_size=self.config.batch_size,
            shuffle=True
        )
        
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate * 0.5,  # Lower LR for fine-tuning
            weight_decay=self.config.weight_decay
        )
        criterion = nn.CrossEntropyLoss()
        
        self.model.train()
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            correct = 0
            total = 0
            
            progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            
            for batch in progress:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(input_ids, attention_mask)
                logits = outputs["logits"]
                
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                _, predicted = torch.max(logits, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                progress.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "acc": f"{100*correct/total:.1f}%"
                })
            
            avg_loss = epoch_loss / len(train_loader)
            accuracy = correct / total
            
            logger.info(
                f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Accuracy={accuracy:.2%}"
            )
        
        metrics = {
            "phase": "semi_supervised",
            "iteration": self.current_iteration,
            "epochs": epochs,
            "final_loss": avg_loss,
            "final_accuracy": accuracy,
            "labeled_samples": len(labeled_dataset),
            "pseudo_labeled_samples": len(pseudo_labeled_dataset),
            "total_samples": len(combined_dataset)
        }
        
        self.training_history.append(metrics)
        return metrics
    
    def train_semi_supervised(
        self,
        labeled_contracts: List[str],
        labeled_labels: List[int],
        unlabeled_contracts: List[str],
        val_contracts: Optional[List[str]] = None,
        val_labels: Optional[List[int]] = None
    ) -> Dict:
        """
        Full semi-supervised training pipeline.
        
        Executes the complete self-training loop:
        1. Supervised training on labeled data
        2. Generate pseudo-labels for unlabeled data
        3. Retrain with combined data
        4. Iterate
        
        Args:
            labeled_contracts: Labeled smart contracts
            labeled_labels: Labels for labeled contracts
            unlabeled_contracts: Unlabeled smart contracts
            val_contracts: Validation contracts
            val_labels: Validation labels
            
        Returns:
            Final training metrics
        """
        logger.info("=" * 60)
        logger.info("SEMI-SUPERVISED TRAINING PIPELINE")
        logger.info(f"Labeled data: {len(labeled_contracts)}")
        logger.info(f"Unlabeled data: {len(unlabeled_contracts)}")
        logger.info(f"Self-training iterations: {self.config.self_training_iterations}")
        logger.info("=" * 60)
        
        # Create datasets
        labeled_dataset = SmartContractDataset(
            contracts=labeled_contracts,
            labels=labeled_labels,
            tokenizer=self.tokenizer
        )
        
        unlabeled_dataset = SmartContractDataset(
            contracts=unlabeled_contracts,
            labels=None,
            tokenizer=self.tokenizer
        )
        
        # Phase 1: Initial supervised training
        supervised_metrics = self.train_supervised(labeled_dataset)
        
        # Iterative self-training
        for iteration in range(self.config.self_training_iterations):
            self.current_iteration = iteration + 1
            
            logger.info(f"\n{'='*60}")
            logger.info(f"Self-Training Iteration {self.current_iteration}")
            logger.info("=" * 60)
            
            # Phase 2: Generate pseudo-labels
            pseudo_contracts, pseudo_labels, pseudo_confidences = \
                self.generate_pseudo_labels(unlabeled_dataset)
            
            if not pseudo_contracts:
                logger.info("No samples above threshold. Stopping early.")
                break
            
            # Create pseudo-labeled dataset
            pseudo_dataset = PseudoLabeledDataset(
                contracts=pseudo_contracts,
                pseudo_labels=pseudo_labels,
                confidences=pseudo_confidences,
                tokenizer=self.tokenizer
            )
            
            # Phase 3: Train with pseudo-labels
            combined_metrics = self.train_with_pseudo_labels(
                labeled_dataset,
                pseudo_dataset
            )
        
        # Save model
        self.save_model(self.config.model_save_path)
        
        # Calculate cost reduction
        total_data = len(labeled_contracts) + len(unlabeled_contracts)
        labeled_ratio = len(labeled_contracts) / total_data
        cost_reduction = 1.0 - labeled_ratio
        
        final_metrics = {
            "total_labeled_data": len(labeled_contracts),
            "total_unlabeled_data": len(unlabeled_contracts),
            "labeled_data_ratio": labeled_ratio,
            "labeling_cost_reduction": cost_reduction,
            "final_accuracy": combined_metrics.get("final_accuracy", 0),
            "iterations_completed": self.current_iteration,
            "history": self.training_history
        }
        
        logger.info("\n" + "=" * 60)
        logger.info("TRAINING COMPLETE")
        logger.info(f"Labeling cost reduction: {cost_reduction:.1%}")
        logger.info(f"Final accuracy: {final_metrics['final_accuracy']:.2%}")
        logger.info("=" * 60)
        
        return final_metrics
    
    def save_model(self, path: str):
        """Save model checkpoint."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "config": self.config.to_dict(),
            "training_history": self.training_history,
            "current_iteration": self.current_iteration
        }
        
        torch.save(checkpoint, save_path)
        logger.info(f"Model saved to {save_path}")
    
    def load_model(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.training_history = checkpoint.get("training_history", [])
        self.current_iteration = checkpoint.get("current_iteration", 0)
        logger.info(f"Model loaded from {path}")
    
    def get_model(self) -> CodeBERTVulnerabilityClassifier:
        """Get the trained model."""
        return self.model
    
    def get_tokenizer(self) -> CodeBERTTokenizer:
        """Get the tokenizer."""
        return self.tokenizer
