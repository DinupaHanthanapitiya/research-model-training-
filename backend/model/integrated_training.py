"""n
Integrated AL-SSL Pipeline with Tri-modal Confidence Triage
============================================================

Research Innovation: Tri-modal Confidence Triage for Smart Contract Fraud Detection

Core Innovation:
    Unlike binary hybrid models (e.g., ASSBert) that use a single threshold,
    this system implements a THREE-WAY confidence triage that prevents
    pseudo-label poisoning and reduces expert fatigue.

Tri-modal Confidence Zones:
    1. ACTIVE LEARNING ZONE (< 60% confidence)
       -> Route to Human Expert for high-precision labeling
       -> These samples genuinely need human insight
       -> Maximizes value of expert annotations
    
    2. DEFER ZONE (60% - 85% confidence) [KEY INNOVATION]
       -> Hold data - do NOT label yet
       -> Wait for model improvement in next iteration
       -> Prevents pseudo-label poisoning from uncertain predictions
       -> Reduces expert fatigue from borderline cases
    
    3. SEMI-SUPERVISED ZONE (>= 85% confidence)
       -> Apply pseudo-labels for automated dataset expansion
       -> High confidence ensures clean training data
       -> Enables scalable learning without human cost

Why Tri-modal > Binary:
    - Binary Problem: 65% confidence sample gets pseudo-labeled
      -> 35% error rate contaminates training data ("Pseudo-label Poisoning")
    - Tri-modal Solution: 65% confidence sample is DEFERRED
      -> Training set stays clean until model is truly confident

Research Goal:
    "Maximize fraud/vulnerability detection accuracy while minimizing 
     human expert labeling costs through intelligent confidence triage."

Academic Contribution:
    - Addresses Pseudo-label Poisoning problem in semi-supervised learning
    - Reduces Expert Fatigue through targeted querying
    - Enables Iterative Confidence Migration (Defer -> SSL as model improves)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import numpy as np
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
import logging
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
import json

from .assbert_model import (
    ASSBertClassifier,
    ASSBertTokenizer,
    create_assbert_model_and_tokenizer as create_model_and_tokenizer
)

# Aliases for backward compatibility
CodeBERTVulnerabilityClassifier = ASSBertClassifier
CodeBERTTokenizer = ASSBertTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SamplingStrategy(Enum):
    """Active learning sampling strategies."""
    UNCERTAINTY = "uncertainty"      # 1 - max(prob)
    MARGIN = "margin"                # diff between top-2 probs
    ENTROPY = "entropy"              # Shannon entropy
    LEAST_CONFIDENCE = "least_confidence"  # Same as uncertainty
    RANDOM = "random"                # Baseline


@dataclass
class IntegratedTrainingConfig:
    """
    Configuration for Tri-modal Confidence Triage Training.
    
    Threshold Design Rationale:
        - al_threshold (60%): Below this, model is genuinely uncertain
          → Human expertise provides maximum value
        - ssl_threshold (85%): Above this, pseudo-labels are reliable
          → Automated expansion is safe
        - DEFER ZONE (60-85%): The "secret sauce" that prevents poisoning
          → Neither human nor auto-label; wait for model improvement
    """
    
    # Model configuration
    model_name: str = "microsoft/codebert-base"
    num_classes: int = 5  # 5 classes from deployed checkpoint mapping
    max_seq_length: int = 512
    
    # Training hyperparameters
    learning_rate: float = 2e-5
    batch_size: int = 8
    num_epochs: int = 5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    
    # === TRI-MODAL CONFIDENCE TRIAGE THRESHOLDS ===
    # Active Learning Zone: confidence < al_threshold
    al_strategy: str = "uncertainty"
    al_query_size: int = 50           # Samples to query per iteration
    al_uncertainty_threshold: float = 0.60  # Below this = HUMAN EXPERT
    
    # Defer Zone: al_threshold <= confidence < ssl_threshold
    # (No explicit parameter - it's the gap between AL and SSL thresholds)
    # This is the KEY INNOVATION preventing pseudo-label poisoning
    
    # Semi-Supervised Zone: confidence >= ssl_threshold  
    ssl_confidence_threshold: float = 0.85  # Above this = PSEUDO-LABEL
    ssl_max_pseudo_ratio: float = 0.5       # Max pseudo-labels as ratio of labeled
    
    # Combined training configuration
    max_iterations: int = 5           # Max AL-SSL iterations
    convergence_threshold: float = 0.001  # Stop if improvement < this
    
    # Paths
    model_save_path: str = "./models/integrated_model.pt"
    training_log_path: str = "./logs/integrated_training.json"
    
    def to_dict(self) -> Dict:
        return {k: v if not isinstance(v, Enum) else v.value 
                for k, v in self.__dict__.items()}
    
    def get_defer_zone_range(self) -> tuple:
        """Return the defer zone boundaries."""
        return (self.al_uncertainty_threshold, self.ssl_confidence_threshold)


@dataclass
class TrainingMetrics:
    """
    Metrics for tracking Tri-modal Triage training progress.
    
    Tracks distribution across all three confidence zones and
    measures the effectiveness of the defer strategy.
    """
    iteration: int = 0
    
    # === TRI-MODAL ZONE STATISTICS ===
    # Zone 1: Active Learning (< 60% confidence)
    al_zone_samples: int = 0          # Samples sent to human expert
    human_labeled_samples: int = 0    # Actually labeled by human
    
    # Zone 2: Defer Zone (60% - 85% confidence) [KEY METRIC]
    defer_zone_samples: int = 0       # Samples held for next iteration
    defer_zone_graduated: int = 0     # Samples that moved OUT of defer zone
    
    # Zone 3: Semi-Supervised (≥ 85% confidence)
    ssl_zone_samples: int = 0         # Samples auto-labeled
    pseudo_labeled_samples: int = 0   # Total pseudo-labels generated
    
    # Legacy compatibility
    labeled_samples: int = 0          # Total (human + pseudo)
    unlabeled_remaining: int = 0      # Still in unlabeled pool
    
    # Performance metrics
    train_accuracy: float = 0.0
    val_accuracy: float = 0.0
    train_loss: float = 0.0
    
    # === RESEARCH METRICS ===
    # Cost metrics
    total_human_labels: int = 0
    labeling_cost_reduction: float = 0.0
    
    # Tri-modal effectiveness metrics
    pseudo_label_purity: float = 0.0  # Estimated accuracy of pseudo-labels
    defer_zone_ratio: float = 0.0     # % of samples in defer zone
    expert_efficiency: float = 0.0    # Value gained per human label
    
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict:
        return self.__dict__.copy()
    
    def get_zone_distribution(self) -> Dict:
        """Get distribution across tri-modal zones."""
        total = self.al_zone_samples + self.defer_zone_samples + self.ssl_zone_samples
        if total == 0:
            return {"al_zone": 0, "defer_zone": 0, "ssl_zone": 0}
        return {
            "al_zone_percent": round(self.al_zone_samples / total * 100, 1),
            "defer_zone_percent": round(self.defer_zone_samples / total * 100, 1),
            "ssl_zone_percent": round(self.ssl_zone_samples / total * 100, 1)
        }


class SmartContractDataset(Dataset):
    """Dataset for smart contract samples."""
    
    def __init__(
        self,
        contracts: List[str],
        labels: Optional[List[int]],
        tokenizer: CodeBERTTokenizer,
        sample_ids: Optional[List[str]] = None
    ):
        self.contracts = contracts
        self.labels = labels
        self.tokenizer = tokenizer
        self.sample_ids = sample_ids or [f"sample_{i}" for i in range(len(contracts))]
        self.is_labeled = labels is not None
    
    def __len__(self) -> int:
        return len(self.contracts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        contract = self.contracts[idx]
        encoded = self.tokenizer.tokenize(contract)
        
        item = {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "idx": torch.tensor(idx)
        }
        
        if self.is_labeled:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return item


class IntegratedTrainer:
    """
    Integrated Active Learning + Semi-Supervised Trainer.
    
    Research Innovation:
    - Combines AL and SSL in a unified training loop
    - AL identifies samples that NEED human labels (high uncertainty)
    - SSL leverages samples that DON'T need human labels (high confidence)
    - Middle-uncertainty samples are deferred to next iteration
    
    Key Insight:
    - AL and SSL are complementary, not competing approaches
    - AL focuses labeling effort where it matters most
    - SSL extracts value from data that doesn't need human labels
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
        config: Optional[IntegratedTrainingConfig] = None,
        device: Optional[str] = None,
        human_labeler: Optional[Callable[[str], int]] = None
    ):
        """
        Initialize integrated trainer.
        
        Args:
            config: Training configuration
            device: Training device (cuda/cpu)
            human_labeler: Optional callback for human labeling simulation
        """
        self.config = config or IntegratedTrainingConfig()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.human_labeler = human_labeler
        
        # Initialize model and tokenizer
        self.model, self.tokenizer = create_model_and_tokenizer(
            model_name=self.config.model_name,
            num_classes=self.config.num_classes,
            device=self.device
        )
        
        # Training state
        self.current_iteration = 0
        self.training_history: List[TrainingMetrics] = []
        self.best_accuracy = 0.0
        
        # Sample pools
        self.labeled_pool: Dict[str, Tuple[str, int]] = {}      # Human-labeled
        self.pseudo_labeled_pool: Dict[str, Tuple[str, int, float]] = {}  # Pseudo-labeled
        self.unlabeled_pool: Dict[str, str] = {}                 # Awaiting processing
        self.query_pool: Dict[str, str] = {}                     # Awaiting human labels
        
        logger.info(f"Integrated Trainer initialized on {self.device}")
        logger.info(f"AL Strategy: {self.config.al_strategy}")
        logger.info(f"AL Threshold: {self.config.al_uncertainty_threshold}")
        logger.info(f"SSL Threshold: {self.config.ssl_confidence_threshold}")
    
    def compute_uncertainty(
        self,
        probabilities: np.ndarray,
        strategy: Optional[str] = None
    ) -> float:
        """
        Compute sample uncertainty score.
        
        Higher score = more uncertain = candidate for human labeling.
        """
        strat = SamplingStrategy(strategy or self.config.al_strategy)
        probs = np.array(probabilities)
        
        if strat == SamplingStrategy.UNCERTAINTY or strat == SamplingStrategy.LEAST_CONFIDENCE:
            return float(1.0 - np.max(probs))
        
        elif strat == SamplingStrategy.MARGIN:
            sorted_probs = np.sort(probs)[::-1]
            margin = sorted_probs[0] - sorted_probs[1]
            return float(1.0 - margin)
        
        elif strat == SamplingStrategy.ENTROPY:
            probs_clipped = np.clip(probs, 1e-10, 1.0)
            entropy = -np.sum(probs_clipped * np.log(probs_clipped))
            max_entropy = np.log(len(probs))
            return float(entropy / max_entropy)
        
        elif strat == SamplingStrategy.RANDOM:
            return float(np.random.random())
        
        return float(1.0 - np.max(probs))
    
    def categorize_samples(
        self,
        contracts: List[str],
        sample_ids: List[str]
    ) -> Tuple[List[Tuple], List[Tuple], List[Tuple]]:
        """
        Categorize unlabeled samples into three groups based on model confidence.
        
        Returns:
            - high_uncertainty: Samples for human labeling (confidence < al_threshold)
            - high_confidence: Samples for pseudo-labeling (confidence >= ssl_threshold)
            - medium_confidence: Defer to next iteration
        """
        logger.info("Categorizing samples based on model confidence...")
        
        self.model.eval()
        high_uncertainty = []   # Need human labels
        high_confidence = []    # Can use pseudo-labels
        medium_confidence = []  # Defer
        
        # Process in batches
        batch_size = self.config.batch_size
        
        with torch.no_grad():
            for i in tqdm(range(0, len(contracts), batch_size), desc="Categorizing"):
                batch_contracts = contracts[i:i + batch_size]
                batch_ids = sample_ids[i:i + batch_size]
                
                # Tokenize batch
                encoded = self.tokenizer.tokenize_batch(batch_contracts)
                input_ids = encoded["input_ids"].to(self.device)
                attention_mask = encoded["attention_mask"].to(self.device)
                
                # Get predictions
                outputs = self.model(input_ids, attention_mask)
                probabilities = outputs["probabilities"].cpu().numpy()
                
                # Categorize each sample
                for j, (sid, contract, probs) in enumerate(
                    zip(batch_ids, batch_contracts, probabilities)
                ):
                    confidence = float(np.max(probs))
                    predicted_class = int(np.argmax(probs))
                    uncertainty = self.compute_uncertainty(probs)
                    
                    if confidence < self.config.al_uncertainty_threshold:
                        # High uncertainty → Need human label
                        high_uncertainty.append((
                            sid, contract, predicted_class, confidence, uncertainty
                        ))
                    elif confidence >= self.config.ssl_confidence_threshold:
                        # High confidence → Can pseudo-label
                        high_confidence.append((
                            sid, contract, predicted_class, confidence
                        ))
                    else:
                        # Medium confidence → Defer
                        medium_confidence.append((
                            sid, contract, predicted_class, confidence
                        ))
        
        logger.info(f"Categorization results:")
        logger.info(f"  - High uncertainty (need human): {len(high_uncertainty)}")
        logger.info(f"  - High confidence (pseudo-label): {len(high_confidence)}")
        logger.info(f"  - Medium confidence (deferred): {len(medium_confidence)}")
        
        return high_uncertainty, high_confidence, medium_confidence
    
    def select_for_human_labeling(
        self,
        high_uncertainty_samples: List[Tuple],
        n_samples: Optional[int] = None
    ) -> List[Tuple]:
        """
        Select top-k most uncertain samples for human labeling.
        
        Uses Active Learning strategy to prioritize samples.
        """
        n = n_samples or self.config.al_query_size
        
        # Sort by uncertainty (descending)
        sorted_samples = sorted(
            high_uncertainty_samples,
            key=lambda x: x[4],  # uncertainty score
            reverse=True
        )
        
        selected = sorted_samples[:n]
        
        logger.info(f"Selected {len(selected)} samples for human labeling")
        
        return selected
    
    def request_human_labels(
        self,
        samples: List[Tuple]
    ) -> List[Tuple[str, str, int]]:
        """
        Request human labels for selected samples.
        
        If human_labeler callback is provided, use it.
        Otherwise, add to query pool for later labeling.
        
        Returns:
            List of (sample_id, contract, label) for labeled samples
        """
        labeled_samples = []
        
        for sid, contract, predicted, confidence, uncertainty in samples:
            if self.human_labeler is not None:
                # Simulated/automated labeling
                label = self.human_labeler(contract)
                labeled_samples.append((sid, contract, label))
                self.labeled_pool[sid] = (contract, label)
                logger.debug(f"Auto-labeled {sid}: {self.CLASS_NAMES[label]}")
            else:
                # Add to query pool for manual labeling
                self.query_pool[sid] = contract
        
        if self.human_labeler is None:
            logger.info(f"Added {len(samples)} samples to query pool for manual labeling")
        else:
            logger.info(f"Auto-labeled {len(labeled_samples)} samples")
        
        return labeled_samples
    
    def submit_human_label(
        self,
        sample_id: str,
        label: int
    ) -> bool:
        """
        Submit a human label for a queried sample.
        
        Call this method from API/UI when expert provides label.
        """
        if sample_id not in self.query_pool:
            logger.warning(f"Sample {sample_id} not in query pool")
            return False
        
        contract = self.query_pool.pop(sample_id)
        self.labeled_pool[sample_id] = (contract, label)
        
        logger.info(f"Human label received: {sample_id} → {self.CLASS_NAMES[label]}")
        return True
    
    def generate_pseudo_labels(
        self,
        high_confidence_samples: List[Tuple]
    ) -> int:
        """
        Generate pseudo-labels for high-confidence samples.
        
        Applies ratio limit to prevent too many pseudo-labels.
        """
        # Limit pseudo-labels based on ratio
        max_pseudo = int(
            len(self.labeled_pool) * self.config.ssl_max_pseudo_ratio
        )
        current_pseudo = len(self.pseudo_labeled_pool)
        available_slots = max(0, max_pseudo - current_pseudo)
        
        # Sort by confidence (descending) and take top samples
        sorted_samples = sorted(
            high_confidence_samples,
            key=lambda x: x[3],  # confidence
            reverse=True
        )
        
        samples_to_add = sorted_samples[:available_slots]
        
        for sid, contract, predicted_class, confidence in samples_to_add:
            self.pseudo_labeled_pool[sid] = (contract, predicted_class, confidence)
        
        logger.info(f"Added {len(samples_to_add)} pseudo-labeled samples")
        
        return len(samples_to_add)
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        optimizer: optim.Optimizer,
        criterion: nn.Module
    ) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        progress = tqdm(train_loader, desc="Training")
        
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
            
            total_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            progress.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{100*correct/total:.1f}%"
            })
        
        avg_loss = total_loss / len(train_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def evaluate(
        self,
        val_loader: DataLoader
    ) -> float:
        """Evaluate model on validation set."""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                outputs = self.model(input_ids, attention_mask)
                _, predicted = torch.max(outputs["probabilities"], 1)
                
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = correct / total
        return accuracy
    
    def create_combined_dataset(self) -> SmartContractDataset:
        """
        Create combined dataset from labeled + pseudo-labeled pools.
        """
        contracts = []
        labels = []
        sample_ids = []
        
        # Add human-labeled samples
        for sid, (contract, label) in self.labeled_pool.items():
            contracts.append(contract)
            labels.append(label)
            sample_ids.append(sid)
        
        # Add pseudo-labeled samples
        for sid, (contract, label, conf) in self.pseudo_labeled_pool.items():
            contracts.append(contract)
            labels.append(label)
            sample_ids.append(sid)
        
        logger.info(
            f"Combined dataset: {len(self.labeled_pool)} human + "
            f"{len(self.pseudo_labeled_pool)} pseudo = {len(contracts)} total"
        )
        
        return SmartContractDataset(
            contracts=contracts,
            labels=labels,
            tokenizer=self.tokenizer,
            sample_ids=sample_ids
        )
    
    def train_iteration(
        self,
        val_contracts: Optional[List[str]] = None,
        val_labels: Optional[List[int]] = None
    ) -> TrainingMetrics:
        """
        Run one iteration of combined AL-SSL training.
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"ITERATION {self.current_iteration + 1}")
        logger.info("="*60)
        
        # Create combined training dataset
        train_dataset = self.create_combined_dataset()
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True
        )
        
        # Create validation loader if provided
        val_loader = None
        if val_contracts and val_labels:
            val_dataset = SmartContractDataset(
                contracts=val_contracts,
                labels=val_labels,
                tokenizer=self.tokenizer
            )
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.config.batch_size
            )
        
        # Setup optimizer and loss
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        criterion = nn.CrossEntropyLoss()
        
        # Train for configured epochs
        best_loss = float('inf')
        train_acc = 0.0
        
        for epoch in range(self.config.num_epochs):
            logger.info(f"\nEpoch {epoch + 1}/{self.config.num_epochs}")
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, criterion)
            
            if train_loss < best_loss:
                best_loss = train_loss
        
        # Evaluate on validation set
        val_acc = 0.0
        if val_loader:
            val_acc = self.evaluate(val_loader)
            logger.info(f"Validation Accuracy: {val_acc:.2%}")
        
        # Calculate metrics
        total_data = (
            len(self.labeled_pool) + 
            len(self.pseudo_labeled_pool) + 
            len(self.unlabeled_pool)
        )
        cost_reduction = 1.0 - (len(self.labeled_pool) / max(total_data, 1))
        
        metrics = TrainingMetrics(
            iteration=self.current_iteration + 1,
            labeled_samples=len(self.labeled_pool),
            human_labeled_samples=len(self.labeled_pool),
            pseudo_labeled_samples=len(self.pseudo_labeled_pool),
            unlabeled_remaining=len(self.unlabeled_pool),
            train_accuracy=train_acc,
            val_accuracy=val_acc,
            train_loss=best_loss,
            total_human_labels=len(self.labeled_pool),
            labeling_cost_reduction=cost_reduction
        )
        
        self.training_history.append(metrics)
        self.current_iteration += 1
        
        return metrics
    
    def run_integrated_training(
        self,
        initial_labeled_contracts: List[str],
        initial_labeled_labels: List[int],
        unlabeled_contracts: List[str],
        val_contracts: Optional[List[str]] = None,
        val_labels: Optional[List[int]] = None
    ) -> Dict:
        """
        Run the full integrated AL-SSL training pipeline.
        
        Algorithm:
        1. Initialize with small labeled dataset
        2. Train initial model
        3. For each iteration:
           a. Categorize unlabeled samples by confidence
           b. Active Learning: Select uncertain samples for human labeling
           c. Semi-Supervised: Pseudo-label high-confidence samples
           d. Retrain on combined data
        4. Continue until convergence or max iterations
        
        Args:
            initial_labeled_contracts: Initially labeled contracts
            initial_labeled_labels: Labels for initial contracts
            unlabeled_contracts: Pool of unlabeled contracts
            val_contracts: Validation contracts
            val_labels: Validation labels
            
        Returns:
            Final training metrics and summary
        """
        logger.info("="*60)
        logger.info("INTEGRATED AL-SSL TRAINING PIPELINE")
        logger.info("="*60)
        logger.info(f"Initial labeled: {len(initial_labeled_contracts)}")
        logger.info(f"Unlabeled pool: {len(unlabeled_contracts)}")
        logger.info(f"Max iterations: {self.config.max_iterations}")
        
        # Initialize pools
        for i, (contract, label) in enumerate(
            zip(initial_labeled_contracts, initial_labeled_labels)
        ):
            self.labeled_pool[f"initial_{i}"] = (contract, label)
        
        for i, contract in enumerate(unlabeled_contracts):
            self.unlabeled_pool[f"unlabeled_{i}"] = contract
        
        # Initial training
        logger.info("\n" + "="*60)
        logger.info("PHASE 0: Initial Supervised Training")
        logger.info("="*60)
        
        metrics = self.train_iteration(val_contracts, val_labels)
        self.best_accuracy = metrics.val_accuracy
        
        # Iterative AL-SSL loop
        for iteration in range(self.config.max_iterations):
            logger.info(f"\n{'='*60}")
            logger.info(f"AL-SSL ITERATION {iteration + 1}/{self.config.max_iterations}")
            logger.info("="*60)
            
            if not self.unlabeled_pool:
                logger.info("No more unlabeled samples. Training complete.")
                break
            
            # Get current unlabeled samples
            unlabeled_ids = list(self.unlabeled_pool.keys())
            unlabeled_contracts = list(self.unlabeled_pool.values())
            
            # Step 1: Categorize samples
            high_uncertainty, high_confidence, medium = self.categorize_samples(
                unlabeled_contracts, unlabeled_ids
            )
            
            # Step 2: Active Learning - Select for human labeling
            samples_for_labeling = self.select_for_human_labeling(high_uncertainty)
            
            # Step 3: Request/simulate human labels
            newly_labeled = self.request_human_labels(samples_for_labeling)
            
            # Remove labeled samples from unlabeled pool
            for sid, _, _, _, _ in samples_for_labeling:
                if sid in self.unlabeled_pool:
                    del self.unlabeled_pool[sid]
            
            # Step 4: Semi-Supervised - Generate pseudo-labels
            n_pseudo = self.generate_pseudo_labels(high_confidence)
            
            # Remove pseudo-labeled from unlabeled pool
            for sid, _, _, _ in high_confidence[:n_pseudo]:
                if sid in self.unlabeled_pool:
                    del self.unlabeled_pool[sid]
            
            # Step 5: Retrain with combined data
            metrics = self.train_iteration(val_contracts, val_labels)
            
            # Check for convergence
            improvement = metrics.val_accuracy - self.best_accuracy
            if metrics.val_accuracy > self.best_accuracy:
                self.best_accuracy = metrics.val_accuracy
                self.save_model(self.config.model_save_path)
            
            if improvement < self.config.convergence_threshold and iteration > 0:
                logger.info(
                    f"Converged: improvement ({improvement:.4f}) < "
                    f"threshold ({self.config.convergence_threshold})"
                )
                break
            
            logger.info(f"Iteration {iteration + 1} complete:")
            logger.info(f"  - Accuracy: {metrics.val_accuracy:.2%}")
            logger.info(f"  - Human labels used: {len(self.labeled_pool)}")
            logger.info(f"  - Pseudo labels: {len(self.pseudo_labeled_pool)}")
            logger.info(f"  - Remaining unlabeled: {len(self.unlabeled_pool)}")
        
        # Final summary
        final_metrics = self._compute_final_summary()
        self._save_training_log()
        
        return final_metrics
    
    def _compute_final_summary(self) -> Dict:
        """Compute final training summary."""
        total_data = (
            len(self.labeled_pool) + 
            len(self.pseudo_labeled_pool) + 
            len(self.unlabeled_pool)
        )
        
        summary = {
            "training_complete": True,
            "iterations_completed": self.current_iteration,
            "best_accuracy": self.best_accuracy,
            
            # Data statistics
            "total_samples": total_data,
            "human_labeled_samples": len(self.labeled_pool),
            "pseudo_labeled_samples": len(self.pseudo_labeled_pool),
            "unlabeled_remaining": len(self.unlabeled_pool),
            
            # Cost metrics
            "labeling_cost_reduction": 1.0 - (len(self.labeled_pool) / max(total_data, 1)),
            "human_labeling_rate": len(self.labeled_pool) / max(total_data, 1),
            
            # Configuration used
            "config": self.config.to_dict(),
            
            # Training history
            "history": [m.to_dict() for m in self.training_history]
        }
        
        logger.info("\n" + "="*60)
        logger.info("TRAINING COMPLETE - FINAL SUMMARY")
        logger.info("="*60)
        logger.info(f"Best Accuracy: {summary['best_accuracy']:.2%}")
        logger.info(f"Human Labels: {summary['human_labeled_samples']}")
        logger.info(f"Pseudo Labels: {summary['pseudo_labeled_samples']}")
        logger.info(f"Cost Reduction: {summary['labeling_cost_reduction']:.1%}")
        
        return summary
    
    def save_model(self, path: str):
        """Save model checkpoint."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "config": self.config.to_dict(),
            "training_history": [m.to_dict() for m in self.training_history],
            "current_iteration": self.current_iteration,
            "best_accuracy": self.best_accuracy
        }
        
        torch.save(checkpoint, save_path)
        logger.info(f"Model saved to {save_path}")
    
    def load_model(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.current_iteration = checkpoint.get("current_iteration", 0)
        self.best_accuracy = checkpoint.get("best_accuracy", 0.0)
        logger.info(f"Model loaded from {path}")
    
    def _save_training_log(self):
        """Save training log to file."""
        log_path = Path(self.config.training_log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        log_data = {
            "config": self.config.to_dict(),
            "history": [m.to_dict() for m in self.training_history],
            "final_metrics": self._compute_final_summary()
        }
        
        with open(log_path, 'w') as f:
            json.dump(log_data, f, indent=2, default=str)
        
        logger.info(f"Training log saved to {log_path}")
    
    def get_query_pool(self) -> Dict[str, str]:
        """Get samples awaiting human labels."""
        return self.query_pool.copy()
    
    def get_training_status(self) -> Dict:
        """Get current training status."""
        return {
            "current_iteration": self.current_iteration,
            "best_accuracy": self.best_accuracy,
            "labeled_samples": len(self.labeled_pool),
            "pseudo_labeled_samples": len(self.pseudo_labeled_pool),
            "unlabeled_remaining": len(self.unlabeled_pool),
            "pending_human_labels": len(self.query_pool)
        }


# Factory function
def create_integrated_trainer(
    config: Optional[IntegratedTrainingConfig] = None,
    device: Optional[str] = None
) -> IntegratedTrainer:
    """Create an integrated trainer instance."""
    return IntegratedTrainer(config=config, device=device)
