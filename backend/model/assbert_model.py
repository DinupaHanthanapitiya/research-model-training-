"""
ASSBert: Attention-based Semi-Supervised BERT for Smart Contract Vulnerability Detection
========================================================================================

Research Component: Feature Extraction + Semi-Supervised Classification

Architecture Innovation (vs CodeBERT):
    - Multi-head Self-Attention Pooling (not just [CLS] token)
    - Consistency Regularization for unlabeled data
    - Confidence-aware pseudo-labeling support
    - Built-in support for Tri-modal Confidence Triage

Key Differences from CodeBERT:
    ┌────────────────────────────────────────────────────────────────┐
    │  CodeBERT:  [CLS] token → Linear → Output                      │
    │  ASSBert:   All tokens → Attention Pool → Linear → Output      │
    │                                                                 │
    │  Advantage: Captures information from ENTIRE sequence          │
    │             Better for long smart contracts                    │
    └────────────────────────────────────────────────────────────────┘

Classes (4 vulnerability types - balanced 10k SMOTE dataset):
    - 0: Reentrancy (recursive call vulnerability)
    - 1: Integer Overflow (arithmetic vulnerability)
    - 2: Timestamp Dependency (block.timestamp vulnerability)
    - 3: Dangerous Delegatecall (delegatecall vulnerability)

Semi-Supervised Features:
    - Consistency loss for unlabeled samples
    - Temperature scaling for calibrated confidence
    - Sharpening for pseudo-label generation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, AutoConfig
from typing import Tuple, Dict, Optional, List
import logging
import math

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AttentionPooling(nn.Module):
    """
    Multi-head Self-Attention Pooling Layer.
    
    Instead of using just the [CLS] token (like CodeBERT),
    this aggregates information from ALL tokens using attention.
    
    Advantage: Better captures long-range dependencies in smart contracts.
    """
    
    def __init__(self, hidden_size: int, num_attention_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.head_dim = hidden_size // num_attention_heads
        
        assert hidden_size % num_attention_heads == 0, \
            f"hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_attention_heads})"
        
        # Query, Key, Value projections
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        
        # Output projection
        self.output = nn.Linear(hidden_size, hidden_size)
        
        # Learnable query vector for pooling
        self.pool_query = nn.Parameter(torch.randn(1, 1, hidden_size))
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)
        
    def forward(
        self, 
        hidden_states: torch.Tensor, 
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Attention-based pooling over sequence.
        
        Args:
            hidden_states: (batch_size, seq_len, hidden_size)
            attention_mask: (batch_size, seq_len)
            
        Returns:
            pooled_output: (batch_size, hidden_size)
        """
        batch_size, seq_len, _ = hidden_states.shape
        
        # Expand pool query for batch
        pool_query = self.pool_query.expand(batch_size, -1, -1)  # (B, 1, H)
        
        # Project to Q, K, V
        Q = self.query(pool_query)  # (B, 1, H)
        K = self.key(hidden_states)  # (B, S, H)
        V = self.value(hidden_states)  # (B, S, H)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, 1, self.num_attention_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_attention_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_attention_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scale = math.sqrt(self.head_dim)
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / scale  # (B, H, 1, S)
        
        # Apply attention mask
        if attention_mask is not None:
            # Expand mask for multi-head: (B, 1, 1, S)
            extended_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            attention_scores = attention_scores.masked_fill(extended_mask == 0, float('-inf'))
        
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)
        
        # Apply attention to values
        context = torch.matmul(attention_probs, V)  # (B, H, 1, head_dim)
        
        # Reshape and project
        context = context.transpose(1, 2).contiguous().view(batch_size, 1, self.hidden_size)
        pooled = self.output(context).squeeze(1)  # (B, H)
        
        # Residual connection with [CLS] token + layer norm
        cls_token = hidden_states[:, 0, :]
        pooled = self.layer_norm(pooled + cls_token)
        
        return pooled


class ASSBertClassifier(nn.Module):
    """
    ASSBert: Attention-based Semi-Supervised BERT Classifier.
    
    Key Innovations over CodeBERT:
    1. Attention Pooling: Uses all tokens, not just [CLS]
    2. Temperature Scaling: Calibrated confidence scores
    3. Consistency Head: For semi-supervised learning
    4. Sharpening: For high-quality pseudo-labels
    
    Research Design:
    - Optimized for Tri-modal Confidence Triage
    - Built-in support for AL-SSL pipeline
    - Better confidence calibration for defer zone decisions
    
    4-class vulnerability configuration (balanced 10k SMOTE dataset):
    - 0: Reentrancy
    - 1: Integer Overflow
    - 2: Timestamp Dependency
    - 3: Dangerous Delegatecall
    """
    
    # 4-class vulnerability configuration (matches balanced dataset)
    VULNERABILITY_CLASSES = {
        0: "Reentrancy",
        1: "Integer Overflow",
        2: "Timestamp Dependency",
        3: "Dangerous Delegatecall"
    }
    
    NUM_CLASSES = 4
    
    @classmethod
    def get_class_names(cls, num_classes: int = 4) -> dict:
        """Get vulnerability class names."""
        return cls.VULNERABILITY_CLASSES
    
    def __init__(
        self,
        model_name: str = "microsoft/codebert-base",  # Base encoder
        hidden_size: int = 768,
        num_classes: int = 4,  # 4 classes for balanced 10k dataset
        num_attention_heads: int = 8,
        dropout_rate: float = 0.3,
        classifier_hidden_dim: int = 256,
        temperature: float = 1.0,  # For confidence calibration
        use_consistency_regularization: bool = True
    ):
        """
        Initialize ASSBert classifier.
        
        Args:
            model_name: Pre-trained encoder (RoBERTa/BERT base)
            hidden_size: Encoder hidden dimension
            num_classes: Number of vulnerability classes
            num_attention_heads: Heads for attention pooling
            dropout_rate: Dropout for regularization
            classifier_hidden_dim: Hidden layer size
            temperature: Softmax temperature for calibration
            use_consistency_regularization: Enable for semi-supervised
        """
        super().__init__()
        
        self.model_name = model_name
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.temperature = temperature
        self.use_consistency = use_consistency_regularization
        
        # Load pre-trained encoder (same as CodeBERT base)
        logger.info(f"Loading ASSBert encoder: {model_name}")
        self.encoder = AutoModel.from_pretrained(model_name)
        
        # === KEY INNOVATION: Attention Pooling ===
        # Instead of just [CLS], aggregate from all tokens
        self.attention_pooling = AttentionPooling(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            dropout=dropout_rate
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, classifier_hidden_dim),
            nn.GELU(),  # GELU activation (better than ReLU for transformers)
            nn.Dropout(dropout_rate),
            nn.Linear(classifier_hidden_dim, classifier_hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(classifier_hidden_dim // 2, num_classes)
        )
        
        # Projection head for consistency regularization (semi-supervised)
        if self.use_consistency:
            self.projection_head = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, hidden_size // 2)
            )
        
        logger.info(f"ASSBert initialized with {num_classes} classes")
        logger.info(f"  - Attention Pooling: {num_attention_heads} heads")
        logger.info(f"  - Temperature: {temperature}")
        logger.info(f"  - Consistency Regularization: {use_consistency_regularization}")
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_embeddings: bool = False,
        return_projection: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through ASSBert.
        
        Args:
            input_ids: Tokenized input (batch_size, seq_length)
            attention_mask: Attention mask (batch_size, seq_length)
            return_embeddings: Return pooled embeddings
            return_projection: Return projection for consistency loss
            
        Returns:
            Dictionary containing:
            - logits: Raw classification scores
            - probabilities: Temperature-scaled softmax probabilities
            - confidence: Max probability (for triage decisions)
            - embeddings: Attention-pooled embeddings (optional)
            - projection: Projection vectors (optional, for SSL)
        """
        # Get encoder outputs
        encoder_outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Hidden states from all layers
        hidden_states = encoder_outputs.last_hidden_state  # (B, S, H)
        
        # === KEY DIFFERENCE FROM CODEBERT ===
        # Attention pooling instead of just [CLS] token
        pooled_output = self.attention_pooling(hidden_states, attention_mask)
        
        # Classification
        logits = self.classifier(pooled_output)
        
        # Temperature-scaled probabilities (better calibration)
        probabilities = F.softmax(logits / self.temperature, dim=-1)
        
        # Confidence score (max probability)
        confidence, predicted_class = torch.max(probabilities, dim=-1)
        
        output = {
            "logits": logits,
            "probabilities": probabilities,
            "confidence": confidence,
            "predicted_class": predicted_class
        }
        
        if return_embeddings:
            output["embeddings"] = pooled_output
        
        if return_projection and self.use_consistency:
            output["projection"] = self.projection_head(pooled_output)
        
        return output
    
    def get_prediction(
        self,
        probabilities: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get predicted class and confidence from probabilities."""
        confidence, predicted_class = torch.max(probabilities, dim=-1)
        return predicted_class, confidence
    
    def sharpen(
        self,
        probabilities: torch.Tensor,
        temperature: float = 0.5
    ) -> torch.Tensor:
        """
        Sharpen probability distribution for pseudo-labeling.
        
        Lower temperature → sharper (more confident) distribution.
        Used to create high-quality pseudo-labels in SSL zone.
        
        Args:
            probabilities: Softmax probabilities
            temperature: Sharpening temperature (< 1.0)
            
        Returns:
            Sharpened probabilities
        """
        sharpened = probabilities ** (1.0 / temperature)
        return sharpened / sharpened.sum(dim=-1, keepdim=True)
    
    def compute_consistency_loss(
        self,
        proj1: torch.Tensor,
        proj2: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute consistency loss between two views of same sample.
        
        Used for semi-supervised learning with augmented views.
        
        Args:
            proj1: Projection from original sample
            proj2: Projection from augmented sample
            
        Returns:
            Consistency loss (MSE)
        """
        # Normalize projections
        proj1 = F.normalize(proj1, dim=-1)
        proj2 = F.normalize(proj2, dim=-1)
        
        # MSE consistency loss
        return F.mse_loss(proj1, proj2)
    
    @classmethod
    def get_class_name(cls, class_idx: int) -> str:
        """Get vulnerability class name from index."""
        return cls.VULNERABILITY_CLASSES.get(class_idx, "Unknown")
    
    @classmethod
    def get_class_index(cls, class_name: str) -> int:
        """Get class index from vulnerability name."""
        for idx, name in cls.VULNERABILITY_CLASSES.items():
            if name.lower() == class_name.lower():
                return idx
        return -1
    
    def set_temperature(self, temperature: float):
        """Update temperature for confidence calibration."""
        self.temperature = temperature
        logger.info(f"Temperature updated to {temperature}")
    
    def freeze_encoder(self):
        """Freeze encoder weights for fine-tuning only classifier."""
        for param in self.encoder.parameters():
            param.requires_grad = False
        logger.info("Encoder weights frozen")
    
    def unfreeze_encoder(self):
        """Unfreeze encoder for full fine-tuning."""
        for param in self.encoder.parameters():
            param.requires_grad = True
        logger.info("Encoder weights unfrozen")


class ASSBertTokenizer:
    """
    Tokenizer for ASSBert (same as CodeBERT tokenizer).
    
    Handles:
    - Loading RoBERTa/BERT tokenizer
    - Preprocessing Solidity code
    - Batch tokenization with padding/truncation
    """
    
    def __init__(
        self,
        model_name: str = "microsoft/codebert-base",
        max_length: int = 512
    ):
        """Initialize tokenizer."""
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_length = max_length
        logger.info(f"ASSBert tokenizer loaded with max_length={max_length}")
    
    def preprocess_solidity(self, code: str) -> str:
        """Preprocess Solidity code for tokenization."""
        lines = code.strip().split('\n')
        cleaned_lines = [line.strip() for line in lines if line.strip()]
        return ' '.join(cleaned_lines)
    
    def tokenize(
        self,
        code: str,
        return_tensors: str = "pt"
    ) -> Dict[str, torch.Tensor]:
        """Tokenize a single smart contract."""
        cleaned_code = self.preprocess_solidity(code)
        
        encoded = self.tokenizer(
            cleaned_code,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors=return_tensors
        )
        
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"]
        }
    
    def tokenize_batch(
        self,
        codes: List[str],
        return_tensors: str = "pt"
    ) -> Dict[str, torch.Tensor]:
        """Tokenize a batch of smart contracts."""
        cleaned_codes = [self.preprocess_solidity(code) for code in codes]
        
        encoded = self.tokenizer(
            cleaned_codes,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors=return_tensors
        )
        
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"]
        }


def create_assbert_model_and_tokenizer(
    model_name: str = "microsoft/codebert-base",
    num_classes: int = 4,  # 4 classes for balanced 10k dataset
    device: str = "cpu",
    temperature: float = 1.0
) -> Tuple[ASSBertClassifier, ASSBertTokenizer]:
    """
    Factory function to create ASSBert model and tokenizer pair.
    
    Args:
        model_name: Pre-trained model to use as encoder
        num_classes: Number of vulnerability classes (default: 4)
        device: Device to load model on
        temperature: Softmax temperature for calibration
        
    Returns:
        Tuple of (model, tokenizer)
    """
    model = ASSBertClassifier(
        model_name=model_name,
        num_classes=num_classes,
        temperature=temperature
    ).to(device)
    
    tokenizer = ASSBertTokenizer(model_name=model_name)
    
    logger.info(f"ASSBert model and tokenizer created on {device}")
    
    return model, tokenizer


# Backward compatibility aliases
CodeBERTVulnerabilityClassifier = ASSBertClassifier  # For existing code
CodeBERTTokenizer = ASSBertTokenizer
create_model_and_tokenizer = create_assbert_model_and_tokenizer
