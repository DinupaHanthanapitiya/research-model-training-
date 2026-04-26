"""
Smart Contract Vulnerability Detection - Model Module
=====================================================

Research Goal: Reduce expert labeling cost while maintaining high multi-class 
smart contract vulnerability detection accuracy using semi-supervised and active learning.

This module contains:
- ASSBert: Attention-based Semi-Supervised BERT (primary model)
- Tri-modal Confidence Triage for AL-SSL
- Semi-supervised learning with pseudo-labeling
- Integrated Active Learning + Semi-Supervised training
- Training and inference pipelines

Model Architecture:
- ASSBert with Multi-head Attention Pooling
- Temperature-scaled confidence for better calibration
- Consistency regularization for semi-supervised learning

Vulnerability Classes (5 types - checkpoint mapping):
- 0: Dangerous Delegatecall
- 1: Integer Overflow
- 2: Reentrancy
- 3: Timestamp Dependency
- 4: Safe
"""

# Primary model: ASSBert (Attention-based Semi-Supervised BERT)
from .assbert_model import (
    ASSBertClassifier,
    ASSBertTokenizer,
    create_assbert_model_and_tokenizer
)

# Training components
from .train import SemiSupervisedTrainer
from .infer import VulnerabilityInference
from .integrated_training import IntegratedTrainer, IntegratedTrainingConfig

# Backward compatibility aliases (DEPRECATED - use ASSBert directly)
CodeBERTVulnerabilityClassifier = ASSBertClassifier  # Deprecated
CodeBERTTokenizer = ASSBertTokenizer  # Deprecated
create_model_and_tokenizer = create_assbert_model_and_tokenizer  # Deprecated

__all__ = [
    # Primary exports (ASSBert)
    'ASSBertClassifier',
    'ASSBertTokenizer',
    'create_assbert_model_and_tokenizer',
    
    # Training components
    'SemiSupervisedTrainer', 
    'VulnerabilityInference',
    'IntegratedTrainer',
    'IntegratedTrainingConfig',
    
    # Backward compatibility
    'CodeBERTVulnerabilityClassifier',
    'CodeBERTTokenizer',
    'create_model_and_tokenizer'
]
