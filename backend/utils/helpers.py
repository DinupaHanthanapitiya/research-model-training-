"""
Utility Functions
=================

Helper functions for the vulnerability detection system.
"""

import logging
from typing import Dict, List, Optional
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Vulnerability class definitions (4-class system - matches balanced dataset)
VULNERABILITY_CLASSES = {
    0: {
        "name": "Reentrancy",
        "description": "Recursive call vulnerability allowing attackers to drain funds",
        "severity": "critical",
        "color": "#ef4444"  # Red
    },
    1: {
        "name": "Integer Overflow",
        "description": "Arithmetic vulnerability causing unexpected behavior",
        "severity": "high",
        "color": "#f97316"  # Orange
    },
    2: {
        "name": "Timestamp Dependency",
        "description": "Vulnerability using block.timestamp for critical logic",
        "severity": "medium",
        "color": "#eab308"  # Yellow
    },
    3: {
        "name": "Dangerous Delegatecall",
        "description": "Delegatecall vulnerability allowing storage manipulation",
        "severity": "critical",
        "color": "#ef4444"  # Red
    }
}


def get_class_info(class_idx: int) -> Dict:
    """Get detailed information about a vulnerability class."""
    return VULNERABILITY_CLASSES.get(class_idx, {
        "name": "Unknown",
        "description": "Unknown vulnerability type",
        "severity": "unknown",
        "color": "#6b7280"
    })


def get_risk_color(risk_level: str) -> str:
    """Get color for risk level visualization."""
    colors = {
        "safe": "#22c55e",
        "low": "#84cc16",
        "medium": "#eab308",
        "high": "#f97316",
        "critical": "#ef4444"
    }
    return colors.get(risk_level, "#6b7280")


def format_confidence(confidence: float) -> str:
    """Format confidence score for display."""
    return f"{confidence * 100:.1f}%"


def format_probabilities(probabilities: Dict[str, float]) -> Dict[str, str]:
    """Format probability distribution for display."""
    return {k: f"{v * 100:.1f}%" for k, v in probabilities.items()}


def load_contracts_from_file(file_path: str) -> List[str]:
    """Load smart contracts from a file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    return [content]


def validate_solidity_code(code: str) -> bool:
    """Basic validation that code looks like Solidity."""
    solidity_keywords = [
        'pragma', 'contract', 'function', 'uint', 'address',
        'mapping', 'require', 'emit', 'event', 'modifier'
    ]
    
    code_lower = code.lower()
    matches = sum(1 for kw in solidity_keywords if kw in code_lower)
    
    return matches >= 2  # At least 2 keywords


def calculate_labeling_savings(
    labeled_count: int,
    total_count: int,
    baseline_accuracy: float = 0.95,
    achieved_accuracy: float = 0.942
) -> Dict:
    """
    Calculate labeling cost savings for research reporting.
    
    Args:
        labeled_count: Number of labeled samples used
        total_count: Total dataset size
        baseline_accuracy: Accuracy with full labeling
        achieved_accuracy: Accuracy with reduced labeling
        
    Returns:
        Dictionary with cost-benefit analysis
    """
    if total_count == 0:
        return {"error": "Invalid total count"}
    
    labeling_ratio = labeled_count / total_count
    cost_reduction = 1.0 - labeling_ratio
    accuracy_drop = baseline_accuracy - achieved_accuracy
    
    return {
        "labeled_samples": labeled_count,
        "total_samples": total_count,
        "labeling_ratio": f"{labeling_ratio:.1%}",
        "cost_reduction": f"{cost_reduction:.1%}",
        "baseline_accuracy": f"{baseline_accuracy:.1%}",
        "achieved_accuracy": f"{achieved_accuracy:.1%}",
        "accuracy_difference": f"{accuracy_drop:.1%}",
        "efficiency_score": achieved_accuracy / labeling_ratio if labeling_ratio > 0 else 0
    }
