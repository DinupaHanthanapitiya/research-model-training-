# -*- coding: utf-8 -*-
"""
Model Work Matrix – Solidity Vulnerability Detection
======================================================
Generates a full evaluation matrix for the trained model including:
  - Confusion Matrix
  - Per-Class: Precision, Recall, F1, Support
  - Overall: Accuracy, Macro-F1, Weighted-F1
  - Tri-modal Confidence Zone Distribution
  - Active Learning (AL), Defer, and Semi-Supervised (SSL) zone stats

Usage:
    python model_evaluation_matrix.py
    python model_evaluation_matrix.py --model_dir "backend/solidity_model (1)"
    python model_evaluation_matrix.py --model_dir "solidity_model" --csv dataset/test.csv

Architecture reproduced from training code:
    CodeBERT (microsoft/codebert-base)
        → [CLS] token (768-dim)
        → Linear(768→256) → ReLU → Dropout(0.3)
        → Linear(256→128) → ReLU → Dropout(0.3)
        → Linear(128→num_classes)
"""

import os
import sys
import json
import argparse
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
#  MLP CLASSIFIER  (exact architecture from training)
# ──────────────────────────────────────────────────────────────
class MLP(nn.Module):
    """
    Exactly matches the Colab-trained MLP head.

    Layers (key: net.X.weight in state_dict):
        net.0  → Linear(768, 256)
        net.2  → Linear(256, 128)   [net.1=ReLU, net.2=Dropout handled separately]
        net.6  → Linear(128, num_classes)

    Actual Sequential indices:
        0: Linear(768 → 256)
        1: ReLU
        2: Dropout(0.3)
        3: Linear(256 → 128)
        4: ReLU
        5: Dropout(0.3)
        6: Linear(128 → num_classes)
    """
    def __init__(self, input_dim: int = 768, num_classes: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),      # net.0
            nn.ReLU(),                       # net.1
            nn.Dropout(0.3),                 # net.2
            nn.Linear(256, 128),             # net.3
            nn.ReLU(),                       # net.4
            nn.Dropout(0.3),                 # net.5
            nn.Linear(128, num_classes)      # net.6
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ──────────────────────────────────────────────────────────────
#  MODEL LOADER
# ──────────────────────────────────────────────────────────────
def load_model(model_dir: str, device: str = "cpu"):
    """
    Load the trained MLP and class name mapping from model_dir.

    Handles three checkpoint formats:
      1. Raw state_dict with 'net.*' keys  (Colab export)
      2. Wrapped {'model_state_dict': ..., 'num_classes': ...}  (train.py format)
      3. Direct state_dict without prefix
    """
    model_path = Path(model_dir) / "best_model.pt"
    if not model_path.exists():
        raise FileNotFoundError(
            f"[ERROR] best_model.pt not found at: {model_path}\n"
            f"  Make sure you extracted solidity_model.zip into: {model_dir}"
        )

    checkpoint = torch.load(model_path, map_location=device)

    # Unwrap nested checkpoint
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        num_classes = int(checkpoint.get("num_classes", 5))
    else:
        state_dict = checkpoint

    # Detect num_classes from final linear layer
    if "net.6.weight" in state_dict:
        num_classes = state_dict["net.6.weight"].shape[0]
    elif "6.weight" in state_dict:
        num_classes = state_dict["6.weight"].shape[0]
        # Re-prefix
        state_dict = {f"net.{k}": v for k, v in state_dict.items()}
    else:
        num_classes = 5  # Safe fallback

    model = MLP(input_dim=768, num_classes=num_classes).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    # Load class names
    class_names_path = Path(model_dir) / "class_names.json"
    if class_names_path.exists():
        with open(class_names_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        # Handle both clean names AND raw folder-path values, e.g.:
        #   "./Dataset/dangerous delegatecall (DE)/"  →  "Dangerous Delegatecall"
        def _clean_class_name(raw_val: str) -> str:
            import re
            # Strip path separators, extract the base folder name
            name = raw_val.strip().rstrip("/").rstrip("\\").split("/")[-1].split("\\")[-1]
            # Remove parenthetical abbreviation, e.g. " (DE)"
            name = re.sub(r"\s*\([^)]*\)\s*$", "", name).strip()
            return name.title()  # Title-case for display
        class_names = {int(k): _clean_class_name(str(v)) for k, v in raw.items()}
    else:
        # Alphabetical order of training folders (from user description)
        defaults = {
            4: {0: "Dangerous Delegatecall", 1: "Integer Overflow",
                2: "Reentrancy",            3: "Timestamp Dependency"},
            5: {0: "Dangerous Delegatecall", 1: "Integer Overflow",
                2: "Reentrancy",            3: "Safe",
                4: "Timestamp Dependency"},
        }
        class_names = defaults.get(num_classes,
                                   {i: f"Class_{i}" for i in range(num_classes)})
        print(f"[WARN] class_names.json not found – using built-in default for {num_classes} classes.")

    print(f"[OK] Model loaded: {num_classes} classes, device={device}")
    for idx, name in class_names.items():
        print(f"       Class {idx}: {name}")

    return model, class_names


# ──────────────────────────────────────────────────────────────
#  EMBEDDING EXTRACTION  (CodeBERT [CLS])
# ──────────────────────────────────────────────────────────────
def load_codebert(device: str = "cpu"):
    """Load CodeBERT tokenizer + encoder (cached after first run)."""
    from transformers import AutoTokenizer, AutoModel
    print("[...] Loading CodeBERT (requires internet on FIRST run only)...")
    tok = AutoTokenizer.from_pretrained("microsoft/codebert-base")
    enc = AutoModel.from_pretrained("microsoft/codebert-base").to(device)
    enc.eval()
    print("[OK] CodeBERT loaded.")
    return tok, enc


def get_embedding(code: str, tokenizer, encoder, device: str = "cpu") -> torch.Tensor:
    """Tokenize code and return 768-dim [CLS] embedding."""
    if not code or not code.strip():
        raise ValueError("Code is empty.")

    cleaned = " ".join(line.strip() for line in code.splitlines() if line.strip())

    enc = tokenizer(
        cleaned,
        max_length=512,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        out = encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]  # [1, 768]

    return cls


# ──────────────────────────────────────────────────────────────
#  EVALUATION UTILITIES
# ──────────────────────────────────────────────────────────────
def predict_single(code: str, mlp, tokenizer, encoder, device: str = "cpu"):
    """Run a single prediction and return (class_idx, confidence, all_probs)."""
    emb = get_embedding(code, tokenizer, encoder, device)
    with torch.no_grad():
        logits = mlp(emb)
        probs  = F.softmax(logits, dim=-1)[0].cpu().numpy()
    predicted_idx = int(np.argmax(probs))
    confidence    = float(probs[predicted_idx])
    return predicted_idx, confidence, probs


def compute_metrics(y_true: list, y_pred: list, class_names: dict):
    """Compute confusion matrix, precision, recall, F1 per class and overall."""
    from collections import defaultdict

    classes = sorted(class_names.keys())
    n = len(classes)

    # Confusion matrix [true][pred]
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in classes and p in classes:
            cm[classes.index(t)][classes.index(p)] += 1

    per_class = {}
    for i, cls_idx in enumerate(classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        support   = int(cm[i, :].sum())

        per_class[cls_idx] = {
            "name"     : class_names[cls_idx],
            "precision": round(precision, 4),
            "recall"   : round(recall,    4),
            "f1"       : round(f1,        4),
            "support"  : support,
        }

    accuracy        = sum(y_t == y_p for y_t, y_p in zip(y_true, y_pred)) / len(y_true)
    macro_f1        = np.mean([v["f1"] for v in per_class.values()])
    total_support   = len(y_true)
    weighted_f1     = sum(
        v["f1"] * v["support"] for v in per_class.values()
    ) / total_support if total_support > 0 else 0.0

    return {
        "confusion_matrix": cm,
        "per_class"       : per_class,
        "accuracy"        : round(accuracy,    4),
        "macro_f1"        : round(macro_f1,    4),
        "weighted_f1"     : round(weighted_f1, 4),
        "total_samples"   : total_support,
        "class_order"     : classes,
    }


def compute_confidence_zones(confidences: list):
    """
    Tri-modal confidence triage (from integrated_training.py thresholds):
      - AL Zone   : confidence < 0.60  → route to human expert
      - Defer Zone: 0.60 ≤ confidence < 0.85  → hold, don't label
      - SSL Zone  : confidence ≥ 0.85  → pseudo-label automatically
    """
    al_thr  = 0.60
    ssl_thr = 0.85

    al_zone    = [c for c in confidences if c < al_thr]
    defer_zone = [c for c in confidences if al_thr <= c < ssl_thr]
    ssl_zone   = [c for c in confidences if c >= ssl_thr]
    total      = len(confidences)

    def stats(zone):
        if not zone:
            return {"count": 0, "pct": 0.0, "avg_conf": 0.0, "min": 0.0, "max": 0.0}
        return {
            "count"   : len(zone),
            "pct"     : round(len(zone) / total * 100, 1),
            "avg_conf": round(float(np.mean(zone)), 4),
            "min"     : round(float(np.min(zone)), 4),
            "max"     : round(float(np.max(zone)), 4),
        }

    return {
        "al_zone"   : stats(al_zone),
        "defer_zone": stats(defer_zone),
        "ssl_zone"  : stats(ssl_zone),
        "total"     : total,
    }


# ──────────────────────────────────────────────────────────────
#  PRINTING UTILITIES
# ──────────────────────────────────────────────────────────────
RESET = "\033[0m"
BOLD  = "\033[1m"
GREEN = "\033[92m"
CYAN  = "\033[96m"
YELLOW= "\033[93m"
RED   = "\033[91m"
BLUE  = "\033[94m"

def hdr(title: str, width: int = 68):
    print(f"\n{BOLD}{CYAN}{'═'*width}")
    print(f"  {title}")
    print(f"{'═'*width}{RESET}")

def print_confusion_matrix(cm: np.ndarray, class_names: dict, class_order: list):
    hdr("CONFUSION MATRIX  (rows = True, cols = Predicted)")
    short = {i: name[:10].ljust(11) for i, name in class_names.items()}
    header = "True \\ Pred  |  " + "  ".join(short[c] for c in class_order)
    print(f"{BOLD}{header}{RESET}")
    print("-" * len(header))
    for i, true_cls in enumerate(class_order):
        row_label = short[true_cls]
        row_vals  = "  ".join(
            f"{BOLD}{GREEN}{cm[i][j]:5d}{RESET}" if i == j else f"{cm[i][j]:5d}"
            for j in range(len(class_order))
        )
        print(f"  {row_label} |  {row_vals}")

def print_per_class_metrics(per_class: dict):
    hdr("PER-CLASS METRICS")
    print(f"{BOLD}{'Class':<26} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}{RESET}")
    print("-" * 70)
    for cls_idx, m in per_class.items():
        f1_col = GREEN if m["f1"] >= 0.80 else YELLOW if m["f1"] >= 0.60 else RED
        print(
            f"  {m['name']:<24} "
            f"{m['precision']:>10.4f} "
            f"{m['recall']:>10.4f} "
            f"{f1_col}{m['f1']:>10.4f}{RESET} "
            f"{m['support']:>10}"
        )

def print_overall_metrics(metrics: dict):
    hdr("OVERALL PERFORMANCE METRICS")
    acc   = metrics["accuracy"]
    mf1   = metrics["macro_f1"]
    wf1   = metrics["weighted_f1"]
    n     = metrics["total_samples"]

    acc_col = GREEN if acc >= 0.80 else YELLOW if acc >= 0.60 else RED
    print(f"  Total Samples   : {BOLD}{n}{RESET}")
    print(f"  Accuracy        : {acc_col}{BOLD}{acc:.4f}  ({acc*100:.2f}%){RESET}")
    print(f"  Macro F1        : {BOLD}{mf1:.4f}{RESET}")
    print(f"  Weighted F1     : {BOLD}{wf1:.4f}{RESET}")

def print_confidence_zones(zones: dict):
    hdr("TRI-MODAL CONFIDENCE TRIAGE  (from integrated_training.py thresholds)")
    t = zones["total"]
    print(f"  Total Predictions: {BOLD}{t}{RESET}\n")

    # AL Zone
    al = zones["al_zone"]
    print(f"  {RED}{BOLD}🔴 ACTIVE LEARNING ZONE  (conf < 0.60){RESET}")
    print(f"     → Route to HUMAN EXPERT  |  Count: {al['count']:>4}  ({al['pct']:>5.1f}%)")
    if al['count']:
        print(f"     → Avg Conf: {al['avg_conf']:.4f}   Min: {al['min']:.4f}   Max: {al['max']:.4f}")

    # Defer Zone
    df = zones["defer_zone"]
    print(f"\n  {YELLOW}{BOLD}🟡 DEFER ZONE  (0.60 ≤ conf < 0.85){RESET}")
    print(f"     → HOLD – wait for next iteration  |  Count: {df['count']:>4}  ({df['pct']:>5.1f}%)")
    if df['count']:
        print(f"     → Avg Conf: {df['avg_conf']:.4f}   Min: {df['min']:.4f}   Max: {df['max']:.4f}")

    # SSL Zone
    sl = zones["ssl_zone"]
    print(f"\n  {GREEN}{BOLD}🟢 SEMI-SUPERVISED ZONE  (conf ≥ 0.85){RESET}")
    print(f"     → AUTO PSEUDO-LABEL  |  Count: {sl['count']:>4}  ({sl['pct']:>5.1f}%)")
    if sl['count']:
        print(f"     → Avg Conf: {sl['avg_conf']:.4f}   Min: {sl['min']:.4f}   Max: {sl['max']:.4f}")


# ──────────────────────────────────────────────────────────────
#  BUILT-IN TEST SAMPLES  (known ground-truth examples)
# ──────────────────────────────────────────────────────────────
# class_names.json exact mapping (verified from solidity_model (1)/class_names.json):
#   0 → Dangerous Delegatecall
#   1 → Integer Overflow
#   2 → Reentrancy
#   3 → Safe
#   4 → Timestamp Dependency
BUILTIN_TEST_SAMPLES = [
    # ── Reentrancy (class 2) ─────────────────────────────────────
    {
        "label": 2,
        "name" : "Reentrancy",
        "code" : """
pragma solidity ^0.4.24;
contract Reentrancy {
    mapping(address => uint) public balances;
    function deposit() public payable { balances[msg.sender] += msg.value; }
    function withdraw() public {
        uint bal = balances[msg.sender];
        require(bal > 0);
        (bool sent,) = msg.sender.call.value(bal)("");
        require(sent);
        balances[msg.sender] = 0;
    }
}"""
    },
    # ── Dangerous Delegatecall (class 0) ─────────────────────────
    {
        "label": 0,
        "name" : "Dangerous Delegatecall",
        "code" : """
pragma solidity ^0.4.24;
contract DelegatecallVuln {
    address public owner;
    function execute(address target, bytes data) public {
        target.delegatecall(data);
    }
}"""
    },
    # ── Integer Overflow (class 1) ────────────────────────────────
    {
        "label": 1,
        "name" : "Integer Overflow",
        "code" : """
pragma solidity ^0.4.24;
contract IntOverflow {
    mapping(address => uint256) public balances;
    function transfer(address to, uint256 amount) public {
        require(balances[msg.sender] - amount >= 0);
        balances[msg.sender] -= amount;
        balances[to] += amount;
    }
}"""
    },
    # ── Safe (class 3) ────────────────────────────────────────────
    {
        "label": 3,
        "name" : "Safe",
        "code" : """
pragma solidity ^0.8.0;
contract SafeToken {
    mapping(address => uint256) private balances;
    event Transfer(address indexed from, address indexed to, uint256 value);
    function transfer(address to, uint256 amount) external {
        require(balances[msg.sender] >= amount, "Insufficient balance");
        balances[msg.sender] -= amount;
        balances[to] += amount;
        emit Transfer(msg.sender, to, amount);
    }
}"""
    },
    # ── Timestamp Dependency (class 4) ───────────────────────────
    {
        "label": 4,
        "name" : "Timestamp Dependency",
        "code" : """
pragma solidity ^0.4.24;
contract TimestampLottery {
    address public winner;
    function play() public payable {
        require(msg.value >= 1 ether);
        if (block.timestamp % 7 == 0) {
            winner = msg.sender;
            msg.sender.transfer(address(this).balance);
        }
    }
}"""
    },
]


# ──────────────────────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Model Work Matrix – Solidity Vulnerability Detection"
    )
    parser.add_argument(
        "--model_dir",
        default=os.path.join(os.path.dirname(__file__), "solidity_model (1)"),
        help="Path to the extracted model directory (contains best_model.pt and class_names.json)"
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="(Optional) Path to a CSV with columns: 'code' and 'label' (integer) for evaluation"
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{BOLD}{'='*68}")
    print(f"   MODEL WORK MATRIX – Solidity Vulnerability Detection")
    print(f"   Device : {device.upper()}")
    print(f"   Model  : {args.model_dir}")
    print(f"{'='*68}{RESET}")

    # ── 1. Load model ────────────────────────────────────────────
    mlp, class_names = load_model(args.model_dir, device)

    # ── 2. Load CodeBERT ─────────────────────────────────────────
    tokenizer, encoder = load_codebert(device)

    # ── 3. Determine test samples ────────────────────────────────
    test_samples = []  # list of (code_str, true_label_int)

    if args.csv:
        # User-supplied CSV
        try:
            import pandas as pd
            df = pd.read_csv(args.csv)
            if "code" not in df.columns or "label" not in df.columns:
                print("[ERROR] CSV must have 'code' and 'label' columns.")
                sys.exit(1)
            df = df.dropna(subset=["code", "label"])
            test_samples = [(str(row["code"]), int(row["label"])) for _, row in df.iterrows()]
            print(f"[OK] Loaded {len(test_samples)} samples from CSV: {args.csv}")
        except ImportError:
            print("[ERROR] pandas not installed. Run: pip install pandas")
            sys.exit(1)
    else:
        # Built-in test samples (one per class)
        print("\n[INFO] No CSV supplied – using built-in test samples (one per class).")
        # Dynamically resolve each sample's label from the loaded class_names map
        # so it stays correct even if user has a 4-class model
        name_to_idx = {nm.lower(): idx for idx, nm in class_names.items()}
        for s in BUILTIN_TEST_SAMPLES:
            label = s["label"]  # default (matches 5-class map)
            # Try to find index by matching name substring
            for key, idx in name_to_idx.items():
                if s["name"].lower() in key or key in s["name"].lower():
                    label = idx
                    break
            test_samples.append((s["code"], label))

    # ── 4. Run inference on all test samples ─────────────────────
    hdr("RUNNING INFERENCE")
    y_true, y_pred, all_confidences = [], [], []

    for i, (code, true_label) in enumerate(test_samples):
        label_name = class_names.get(true_label, f"Class_{true_label}")
        print(f"  [{i+1:>3}/{len(test_samples)}]  True: {label_name:<26}", end=" → ", flush=True)

        try:
            pred_idx, confidence, probs = predict_single(code, mlp, tokenizer, encoder, device)
            pred_name = class_names.get(pred_idx, f"Class_{pred_idx}")
            ok = "✅" if pred_idx == true_label else "❌"
            conf_col = GREEN if confidence >= 0.85 else YELLOW if confidence >= 0.60 else RED
            print(f"Pred: {pred_name:<26} Conf: {conf_col}{confidence:.4f}{RESET}  {ok}")

            y_true.append(true_label)
            y_pred.append(pred_idx)
            all_confidences.append(confidence)

        except Exception as e:
            print(f"ERROR: {e}")

    if not y_true:
        print("[ERROR] No predictions were generated. Check your inputs.")
        sys.exit(1)

    # ── 5. Compute and print metrics ─────────────────────────────
    metrics = compute_metrics(y_true, y_pred, class_names)
    zones   = compute_confidence_zones(all_confidences)

    print_confusion_matrix(metrics["confusion_matrix"], class_names, metrics["class_order"])
    print_per_class_metrics(metrics["per_class"])
    print_overall_metrics(metrics)
    print_confidence_zones(zones)

    # ── 6. Summary footer ────────────────────────────────────────
    hdr("MATRIX SUMMARY")
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    print(f"  Correct predictions : {BOLD}{GREEN}{correct}/{len(y_true)}{RESET}")
    print(f"  Accuracy            : {BOLD}{metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%){RESET}")
    print(f"  Macro F1            : {BOLD}{metrics['macro_f1']:.4f}{RESET}")
    print(f"  Weighted F1         : {BOLD}{metrics['weighted_f1']:.4f}{RESET}")
    print(f"\n  AL Zone  (needs human)    : {zones['al_zone']['count']:>4} samples  ({zones['al_zone']['pct']:.1f}%)")
    print(f"  Defer Zone (wait)         : {zones['defer_zone']['count']:>4} samples  ({zones['defer_zone']['pct']:.1f}%)")
    print(f"  SSL Zone  (auto-label)    : {zones['ssl_zone']['count']:>4} samples  ({zones['ssl_zone']['pct']:.1f}%)")
    print(f"\n{'═'*68}\n")


if __name__ == "__main__":
    main()
