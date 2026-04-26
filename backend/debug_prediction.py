"""
debug_prediction.py
===================
Run this script from the backend/ directory:

    cd backend
    python debug_prediction.py

It will print:
  1. Which checkpoint is loaded and what format it has
  2. The live CLASS_NAMES mapping the model uses
  3. Per-class raw probabilities for a sample contract
  4. The final predicted class index and label

Usage: edit SAMPLE_CONTRACT at the bottom to test a specific contract.
"""

import sys
import json
import torch
import numpy as np
from pathlib import Path

# ── path fixes so we can import backend modules ──────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))          # backend/
sys.path.insert(0, str(Path(__file__).parent.parent))   # project root

# ── helper: inspect checkpoint file ──────────────────────────────────────────
def inspect_checkpoint(path: str):
    print(f"\n{'='*60}")
    print(f"CHECKPOINT INSPECTION: {path}")
    print(f"{'='*60}")
    p = Path(path)
    if not p.exists():
        print(f"  ✗ FILE NOT FOUND: {path}")
        return

    ckpt = torch.load(path, map_location="cpu")
    print(f"  Type of checkpoint object : {type(ckpt).__name__}")

    if isinstance(ckpt, dict):
        print(f"  Top-level keys            : {list(ckpt.keys())[:15]}")

        if "model_state_dict" in ckpt:
            print(f"  ✓ Format                  : ASSBert full checkpoint")
            print(f"  num_classes stored        : {ckpt.get('num_classes', 'NOT STORED')}")
            print(f"  epoch stored              : {ckpt.get('epoch', 'N/A')}")
            # inspect classifier head shape
            sd = ckpt["model_state_dict"]
            cls_keys = [k for k in sd if "classifier" in k or "fc" in k or "linear" in k]
            for k in cls_keys[-6:]:
                print(f"    layer [{k}] shape: {sd[k].shape}")

        elif all(str(k).startswith("net.") for k in ckpt.keys()):
            print(f"  ✓ Format                  : Colab classifier-head only")
            out_features = ckpt["net.6.weight"].shape[0]
            print(f"  Output classes            : {out_features}")
            for k, v in ckpt.items():
                print(f"    [{k}] shape: {v.shape}")

        else:
            print(f"  ? Unrecognised format — inspect keys manually.")
    else:
        print(f"  ? Checkpoint is not a dict — it is a {type(ckpt).__name__}")


# ── helper: run inference and dump full debug info ────────────────────────────
def debug_inference(contract_code: str, model_path: str = None):
    from model.infer import VulnerabilityInference

    print(f"\n{'='*60}")
    print("INFERENCE ENGINE DEBUG")
    print(f"{'='*60}")

    engine = VulnerabilityInference(
        model_path=model_path,
        enable_active_learning=False,
        enable_semi_supervised=False
    )

    print(f"\n  model_loaded              : {engine.model_loaded}")
    print(f"  using_colab_head_model    : {engine.using_colab_head_model}")
    print(f"  NUM_CLASSES               : {engine.NUM_CLASSES}")
    print(f"  CLASS_NAMES               : {engine.CLASS_NAMES}")
    print(f"  device                    : {engine.device}")

    # Raw predict (no decision engine)
    result = engine.predict(contract_code, return_all_probs=True)
    probs  = result["probabilities"]
    pred   = result["predicted_class"]
    label  = result["predicted_label"]
    conf   = result["confidence"]

    print(f"\n{'─'*60}")
    print("RAW MODEL OUTPUT")
    print(f"{'─'*60}")
    print(f"  {'Class':>5}  {'Label':<30}  {'Probability':>12}")
    print(f"  {'─'*5}  {'─'*30}  {'─'*12}")
    for idx, p in enumerate(probs):
        marker = "  <<<" if idx == pred else ""
        name = engine.CLASS_NAMES.get(idx, f"Class_{idx}")
        print(f"  {idx:>5}  {name:<30}  {p:>12.6f}{marker}")

    print(f"\n  → Predicted class index   : {pred}")
    print(f"  → Predicted label         : {label}")
    print(f"  → Confidence              : {conf:.4f} ({conf*100:.2f}%)")

    # Decision engine output
    de_result = engine.decision_engine.process(probabilities=probs, contract_id="debug")
    print(f"\n{'─'*60}")
    print("DECISION ENGINE OUTPUT")
    print(f"{'─'*60}")
    print(f"  predicted_class           : {de_result.predicted_class}")
    print(f"  predicted_label           : {de_result.predicted_label}")
    print(f"  decision_outcome          : {de_result.decision_outcome}")
    print(f"  risk_level                : {de_result.risk_level}")
    print(f"  confidence_score          : {de_result.confidence_score:.4f}")
    print(f"  uncertainty_entropy       : {de_result.uncertainty_entropy:.4f}")
    print(f"  uncertainty_margin        : {de_result.uncertainty_margin:.4f}")

    return result


# ── locate the model that main.py will actually load ─────────────────────────
def find_active_model_path():
    """Mirrors the lookup logic in main.py lifespan()."""
    candidates = [
        "./models/solidity_model_colab/best_model.pt",
        "../models/solidity_model_colab/best_model.pt",
    ]
    for p in candidates:
        if Path(p).exists():
            return str(Path(p).resolve())
    return None


# ═════════════════════════════════════════════════════════════════════════════
# EDIT THIS CONTRACT to test a specific wrong prediction
# ═════════════════════════════════════════════════════════════════════════════
SAMPLE_CONTRACT = """
pragma solidity ^0.4.18;
contract SimpleBank {
    mapping(address => uint256) public balances;

    function deposit() public payable {
        balances[msg.sender] += msg.value;
    }

    function withdraw(uint256 amount) public {
        require(balances[msg.sender] >= amount);
        msg.sender.call.value(amount)();   // vulnerable: external call before state update
        balances[msg.sender] -= amount;
    }
}
"""

if __name__ == "__main__":
    # 1. Determine which checkpoint main.py would load
    active_path = find_active_model_path()
    print(f"\n🔍 Active model path (as resolved by main.py): {active_path or 'NONE — base weights only'}")

    # 2. Inspect the checkpoint file itself
    if active_path:
        inspect_checkpoint(active_path)

    # Also inspect the alternative Colab checkpoint in backend/
    alt = str(Path(__file__).parent / "solidity_model (1)" / "best_model.pt")
    if Path(alt).exists():
        inspect_checkpoint(alt)

    # 3. Run full inference debug
    debug_inference(SAMPLE_CONTRACT, model_path=active_path)

    print(f"\n{'='*60}")
    print("DIAGNOSIS COMPLETE")
    print(f"{'='*60}")
    print("""
Key things to check:
  • If 'model_loaded' is False → the checkpoint didn't load. Predictions
    come from random base weights — fix the path or checkpoint format.

  • If CLASS_NAMES doesn't match the trained labels → the index-to-label
    mapping is wrong. Update CLASS_NAMES in infer.py to match training order.

  • If the top probability is low (<0.5) and spread evenly → the model
    is uncertain; consider retraining with more data.

  • If one class always wins with high confidence but is wrong →
    the model has a class bias; check training data distribution.
""")
