"""
Model Verification Script
=========================

Loads a trained checkpoint, runs inference on a validation CSV, and prints:
- sample predictions
- accuracy
- confusion matrix
- per-class precision / recall / F1

Expected validation CSV columns:
- code: Solidity source code
- label (or vulnerability_type / class): ground-truth class label, optional

Example:
    python scripts/python/verify_model.py --csv backend/dataset/balanced_1000_dataset.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_CLASS_NAMES = {
    0: "Reentrancy",
    1: "Integer Overflow",
    2: "Timestamp Dependency",
    3: "Dangerous Delegatecall",
}


def _resolve_csv_path(csv_arg: str) -> Path:
    candidate = Path(csv_arg)
    if candidate.exists():
        return candidate

    fallback = PROJECT_ROOT / csv_arg
    if fallback.exists():
        return fallback

    raise FileNotFoundError(f"CSV file not found: {csv_arg}")


def _resolve_model_path(model_arg: str) -> Path:
    candidate = Path(model_arg)
    if candidate.exists():
        return candidate

    fallback = PROJECT_ROOT / model_arg
    if fallback.exists():
        return fallback

    raise FileNotFoundError(f"Model checkpoint not found: {model_arg}")


def _resolve_output_path(output_arg: str) -> Path:
    candidate = Path(output_arg)
    if candidate.is_absolute():
        return candidate
    return PROJECT_ROOT / candidate


def _get_label_column(columns: Sequence[str]) -> Optional[str]:
    for name in ("label", "labels", "vulnerability_type", "class", "target"):
        if name in columns:
            return name
    return None


def _label_to_index(value, class_names: dict[int, str]) -> Optional[int]:
    if pd.isna(value):
        return None

    if isinstance(value, (int, np.integer)):
        return int(value)

    if isinstance(value, float) and float(value).is_integer():
        return int(value)

    text = str(value).strip()
    if text.isdigit():
        return int(text)

    lowered = text.lower()
    for idx, name in class_names.items():
        if lowered == name.lower() or lowered in name.lower() or name.lower() in lowered:
            return idx

    return None


def _prepare_ground_truth(df: pd.DataFrame, label_column: Optional[str], class_names: dict[int, str]) -> Optional[List[int]]:
    if label_column is None:
        return None

    labels: List[int] = []
    for value in df[label_column].tolist():
        idx = _label_to_index(value, class_names)
        if idx is None:
            return None
        labels.append(idx)
    return labels


def _normalize_class_names(raw_class_names: dict) -> dict[int, str]:
    normalized = {}
    for key, value in raw_class_names.items():
        try:
            normalized[int(key)] = str(value)
        except Exception:
            continue
    return dict(sorted(normalized.items(), key=lambda item: item[0]))


def _balance_predictions_by_downsampling(
    df_predictions: pd.DataFrame,
    label_column: str = "predicted_label",
    random_state: int = 42,
) -> pd.DataFrame:
    if df_predictions.empty:
        return df_predictions.copy()

    grouped = df_predictions.groupby(label_column)
    min_count = grouped.size().min()

    balanced_parts = [
        group.sample(n=min_count, random_state=random_state)
        for _, group in grouped
    ]
    balanced_df = pd.concat(balanced_parts, axis=0).sample(frac=1.0, random_state=random_state)
    return balanced_df.reset_index(drop=True)


def evaluate_model(
    csv_path: Path,
    model_path: Path,
    sample_count: int = 5,
    max_rows: Optional[int] = None,
    batch_size: int = 16,
    save_predictions_to: Optional[Path] = None,
    save_balanced_to: Optional[Path] = None,
) -> None:
    from backend.model.infer import VulnerabilityInference

    print(f"Loading model checkpoint: {model_path}")
    inference = VulnerabilityInference(
        model_path=str(model_path),
        enable_active_learning=False,
        enable_semi_supervised=False,
    )

    class_names = _normalize_class_names(inference.CLASS_NAMES) or DEFAULT_CLASS_NAMES

    print(f"Model loaded: {inference.model_loaded}")
    print(f"Using checkpoint format: {'colab_head' if inference.using_colab_head_model else 'assbert_checkpoint_or_base_model'}")
    print(f"Detected classes: {class_names}")

    df = pd.read_csv(csv_path, on_bad_lines="skip", engine="python")
    if "code" not in df.columns:
        raise ValueError("Validation CSV must contain a 'code' column.")

    label_column = _get_label_column(df.columns)
    y_true = _prepare_ground_truth(df, label_column, class_names)

    if max_rows is not None:
        df = df.head(max_rows).copy()
        if y_true is not None:
            y_true = y_true[: len(df)]

    if len(df) == 0:
        raise ValueError("Validation CSV is empty after filtering.")

    codes = df["code"].fillna("").astype(str).tolist()

    print("\nSample predictions:")
    preview_results = []
    for start in range(0, min(len(codes), sample_count), batch_size):
        batch_codes = codes[start:start + batch_size]
        encoded = inference.tokenizer.tokenize_batch(batch_codes)
        input_ids = encoded["input_ids"].to(inference.device)
        attention_mask = encoded["attention_mask"].to(inference.device)

        with torch.no_grad():
            if inference.using_colab_head_model and inference.colab_classifier_head is not None:
                encoder_outputs = inference.model.encoder(input_ids=input_ids, attention_mask=attention_mask)
                cls_embedding = encoder_outputs.last_hidden_state[:, 0, :]
                logits = inference.colab_classifier_head(cls_embedding)
                probabilities = torch.softmax(logits, dim=-1)
            else:
                outputs = inference.model(input_ids=input_ids, attention_mask=attention_mask, return_embeddings=True)
                probabilities = outputs["probabilities"]

            confidences, predictions = torch.max(probabilities, dim=-1)

        for offset, (predicted_idx, confidence) in enumerate(zip(predictions.tolist(), confidences.tolist())):
            if len(preview_results) >= sample_count:
                break
            preview_results.append((start + offset, int(predicted_idx), float(confidence)))

    for index, predicted_idx, confidence in preview_results:
        predicted_label = class_names.get(predicted_idx, f"Class_{predicted_idx}")

        if y_true is not None:
            expected_idx = int(y_true[index])
            expected_label = class_names.get(expected_idx, f"Class_{expected_idx}")
            match_flag = "OK" if predicted_idx == expected_idx else "MISS"
            print(
                f"  [{match_flag}] sample {index}: predicted={predicted_label} ({confidence:.3f}) "
                f"ground_truth={expected_label}"
            )
        else:
            print(f"  sample {index}: predicted={predicted_label} ({confidence:.3f})")

    # Run the full evaluation only when ground truth labels are available.
    if y_true is None:
        if save_predictions_to is not None:
            codes_for_save = df["code"].fillna("").astype(str).tolist()
            pred_records = []
            for start in range(0, len(codes_for_save), batch_size):
                batch_codes = codes_for_save[start:start + batch_size]
                encoded = inference.tokenizer.tokenize_batch(batch_codes)
                input_ids = encoded["input_ids"].to(inference.device)
                attention_mask = encoded["attention_mask"].to(inference.device)

                with torch.no_grad():
                    if inference.using_colab_head_model and inference.colab_classifier_head is not None:
                        encoder_outputs = inference.model.encoder(input_ids=input_ids, attention_mask=attention_mask)
                        cls_embedding = encoder_outputs.last_hidden_state[:, 0, :]
                        logits = inference.colab_classifier_head(cls_embedding)
                        probabilities = torch.softmax(logits, dim=-1)
                    else:
                        outputs = inference.model(input_ids=input_ids, attention_mask=attention_mask, return_embeddings=True)
                        probabilities = outputs["probabilities"]

                    confidences, predictions = torch.max(probabilities, dim=-1)

                for offset, (predicted_idx, confidence) in enumerate(zip(predictions.tolist(), confidences.tolist())):
                    row_index = start + offset
                    probs_row = probabilities[offset].detach().cpu().tolist()
                    record = {
                        "row_index": row_index,
                        "code": codes_for_save[row_index],
                        "predicted_class": int(predicted_idx),
                        "predicted_label": class_names.get(int(predicted_idx), f"Class_{int(predicted_idx)}"),
                        "confidence": float(confidence),
                    }
                    for class_idx, class_name in class_names.items():
                        if class_idx < len(probs_row):
                            record[f"prob_{class_name}"] = float(probs_row[class_idx])
                    pred_records.append(record)

            pred_df = pd.DataFrame(pred_records)
            save_predictions_to.parent.mkdir(parents=True, exist_ok=True)
            pred_df.to_csv(save_predictions_to, index=False)
            print(f"Saved predicted labeled dataset: {save_predictions_to}")

            if save_balanced_to is not None:
                balanced_df = _balance_predictions_by_downsampling(pred_df, label_column="predicted_label")
                save_balanced_to.parent.mkdir(parents=True, exist_ok=True)
                balanced_df.to_csv(save_balanced_to, index=False)
                print(f"Saved balanced predicted labeled dataset: {save_balanced_to}")

        print("\nNo usable label column found. Skipping accuracy / confusion matrix / classification report.")
        return

    print("\nRunning full validation set evaluation...")
    full_predictions: List[int] = []
    full_confidences: List[float] = []

    for start in range(0, len(codes), batch_size):
        batch_codes = codes[start:start + batch_size]
        encoded = inference.tokenizer.tokenize_batch(batch_codes)
        input_ids = encoded["input_ids"].to(inference.device)
        attention_mask = encoded["attention_mask"].to(inference.device)

        with torch.no_grad():
            if inference.using_colab_head_model and inference.colab_classifier_head is not None:
                encoder_outputs = inference.model.encoder(input_ids=input_ids, attention_mask=attention_mask)
                cls_embedding = encoder_outputs.last_hidden_state[:, 0, :]
                logits = inference.colab_classifier_head(cls_embedding)
                probabilities = torch.softmax(logits, dim=-1)
            else:
                outputs = inference.model(input_ids=input_ids, attention_mask=attention_mask, return_embeddings=True)
                probabilities = outputs["probabilities"]

            confidences, predictions = torch.max(probabilities, dim=-1)

        full_predictions.extend(predictions.cpu().tolist())
        full_confidences.extend(confidences.cpu().tolist())

    accuracy = accuracy_score(y_true, full_predictions)
    labels = list(class_names.keys())
    matrix = confusion_matrix(y_true, full_predictions, labels=labels)
    report = classification_report(
        y_true,
        full_predictions,
        labels=labels,
        target_names=[class_names[i] for i in labels],
        digits=4,
        zero_division=0,
    )

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Average confidence: {float(np.mean(full_confidences)):.4f}")

    print("\nConfusion matrix:")
    print(
        pd.DataFrame(
            matrix,
            index=[f"true_{class_names[i]}" for i in labels],
            columns=[f"pred_{class_names[i]}" for i in labels],
        )
    )

    print("\nPer-class precision / recall / F1:")
    print(report)

    if save_predictions_to is not None:
        records = []
        for idx, (pred_idx, conf, true_idx) in enumerate(zip(full_predictions, full_confidences, y_true)):
            probs_row = [0.0] * len(class_names)
            # We do not keep full probability rows from the fast loop above; this pass fills key prediction fields.
            records.append(
                {
                    "row_index": idx,
                    "code": codes[idx],
                    "true_class": int(true_idx),
                    "true_label": class_names.get(int(true_idx), f"Class_{int(true_idx)}"),
                    "predicted_class": int(pred_idx),
                    "predicted_label": class_names.get(int(pred_idx), f"Class_{int(pred_idx)}"),
                    "confidence": float(conf),
                    "is_correct": bool(int(pred_idx) == int(true_idx)),
                }
            )

        pred_df = pd.DataFrame(records)
        save_predictions_to.parent.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(save_predictions_to, index=False)
        print(f"\nSaved predicted labeled dataset: {save_predictions_to}")

        if save_balanced_to is not None:
            balanced_df = _balance_predictions_by_downsampling(pred_df, label_column="predicted_label")
            save_balanced_to.parent.mkdir(parents=True, exist_ok=True)
            balanced_df.to_csv(save_balanced_to, index=False)
            print(f"Saved balanced predicted labeled dataset: {save_balanced_to}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify a trained smart-contract vulnerability model.")
    parser.add_argument(
        "--csv",
        default="backend/dataset/balanced_1000_dataset.csv",
        help="Path to a validation CSV with code and optional label column.",
    )
    parser.add_argument(
        "--model",
        default="models/solidity_model_colab/best_model.pt",
        help="Path to best_model.pt or a compatible checkpoint.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=5,
        help="Number of validation samples to print individually.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional cap on the number of rows to evaluate.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for inference during evaluation.",
    )
    parser.add_argument(
        "--save-predictions",
        type=str,
        default=None,
        help="Optional output CSV path for predicted labeled dataset.",
    )
    parser.add_argument(
        "--save-balanced",
        type=str,
        default=None,
        help="Optional output CSV path for balanced predicted labeled dataset (downsampled by predicted label).",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    csv_path = _resolve_csv_path(args.csv)
    model_path = _resolve_model_path(args.model)
    evaluate_model(
        csv_path=csv_path,
        model_path=model_path,
        sample_count=args.samples,
        max_rows=args.max_rows,
        batch_size=args.batch_size,
        save_predictions_to=_resolve_output_path(args.save_predictions) if args.save_predictions else None,
        save_balanced_to=_resolve_output_path(args.save_balanced) if args.save_balanced else None,
    )


if __name__ == "__main__":
    main()