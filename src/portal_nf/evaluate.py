from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

from portal_nf.config import dump_json, load_config, with_overrides
from portal_nf.data import NetFlowDataModule
from portal_nf.data_sources import FAMILY_NAMES
from portal_nf.module import PortalLitModule
from portal_nf.utils import newest_checkpoint, seed_everything


def _resolve_batch_size(config: dict[str, Any]) -> int:
    batch_size = config["training"]["batch_size"]
    if batch_size != "auto":
        return int(batch_size)
    tuning_path = (
        Path(config["run"]["output_dir"]) / "hardware" / "l4_tuning.json"
    )
    if not tuning_path.exists():
        return 4096
    return int(json.loads(tuning_path.read_text(encoding="utf-8"))["recommended"])


def _find_checkpoint(
    config: dict[str, Any], run_id: str, requested: str
) -> Path:
    if requested != "auto":
        path = Path(requested).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    run_dir = (
        Path(config["run"]["output_dir"]) / "runs" / run_id / "finetune"
    )
    summary_path = run_dir / "training_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        recorded = Path(summary.get("best_model_path", ""))
        if recorded.exists():
            return recorded
        if recorded.name:
            local = run_dir / "checkpoints" / recorded.name
            if local.exists():
                return local
    checkpoint = newest_checkpoint(
        [
            run_dir / "checkpoints" / "last.ckpt",
            *run_dir.glob("checkpoints/*.ckpt"),
            *run_dir.glob("recovery/*.ckpt"),
        ]
    )
    if checkpoint is None:
        raise FileNotFoundError(f"No fine-tuning checkpoint found below {run_dir}")
    return checkpoint


@torch.inference_mode()
def _collect(
    model: PortalLitModule,
    loader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    model.to(device)
    collected: dict[str, list[Any]] = defaultdict(list)
    for batch in loader:
        tensor_batch = {
            key: value.to(device, non_blocking=True)
            for key, value in batch.items()
            if isinstance(value, torch.Tensor)
        }
        output = model(tensor_batch)
        collected["probability"].append(
            torch.sigmoid(output.binary_logits).cpu().numpy()
        )
        collected["family_prediction"].append(
            output.family_logits.argmax(dim=-1).cpu().numpy()
        )
        for key in ("label", "family", "timestamp"):
            collected[key].append(batch[key].cpu().numpy())
        collected["attack"].extend(batch["attack"])
    return {
        "probability": np.concatenate(collected["probability"]),
        "family_prediction": np.concatenate(collected["family_prediction"]),
        "label": np.concatenate(collected["label"]).astype(np.int64),
        "family": np.concatenate(collected["family"]).astype(np.int64),
        "timestamp": np.concatenate(collected["timestamp"]).astype(np.int64),
        "attack": np.asarray(collected["attack"], dtype="<U40"),
    }


def _expected_calibration_error(
    labels: np.ndarray, probabilities: np.ndarray, bins: int = 15
) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        include = (
            (probabilities >= left) & (probabilities < right)
            if right < 1.0
            else (probabilities >= left) & (probabilities <= right)
        )
        if not include.any():
            continue
        confidence = probabilities[include].mean()
        accuracy = labels[include].mean()
        value += include.mean() * abs(confidence - accuracy)
    return float(value)


def _classification_metrics(
    labels: np.ndarray, probabilities: np.ndarray
) -> dict[str, float | None]:
    predictions = (probabilities >= 0.5).astype(np.int64)
    two_classes = len(np.unique(labels)) == 2
    return {
        "auroc": float(roc_auc_score(labels, probabilities))
        if two_classes
        else None,
        "auprc": float(average_precision_score(labels, probabilities))
        if two_classes
        else None,
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, predictions))
        if two_classes
        else None,
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "brier": float(brier_score_loss(labels, probabilities)),
        "ece_15": _expected_calibration_error(labels, probabilities),
    }


def _bootstrap_intervals(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> dict[str, list[float] | None]:
    if samples <= 0:
        return {}
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {"auroc": [], "auprc": [], "f1": []}
    for _ in range(samples):
        indices = rng.integers(0, len(labels), len(labels))
        sampled_labels = labels[indices]
        if len(np.unique(sampled_labels)) < 2:
            continue
        sampled_probabilities = probabilities[indices]
        predictions = (sampled_probabilities >= 0.5).astype(np.int64)
        values["auroc"].append(
            float(roc_auc_score(sampled_labels, sampled_probabilities))
        )
        values["auprc"].append(
            float(average_precision_score(sampled_labels, sampled_probabilities))
        )
        values["f1"].append(
            float(f1_score(sampled_labels, predictions, zero_division=0))
        )
    return {
        name: (
            [
                float(np.quantile(metric_values, 0.025)),
                float(np.quantile(metric_values, 0.975)),
            ]
            if metric_values
            else None
        )
        for name, metric_values in values.items()
    }


def _conformal_threshold(
    labels: np.ndarray, probabilities: np.ndarray, alpha: float
) -> float:
    true_probability = np.where(labels == 1, probabilities, 1.0 - probabilities)
    scores = 1.0 - true_probability
    quantile_level = min(1.0, math.ceil((len(scores) + 1) * (1 - alpha)) / len(scores))
    return float(np.quantile(scores, quantile_level, method="higher"))


def _conformal_metrics(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict[str, float]:
    include_zero = probabilities <= threshold
    include_one = (1.0 - probabilities) <= threshold
    set_size = include_zero.astype(np.int64) + include_one.astype(np.int64)
    accepted = set_size == 1
    predictions = include_one.astype(np.int64)
    covered = np.where(labels == 1, include_one, include_zero)
    return {
        "threshold": threshold,
        "coverage": float(covered.mean()),
        "singleton_acceptance_rate": float(accepted.mean()),
        "selective_error_rate": (
            float((predictions[accepted] != labels[accepted]).mean())
            if accepted.any()
            else float("nan")
        ),
        "mean_prediction_set_size": float(set_size.mean()),
        "empty_set_rate": float((set_size == 0).mean()),
    }


def _write_predictions(path: Path, predictions: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "timestamp",
                "attack",
                "true_label",
                "probability_attack",
                "predicted_label",
                "true_family",
                "predicted_family",
            ]
        )
        for index in range(len(predictions["label"])):
            writer.writerow(
                [
                    int(predictions["timestamp"][index]),
                    predictions["attack"][index],
                    int(predictions["label"][index]),
                    float(predictions["probability"][index]),
                    int(predictions["probability"][index] >= 0.5),
                    FAMILY_NAMES[int(predictions["family"][index])],
                    FAMILY_NAMES[int(predictions["family_prediction"][index])],
                ]
            )


def _write_per_attack(path: Path, predictions: dict[str, np.ndarray]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "attack",
                "rows",
                "true_attack_rate",
                "predicted_attack_rate",
                "mean_attack_probability",
            ]
        )
        for attack in sorted(np.unique(predictions["attack"])):
            selected = predictions["attack"] == attack
            writer.writerow(
                [
                    attack,
                    int(selected.sum()),
                    float(predictions["label"][selected].mean()),
                    float((predictions["probability"][selected] >= 0.5).mean()),
                    float(predictions["probability"][selected].mean()),
                ]
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a PORTAL-NF checkpoint")
    parser.add_argument("--config", required=True)
    parser.add_argument("--held-out")
    parser.add_argument("--run-id")
    parser.add_argument("--checkpoint", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = with_overrides(
        load_config(args.config), held_out=args.held_out, run_id=args.run_id
    )
    seed_everything(int(config["seed"]))
    run_id = config["run"]["id"]
    checkpoint = _find_checkpoint(config, run_id, args.checkpoint)
    run_dir = (
        Path(config["run"]["output_dir"]) / "runs" / run_id / "finetune"
    ).resolve()
    output_dir = run_dir / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    batch_size = min(
        _resolve_batch_size(config),
        int(config["evaluation"].get("batch_size", 8192)),
    )
    data_module = NetFlowDataModule(config, batch_size=batch_size)
    data_module.prepare_data()
    data_module.setup("test")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PortalLitModule.load_from_checkpoint(
        checkpoint, map_location=device
    )
    print(f"[evaluate] checkpoint={checkpoint} device={device}")
    calibration = _collect(
        model, data_module.calibration_dataloader(), device
    )
    test = _collect(model, data_module.test_dataloader(), device)

    alpha = float(config["evaluation"].get("conformal_alpha", 0.1))
    threshold = _conformal_threshold(
        calibration["label"], calibration["probability"], alpha
    )
    metrics = _classification_metrics(test["label"], test["probability"])
    intervals = _bootstrap_intervals(
        test["label"],
        test["probability"],
        samples=int(config["evaluation"].get("bootstrap_samples", 200)),
        seed=int(config["seed"]),
    )
    matrix = confusion_matrix(
        test["label"], (test["probability"] >= 0.5).astype(np.int64), labels=[0, 1]
    )
    conformal = _conformal_metrics(
        test["label"], test["probability"], threshold
    )
    family_macro_f1 = f1_score(
        test["family"],
        test["family_prediction"],
        average="macro",
        zero_division=0,
    )
    summary = {
        "run_id": run_id,
        "held_out": config["data"]["held_out"],
        "checkpoint": str(checkpoint),
        "rows": len(test["label"]),
        "metrics": {**metrics, "family_macro_f1": float(family_macro_f1)},
        "bootstrap_95_percent_ci": intervals,
        "conformal": {"alpha": alpha, **conformal},
        "confusion_matrix": matrix.tolist(),
    }
    dump_json(summary, output_dir / "metrics.json")
    np.savetxt(
        output_dir / "confusion_matrix.csv",
        matrix,
        delimiter=",",
        fmt="%d",
        header="predicted_benign,predicted_attack",
        comments="",
    )
    _write_per_attack(output_dir / "per_attack.csv", test)
    if bool(config["evaluation"].get("save_predictions", True)):
        _write_predictions(output_dir / "predictions.csv.gz", test)
    print(json.dumps(summary, indent=2))
    print(f"[done] metrics exported to {output_dir}")


if __name__ == "__main__":
    main()

