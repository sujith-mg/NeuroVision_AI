"""
evaluate_classifier.py
Reproducible held-out test evaluation for NeuroVision AI EfficientNet-B0 classifier.

Produces real per-sample predictions, raw logits, confusion matrix, per-class
precision/recall/F1, ECE, Brier score, and selective risk-coverage curve.

Usage:
    D:\\pr\\NeuroVision_AI\\.venv\\Scripts\\python.exe evaluate_classifier.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.evaluation.classification_metrics import (
    compute_brier_score,
    compute_classification_report,
    compute_ece,
    compute_risk_coverage_curve,
)
from src.mlops.model_registry import DEFAULT_MODEL_REGISTRY, verify_checkpoint
from src.models.classifier import BrainTumorClassifier, CLASSES, CLASSIFIER_INPUT_SIZE
from src.preprocessing import IMAGENET_MEAN, IMAGENET_STD, apply_clahe


FOLDER_TO_IDX = {
    "glioma": 0,
    "meningioma": 1,
    "pituitary": 2,
    "notumor": 3,
}


class _TestMRIDataset(Dataset):
    def __init__(self, test_dir: Path):
        self.samples: list[tuple[Path, int]] = []
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        for folder, idx in FOLDER_TO_IDX.items():
            sub = test_dir / folder
            if not sub.exists():
                raise FileNotFoundError(f"Missing class folder: {sub}")
            for p in sorted(sub.iterdir()):
                if p.suffix.lower() in exts:
                    self.samples.append((p, idx))
        self.tf = transforms.Compose([
            transforms.Resize(CLASSIFIER_INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, label = self.samples[i]
        with Image.open(path) as img:
            arr = np.array(img.convert("RGB"), dtype=np.uint8)
        arr = apply_clahe(arr)
        tensor = self.tf(Image.fromarray(arr))
        return tensor, label, f"{path.parent.name}/{path.name}"


def main() -> None:
    test_dir = PROJECT_ROOT / "dataset" / "Testing"
    out_dir = PROJECT_ROOT / "project_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    integrity = verify_checkpoint(DEFAULT_MODEL_REGISTRY["classifier"])
    print(f"Classifier checkpoint status: {integrity.status} ({integrity.actual_sha256})")
    if not integrity.exists:
        raise FileNotFoundError(integrity.message)

    ds = _TestMRIDataset(test_dir)
    print(f"Evaluating {len(ds)} held-out test images from dataset/Testing ...")
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)

    clf = BrainTumorClassifier()
    if not clf.load_model():
        raise RuntimeError("Failed to load classifier model.")
    model = clf.get_model()
    device = clf.device

    all_true: list[int] = []
    all_pred: list[int] = []
    all_probs: list[np.ndarray] = []
    all_logits: list[np.ndarray] = []
    all_names: list[str] = []

    with torch.no_grad():
        for tensors, labels, names in loader:
            logits = model(tensors.to(device))
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)

            all_true.extend(labels.tolist())
            all_pred.extend(preds.cpu().tolist())
            all_probs.append(probs.cpu().numpy())
            all_logits.append(logits.cpu().numpy())
            all_names.extend(names)

    probs_arr = np.concatenate(all_probs, axis=0)
    logits_arr = np.concatenate(all_logits, axis=0)
    confidences = probs_arr.max(axis=1)

    rows = []
    for i in range(len(all_names)):
        t_idx = all_true[i]
        p_idx = all_pred[i]
        rows.append({
            "image": all_names[i],
            "true_label": t_idx,
            "true_class": CLASSES[t_idx],
            "pred_label": p_idx,
            "pred_class": CLASSES[p_idx],
            "correct": bool(t_idx == p_idx),
            "confidence": float(confidences[i]),
            "prob_glioma": float(probs_arr[i, 0]),
            "prob_meningioma": float(probs_arr[i, 1]),
            "prob_pituitary": float(probs_arr[i, 2]),
            "prob_healthy": float(probs_arr[i, 3]),
            "logit_glioma": float(logits_arr[i, 0]),
            "logit_meningioma": float(logits_arr[i, 1]),
            "logit_pituitary": float(logits_arr[i, 2]),
            "logit_healthy": float(logits_arr[i, 3]),
        })

    csv_path = out_dir / "classifier_test_predictions.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    cls_rep = compute_classification_report(all_true, all_pred, class_names=CLASSES)
    ece_rep = compute_ece(all_true, probs_arr, num_bins=10)
    brier = compute_brier_score(all_true, probs_arr)
    rc_curve = compute_risk_coverage_curve(all_true, all_pred, confidences)

    summary = {
        "model": "EfficientNet-B0 Classifier",
        "version": "v1.0",
        "checkpoint_sha256": integrity.actual_sha256,
        "dataset": "dataset/Testing (400 per class)",
        "num_samples": cls_rep["num_samples"],
        "accuracy": cls_rep["accuracy"],
        "macro_precision": cls_rep["macro_precision"],
        "macro_recall": cls_rep["macro_recall"],
        "macro_f1": cls_rep["macro_f1"],
        "confusion_matrix": cls_rep["confusion_matrix"],
        "labels": cls_rep["labels"],
        "per_class": cls_rep["per_class"],
        "ece_10_bins": ece_rep["ece"],
        "brier_score": brier,
        "risk_coverage_curve": rc_curve,
        "note": "Raw uncalibrated softmax evaluation on held-out test set. Never fit temperature scaling on this split.",
    }
    json_path = out_dir / "classifier_eval_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved: {csv_path}")
    print(f"Saved: {json_path}")
    print(f"Accuracy: {summary['accuracy']*100:.2f}% | Macro F1: {summary['macro_f1']:.4f} | ECE: {summary['ece_10_bins']:.4f} | Brier: {summary['brier_score']:.4f}")


if __name__ == "__main__":
    main()
