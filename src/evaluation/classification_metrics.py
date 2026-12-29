"""
src/evaluation/classification_metrics.py
Classification, calibration, and selective-prediction metrics for NeuroVision AI 2.0.

Handles class imbalance, empty subsets, NaN/Inf rejection, and explicitly
documents denominators for selective risk and coverage.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def _validate_labels(y_true: Sequence[int], y_pred: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.ndim != 1 or yp.ndim != 1 or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty 1D sequences.")
    if yt.shape != yp.shape:
        raise ValueError(f"y_true shape {yt.shape} does not match y_pred shape {yp.shape}.")
    return yt.astype(np.int64), yp.astype(np.int64)


def _validate_probs(probs: np.ndarray, n_samples: int) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != n_samples or arr.shape[1] < 2:
        raise ValueError(f"probs must have shape ({n_samples}, >=2), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("probs contains NaN or infinite values.")
    if np.any(arr < 0.0) or np.any(arr > 1.0 + 1e-6):
        raise ValueError("probs values must be in [0, 1].")
    return arr


def compute_classification_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Optional[Sequence[str]] = None,
) -> dict:
    """
    Compute confusion matrix, accuracy, and macro/per-class precision, recall, and F1.

    Uses ``zero_division=0`` so missing/imbalanced classes never raise or emit NaNs.
    """
    yt, yp = _validate_labels(y_true, y_pred)
    if class_names is not None:
        labels = list(range(len(class_names)))
        names = [str(n) for n in class_names]
    else:
        labels = sorted(set(yt.tolist()) | set(yp.tolist()))
        names = [str(i) for i in labels]

    cm = confusion_matrix(yt, yp, labels=labels)
    p, r, f1, sup = precision_recall_fscore_support(
        yt, yp, labels=labels, average=None, zero_division=0
    )
    mp, mr, mf1, _ = precision_recall_fscore_support(
        yt, yp, labels=labels, average="macro", zero_division=0
    )

    per_class = {
        names[i]: {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f1[i]),
            "support": int(sup[i]),
        }
        for i in range(len(labels))
    }

    return {
        "num_samples": int(yt.size),
        "accuracy": float(np.mean(yt == yp)),
        "labels": names,
        "confusion_matrix": cm.tolist(),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf1),
        "per_class": per_class,
    }


def compute_ece(
    y_true: Sequence[int],
    probs: np.ndarray,
    num_bins: int = 10,
) -> dict:
    """
    Compute Expected Calibration Error (ECE) using equal-width confidence bins.

    Returns ``ece`` and per-bin diagnostics.
    """
    if num_bins < 1:
        raise ValueError("num_bins must be >= 1.")
    yt = np.asarray(y_true, dtype=np.int64)
    if yt.ndim != 1 or yt.size == 0:
        raise ValueError("y_true must be a non-empty 1D sequence.")
    p = _validate_probs(probs, yt.size)

    confidences = p.max(axis=1)
    predictions = p.argmax(axis=1)
    accuracies = (predictions == yt).astype(np.float64)

    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    bins: list[dict] = []
    n = float(yt.size)

    for b in range(num_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count == 0:
            bins.append({"bin": b, "range": [float(lo), float(hi)], "count": 0, "avg_conf": None, "avg_acc": None})
            continue
        avg_conf = float(np.mean(confidences[mask]))
        avg_acc = float(np.mean(accuracies[mask]))
        ece += (count / n) * abs(avg_acc - avg_conf)
        bins.append({
            "bin": b,
            "range": [float(lo), float(hi)],
            "count": count,
            "avg_conf": avg_conf,
            "avg_acc": avg_acc,
        })

    return {"ece": float(ece), "num_bins": int(num_bins), "num_samples": int(yt.size), "bins": bins}


def compute_brier_score(y_true: Sequence[int], probs: np.ndarray) -> float:
    """
    Compute multi-class Brier score: mean over samples of sum_k (p_k - y_k)^2.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    if yt.ndim != 1 or yt.size == 0:
        raise ValueError("y_true must be a non-empty 1D sequence.")
    p = _validate_probs(probs, yt.size)
    n_classes = p.shape[1]
    if np.any(yt < 0) or np.any(yt >= n_classes):
        raise ValueError(f"y_true labels must be in [0, {n_classes - 1}].")

    one_hot = np.zeros_like(p)
    one_hot[np.arange(yt.size), yt] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def compute_selective_risk_coverage(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    accepted_mask: Sequence[bool],
) -> dict:
    """
    Compute coverage and selective risk with explicit denominators.

    Definitions:
      - coverage = n_accepted / n_total
      - selective_risk = n_errors_in_accepted / n_accepted (None if n_accepted == 0)
      - abstained_rate = n_abstained / n_total
    """
    yt, yp = _validate_labels(y_true, y_pred)
    acc = np.asarray(accepted_mask, dtype=bool)
    if acc.ndim != 1 or acc.shape != yt.shape:
        raise ValueError("accepted_mask must be a 1D boolean array matching y_true shape.")

    n_total = int(yt.size)
    n_accepted = int(np.sum(acc))
    n_abstained = n_total - n_accepted
    coverage = n_accepted / n_total

    if n_accepted == 0:
        n_errors = 0
        selective_risk: Optional[float] = None
        selective_accuracy: Optional[float] = None
    else:
        n_errors = int(np.sum(yt[acc] != yp[acc]))
        selective_risk = float(n_errors / n_accepted)
        selective_accuracy = float(1.0 - selective_risk)

    return {
        "n_total": n_total,
        "n_accepted": n_accepted,
        "n_abstained": n_abstained,
        "n_errors_in_accepted": n_errors,
        "coverage": float(coverage),
        "abstained_rate": float(n_abstained / n_total),
        "selective_risk": selective_risk,
        "selective_accuracy": selective_accuracy,
        "coverage_definition": "n_accepted / n_total",
        "selective_risk_definition": "n_errors_in_accepted / n_accepted (None when n_accepted == 0)",
    }


def compute_risk_coverage_curve(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    confidences: Sequence[float],
    thresholds: Sequence[float] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
) -> list[dict]:
    """Evaluate selective risk and coverage across a list of confidence thresholds."""
    yt, yp = _validate_labels(y_true, y_pred)
    conf = np.asarray(confidences, dtype=np.float64)
    if conf.shape != yt.shape:
        raise ValueError("confidences must match y_true shape.")
    if not np.all(np.isfinite(conf)):
        raise ValueError("confidences contains NaN or infinite values.")

    rows: list[dict] = []
    for t in thresholds:
        tf = float(t)
        if not np.isfinite(tf):
            raise ValueError(f"Threshold must be finite, got {t}")
        res = compute_selective_risk_coverage(yt, yp, conf >= tf)
        res["threshold"] = tf
        rows.append(res)
    return rows


def compute_class_sensitivity_specificity(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Optional[Sequence[str]] = None,
) -> dict:
    """
    Compute per-class one-vs-rest sensitivity (recall) and specificity (TNR)
    from actual ground-truth and predicted labels.
    """
    yt, yp = _validate_labels(y_true, y_pred)
    if class_names is not None:
        labels = list(range(len(class_names)))
        names = [str(n) for n in class_names]
    else:
        labels = sorted(set(yt.tolist()) | set(yp.tolist()))
        names = [str(i) for i in labels]

    cm = confusion_matrix(yt, yp, labels=labels)
    total = int(cm.sum())
    result: dict[str, dict] = {}
    for i, name in enumerate(names):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(total - tp - fn - fp)
        sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        result[name] = {
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "tn": tn,
            "sensitivity": sens,
            "specificity": spec,
        }
    return result
