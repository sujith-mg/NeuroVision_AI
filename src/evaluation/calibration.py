"""
src/evaluation/calibration.py
Post-hoc Temperature Scaling, NLL, and Reliability Diagram helpers (NeuroVision AI 2.1).

SAFETY GUARD:
  - ``fit_temperature_scaling()`` explicitly requires ``split_name`` and REFUSES
    to fit on any split named "test" / "testing" / "held_out_test" to prevent leakage.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.optimize import minimize_scalar

from src.evaluation.classification_metrics import compute_brier_score, compute_ece


_FORBIDDEN_FIT_SPLITS = {"test", "testing", "held_out", "held_out_test", "holdout"}


def softmax_with_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply numerically stable softmax to 2D logits scaled by T > 0."""
    t = float(temperature)
    if not np.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
        raise ValueError(f"logits must have shape (N>=1, C>=2), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits contains NaN or infinite values.")

    scaled = arr / t
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_v = np.exp(scaled)
    return exp_v / np.sum(exp_v, axis=1, keepdims=True)


def compute_nll(y_true: Sequence[int], probs: np.ndarray) -> float:
    """Compute mean Negative Log-Likelihood (cross-entropy) from probabilities."""
    yt = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    if yt.ndim != 1 or yt.size == 0 or p.shape[0] != yt.size:
        raise ValueError("y_true and probs shapes are incompatible.")
    if not np.all(np.isfinite(p)):
        raise ValueError("probs contains NaN or infinite values.")
    clipped = np.clip(p[np.arange(yt.size), yt], 1e-12, 1.0)
    return float(-np.mean(np.log(clipped)))


def fit_temperature_scaling(
    val_logits: np.ndarray,
    val_labels: Sequence[int],
    split_name: str = "validation",
    num_bins: int = 10,
) -> dict:
    """
    Fit scalar temperature T > 0 by minimizing NLL on a *validation* split only.

    Raises:
        ValueError: if ``split_name`` indicates a test split or inputs are invalid.
    """
    norm_split = str(split_name).strip().lower()
    if norm_split in _FORBIDDEN_FIT_SPLITS or "test" in norm_split:
        raise ValueError(
            f"Refusing to fit temperature scaling on split='{split_name}'. "
            "Use a dedicated validation split only."
        )

    yt = np.asarray(val_labels, dtype=np.int64)
    logits = np.asarray(val_logits, dtype=np.float64)
    if yt.ndim != 1 or yt.size == 0 or logits.ndim != 2 or logits.shape[0] != yt.size:
        raise ValueError("val_logits and val_labels must be non-empty with matching sample counts.")
    if not np.all(np.isfinite(logits)):
        raise ValueError("val_logits contains NaN or infinite values.")

    raw_probs = softmax_with_temperature(logits, 1.0)
    raw_nll = compute_nll(yt, raw_probs)
    raw_ece = compute_ece(yt, raw_probs, num_bins=num_bins)["ece"]
    raw_brier = compute_brier_score(yt, raw_probs)

    def _objective(t: float) -> float:
        return compute_nll(yt, softmax_with_temperature(logits, t))

    res = minimize_scalar(_objective, bounds=(0.1, 10.0), method="bounded")
    best_t = float(res.x)
    cal_probs = softmax_with_temperature(logits, best_t)

    return {
        "temperature": best_t,
        "split_name": str(split_name),
        "num_samples": int(yt.size),
        "is_calibrated": True,
        "raw": {"nll": raw_nll, "ece": raw_ece, "brier": raw_brier},
        "calibrated": {
            "nll": compute_nll(yt, cal_probs),
            "ece": compute_ece(yt, cal_probs, num_bins=num_bins)["ece"],
            "brier": compute_brier_score(yt, cal_probs),
        },
        "note": "Fitted on validation split only. Re-verify on an untouched test split.",
    }


def build_reliability_diagram_data(
    y_true: Sequence[int],
    probs: np.ndarray,
    num_bins: int = 10,
) -> list[dict]:
    """Return non-empty bin diagnostics for plotting a reliability diagram."""
    ece_rep = compute_ece(y_true, probs, num_bins=num_bins)
    return [b for b in ece_rep["bins"] if b["count"] > 0]
