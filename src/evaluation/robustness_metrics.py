"""
src/evaluation/robustness_metrics.py
Aggregated robustness summary helpers combining Phase 3 perturbation outputs.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def compute_robustness_summary(
    classification_stability: dict,
    segmentation_stability: Optional[dict] = None,
    cam_correlations: Optional[Sequence[Optional[float]]] = None,
) -> dict:
    """
    Combine classification, segmentation, and explanation stability summaries
    into one structured dictionary without fabricating missing entries.
    """
    if "flip_rate" not in classification_stability:
        raise ValueError("classification_stability must include 'flip_rate'.")

    flip_rate = float(classification_stability["flip_rate"])
    if not np.isfinite(flip_rate) or not (0.0 <= flip_rate <= 1.0):
        raise ValueError(f"Invalid flip_rate: {flip_rate}")

    mean_conf_drop = float(classification_stability.get("mean_confidence_drop", 0.0))
    if not np.isfinite(mean_conf_drop):
        raise ValueError("mean_confidence_drop must be finite.")

    mean_seg_dice: Optional[float] = None
    mean_seg_iou: Optional[float] = None
    if segmentation_stability is not None:
        raw_d = segmentation_stability.get("mean_stability_dice")
        raw_i = segmentation_stability.get("mean_stability_iou")
        mean_seg_dice = float(raw_d) if raw_d is not None and np.isfinite(float(raw_d)) else None
        mean_seg_iou = float(raw_i) if raw_i is not None and np.isfinite(float(raw_i)) else None

    mean_cam_corr: Optional[float] = None
    if cam_correlations is not None:
        valid = [float(v) for v in cam_correlations if v is not None and np.isfinite(float(v))]
        if valid:
            mean_cam_corr = float(np.mean(valid))

    return {
        "classification_flip_rate": flip_rate,
        "classification_agreement_rate": float(1.0 - flip_rate),
        "mean_confidence_drop": mean_conf_drop,
        "mean_segmentation_stability_dice": mean_seg_dice,
        "mean_segmentation_stability_iou": mean_seg_iou,
        "mean_cam_correlation": mean_cam_corr,
    }
