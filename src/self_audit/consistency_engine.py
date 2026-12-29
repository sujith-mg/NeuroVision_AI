"""
src/self_audit/consistency_engine.py
Heuristic cross-task consistency engine between EfficientNet-B0 classification
and U-Net 2D segmentation outputs.

IMPORTANT SCIENTIFIC & SAFETY NOTES:
  - These checks are EXPLICITLY HEURISTIC (`is_heuristic=True`).
  - The classifier (Brain Tumor MRI Dataset) and U-Net segmenter (BRISC 2025)
    were trained on separate datasets and do NOT have paired ground-truth
    cross-task agreement labels.
  - An empty segmentation mask is NEVER interpreted as proof that a scan is
    a Healthy Brain.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


HEALTHY_LABEL = "Healthy Brain"
TUMOR_LABELS = ("Glioma", "Meningioma", "Pituitary Tumor")


@dataclass(frozen=True)
class ConsistencyThresholds:
    """Configurable heuristic thresholds (documented defaults, not clinical cutoffs)."""

    min_tumor_area_pct: float = 0.25        # Minimum predicted area % to treat mask as non-trivial
    unexpected_mask_area_pct: float = 0.50  # Area % above which Healthy + mask triggers warning
    high_conf_threshold: float = 0.70       # Confidence above which contradiction is flagged strongly
    low_conf_threshold: float = 0.55        # Below this, uncertainty note is added


@dataclass
class ConsistencyReport:
    """Structured heuristic cross-task consistency report."""

    status: str  # "CONSISTENT_HEURISTIC" | "CONSISTENCY_WARNING" | "UNCERTAIN" | "INVALID_INPUT"
    is_heuristic: bool = True
    predicted_class: str = ""
    predicted_confidence: Optional[float] = None
    tumor_probability_sum: Optional[float] = None
    healthy_probability: Optional[float] = None
    mask_area_px: int = 0
    mask_area_pct: float = 0.0
    mask_is_empty: bool = True
    mean_mask_prob_inside: Optional[float] = None
    flags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    disclaimer: str = (
        "Heuristic research check only. EfficientNet-B0 and U-Net were trained on "
        "separate datasets. An empty segmentation mask does NOT prove a brain is healthy."
    )


def _validate_probabilities(clf_result: dict) -> tuple[str, float, float, float]:
    """Extract and validate classification fields safely."""
    if not isinstance(clf_result, dict):
        raise ValueError("classification_result must be a dict.")

    pred_class = clf_result.get("class")
    conf = clf_result.get("confidence")
    probs = clf_result.get("probabilities")

    if not isinstance(pred_class, str) or not pred_class:
        raise ValueError("classification_result['class'] must be a non-empty string.")
    if conf is None or not np.isfinite(float(conf)):
        raise ValueError("classification_result['confidence'] must be a finite float.")
    conf_f = float(conf)
    if not (0.0 <= conf_f <= 1.0):
        raise ValueError(f"classification_result['confidence'] must be in [0, 1], got {conf_f}")

    if isinstance(probs, dict) and probs:
        for k, v in probs.items():
            if not np.isfinite(float(v)):
                raise ValueError(f"Probability for '{k}' is NaN or infinite.")
        tumor_prob = float(sum(float(probs.get(lbl, 0.0)) for lbl in TUMOR_LABELS))
        healthy_prob = float(probs.get(HEALTHY_LABEL, 0.0))
    else:
        healthy_prob = conf_f if pred_class == HEALTHY_LABEL else 0.0
        tumor_prob = conf_f if pred_class in TUMOR_LABELS else 0.0

    return pred_class, conf_f, tumor_prob, healthy_prob


def evaluate_cross_task_consistency(
    classification_result: dict,
    segmentation_mask: np.ndarray,
    prob_map: Optional[np.ndarray] = None,
    thresholds: Optional[ConsistencyThresholds] = None,
) -> ConsistencyReport:
    """
    Evaluate heuristic consistency between classification and segmentation outputs.

    Args:
        classification_result: Output dict from ``BrainTumorClassifier.predict()``.
        segmentation_mask:     2D binary mask (0/255 or bool/0-1).
        prob_map:              Optional 2D float probability map in [0, 1].
        thresholds:            Optional ``ConsistencyThresholds`` override.

    Returns:
        ``ConsistencyReport`` with explicit heuristic metadata and warning flags.
    """
    cfg = thresholds or ConsistencyThresholds()

    # Validate classification result
    try:
        pred_class, conf, tumor_prob, healthy_prob = _validate_probabilities(classification_result)
    except ValueError as exc:
        return ConsistencyReport(
            status="INVALID_INPUT",
            flags=["invalid_classification_input"],
            notes=[str(exc)],
        )

    # Validate segmentation mask
    if not isinstance(segmentation_mask, np.ndarray) or segmentation_mask.ndim != 2 or segmentation_mask.size == 0:
        return ConsistencyReport(
            status="INVALID_INPUT",
            predicted_class=pred_class,
            predicted_confidence=conf,
            tumor_probability_sum=tumor_prob,
            healthy_probability=healthy_prob,
            flags=["invalid_segmentation_mask"],
            notes=["segmentation_mask must be a non-empty 2D numpy array."],
        )

    if np.issubdtype(segmentation_mask.dtype, np.floating) and not np.all(np.isfinite(segmentation_mask)):
        return ConsistencyReport(
            status="INVALID_INPUT",
            predicted_class=pred_class,
            predicted_confidence=conf,
            tumor_probability_sum=tumor_prob,
            healthy_probability=healthy_prob,
            flags=["nan_in_segmentation_mask"],
            notes=["segmentation_mask contains NaN or infinite values."],
        )

    mask_bool = segmentation_mask > 0
    total_px = int(segmentation_mask.size)
    area_px = int(np.sum(mask_bool))
    area_pct = (area_px / total_px) * 100.0
    is_empty = area_px == 0

    mean_prob_inside: Optional[float] = None
    if prob_map is not None:
        if not isinstance(prob_map, np.ndarray) or prob_map.shape != segmentation_mask.shape:
            return ConsistencyReport(
                status="INVALID_INPUT",
                predicted_class=pred_class,
                predicted_confidence=conf,
                tumor_probability_sum=tumor_prob,
                healthy_probability=healthy_prob,
                mask_area_px=area_px,
                mask_area_pct=area_pct,
                mask_is_empty=is_empty,
                flags=["prob_map_shape_mismatch"],
                notes=["prob_map must match segmentation_mask shape."],
            )
        if not np.all(np.isfinite(prob_map)):
            return ConsistencyReport(
                status="INVALID_INPUT",
                predicted_class=pred_class,
                predicted_confidence=conf,
                tumor_probability_sum=tumor_prob,
                healthy_probability=healthy_prob,
                mask_area_px=area_px,
                mask_area_pct=area_pct,
                mask_is_empty=is_empty,
                flags=["nan_in_prob_map"],
                notes=["prob_map contains NaN or infinite values."],
            )
        if not is_empty:
            mean_prob_inside = float(np.mean(prob_map[mask_bool]))

    flags: list[str] = []
    notes: list[str] = []

    if is_empty:
        notes.append(
            "Predicted segmentation mask is empty. An empty mask is NOT proof of a Healthy Brain."
        )

    if conf < cfg.low_conf_threshold:
        flags.append("low_classification_confidence")
        notes.append(
            f"Classification confidence ({conf:.2f}) is below heuristic threshold "
            f"({cfg.low_conf_threshold:.2f})."
        )

    if pred_class in TUMOR_LABELS:
        if is_empty:
            flags.append("tumor_class_with_empty_mask")
            notes.append(
                f"Classifier predicted '{pred_class}' ({conf:.2f}), but U-Net produced an empty mask. "
                "Possible missed segmentation, subtle lesion, or cross-dataset domain shift."
            )
        elif area_pct < cfg.min_tumor_area_pct:
            flags.append("tumor_class_with_tiny_mask")
            notes.append(
                f"Classifier predicted '{pred_class}', while U-Net mask covers only {area_pct:.2f}% "
                f"(< {cfg.min_tumor_area_pct:.2f}% threshold)."
            )
    elif pred_class == HEALTHY_LABEL:
        if area_pct >= cfg.unexpected_mask_area_pct:
            flags.append("healthy_class_with_unexpected_mask")
            notes.append(
                f"Classifier predicted '{HEALTHY_LABEL}' ({conf:.2f}), but U-Net segmented "
                f"{area_pct:.2f}% of the slice (>= {cfg.unexpected_mask_area_pct:.2f}% threshold). "
                "Flagged for expert review."
            )
        elif not is_empty:
            flags.append("healthy_class_with_small_mask")
            notes.append(
                f"Classifier predicted '{HEALTHY_LABEL}', with a small U-Net mask ({area_pct:.2f}%). "
                "Verify for false-positive boundary noise."
            )

    # Determine overall heuristic status
    warning_flags = {
        "tumor_class_with_empty_mask",
        "healthy_class_with_unexpected_mask",
        "tumor_class_with_tiny_mask",
    }
    if any(f in warning_flags for f in flags):
        status = "CONSISTENCY_WARNING"
    elif "low_classification_confidence" in flags or "healthy_class_with_small_mask" in flags:
        status = "UNCERTAIN"
    else:
        status = "CONSISTENT_HEURISTIC"

    return ConsistencyReport(
        status=status,
        is_heuristic=True,
        predicted_class=pred_class,
        predicted_confidence=conf,
        tumor_probability_sum=tumor_prob,
        healthy_probability=healthy_prob,
        mask_area_px=area_px,
        mask_area_pct=float(area_pct),
        mask_is_empty=is_empty,
        mean_mask_prob_inside=mean_prob_inside,
        flags=flags,
        notes=notes,
    )
