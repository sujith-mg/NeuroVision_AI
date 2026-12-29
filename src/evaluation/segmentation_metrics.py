"""
src/evaluation/segmentation_metrics.py
Segmentation accuracy and tumor area measurement utilities for NeuroVision AI 2.0.

Handles empty masks safely and NEVER claims physical area/volume (mm^2 / cm^3)
unless explicit pixel spacing metadata is supplied by the caller.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def _validate_2d_mask(mask: np.ndarray, name: str) -> np.ndarray:
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.size == 0:
        raise ValueError(f"{name} must be a non-empty 2D numpy array.")
    if np.issubdtype(mask.dtype, np.floating) and not np.all(np.isfinite(mask)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    return mask > 0


def compute_dice_iou(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> dict:
    """
    Compute Dice and IoU between two binary 2D masks.

    Returns ``None`` for Dice/IoU when both masks are empty (avoids misleading scores).
    """
    p = _validate_2d_mask(pred_mask, "pred_mask")
    g = _validate_2d_mask(gt_mask, "gt_mask")
    if p.shape != g.shape:
        raise ValueError(f"Mask shape mismatch: {p.shape} vs {g.shape}")

    sum_p = int(np.sum(p))
    sum_g = int(np.sum(g))
    inter = int(np.sum(p & g))
    union = int(np.sum(p | g))

    if sum_p == 0 and sum_g == 0:
        return {
            "dice": None,
            "iou": None,
            "both_empty": True,
            "intersection_px": 0,
            "union_px": 0,
            "pred_area_px": 0,
            "gt_area_px": 0,
        }

    dice = float((2.0 * inter) / (sum_p + sum_g))
    iou = float(inter / union) if union > 0 else 0.0
    return {
        "dice": dice,
        "iou": iou,
        "both_empty": False,
        "intersection_px": inter,
        "union_px": union,
        "pred_area_px": sum_p,
        "gt_area_px": sum_g,
    }


def compute_segmentation_measurements(
    pred_mask: np.ndarray,
    pixel_spacing_mm: Optional[tuple[float, float]] = None,
) -> dict:
    """
    Compute 2D pixel-area and region measurements from a binary segmentation mask.

    Physical area (``area_mm2``) is returned ONLY when valid positive
    ``pixel_spacing_mm = (row_mm, col_mm)`` metadata is explicitly provided.
    """
    p = _validate_2d_mask(pred_mask, "pred_mask")
    total_px = int(p.size)
    area_px = int(np.sum(p))
    coverage_pct = float((area_px / total_px) * 100.0)

    mask_u8 = (p.astype(np.uint8)) * 255
    num_labels, _ = cv2.connectedComponents(mask_u8)
    num_components = max(0, int(num_labels - 1))
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter_px = float(sum(cv2.arcLength(c, closed=True) for c in contours))

    area_mm2: Optional[float] = None
    physical_note = "No valid pixel spacing metadata supplied; reporting pixel units only."
    if pixel_spacing_mm is not None:
        if len(pixel_spacing_mm) != 2:
            raise ValueError("pixel_spacing_mm must be a (row_mm, col_mm) tuple.")
        ry, cx = float(pixel_spacing_mm[0]), float(pixel_spacing_mm[1])
        if not (np.isfinite(ry) and np.isfinite(cx) and ry > 0 and cx > 0):
            raise ValueError("pixel_spacing_mm values must be finite and > 0.")
        area_mm2 = float(area_px * ry * cx)
        physical_note = f"Physical area estimated from supplied spacing ({ry}, {cx}) mm/px."

    return {
        "area_px": area_px,
        "total_px": total_px,
        "coverage_pct": coverage_pct,
        "is_empty": area_px == 0,
        "num_components": num_components,
        "num_contours": len(contours),
        "perimeter_px": perimeter_px,
        "area_mm2": area_mm2,
        "physical_spacing_available": area_mm2 is not None,
        "note": physical_note,
    }
