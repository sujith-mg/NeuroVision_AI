"""
src/self_audit/explanation_tester.py
Quantitative Grad-CAM stability & optional occlusion sensitivity utilities.

IMPORTANT SCIENTIFIC NOTES:
  - Grad-CAM highlights gradient-based classification feature sensitivity only.
  - High Grad-CAM overlap with a tumor mask does NOT prove clinical correctness.
  - Explanation reliability metrics are kept strictly separate from U-Net
    segmentation accuracy metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np
from scipy.stats import spearmanr


@dataclass
class ExplanationAudit:
    """Quantitative comparison between a baseline CAM and a perturbed/alternative map."""

    cosine_similarity: Optional[float]
    pearson_correlation: Optional[float]
    spearman_correlation: Optional[float]
    mean_abs_diff: Optional[float]
    cam_is_constant: bool
    gt_overlap_iou: Optional[float] = None
    gt_energy_inside_mask: Optional[float] = None
    is_explanation_metric: bool = True
    notes: list[str] = field(default_factory=list)
    disclaimer: str = (
        "Explanation stability reflects sensitivity of classification gradients only. "
        "It does NOT prove medical correctness and is separate from segmentation accuracy."
    )


def _validate_cam(cam: np.ndarray, name: str) -> np.ndarray:
    """Validate and sanitize a 2D continuous CAM array to finite float32."""
    if not isinstance(cam, np.ndarray) or cam.ndim != 2 or cam.size == 0:
        raise ValueError(f"{name} must be a non-empty 2D numpy array.")
    out = cam.astype(np.float32, copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    return out


def _is_constant(arr: np.ndarray, eps: float = 1e-8) -> bool:
    return float(np.std(arr)) < eps


def compare_cam_maps(
    baseline_cam: np.ndarray,
    comparison_cam: np.ndarray,
    ground_truth_mask: Optional[np.ndarray] = None,
    cam_threshold: float = 0.5,
) -> ExplanationAudit:
    """
    Compare two 2D continuous CAM activation maps quantitatively.

    Safely handles constant maps, NaN rejection, shape resizing, and empty masks.
    """
    notes: list[str] = []
    base = _validate_cam(baseline_cam, "baseline_cam")
    comp = _validate_cam(comparison_cam, "comparison_cam")

    if comp.shape != base.shape:
        comp = cv2.resize(comp, (base.shape[1], base.shape[0])).astype(np.float32)
        notes.append("comparison_cam resized to match baseline_cam shape.")

    mae = float(np.mean(np.abs(base - comp)))
    base_const = _is_constant(base)
    comp_const = _is_constant(comp)

    flat_a = base.ravel()
    flat_b = comp.ravel()

    # Cosine similarity
    norm_a = float(np.linalg.norm(flat_a))
    norm_b = float(np.linalg.norm(flat_b))
    if norm_a < 1e-8 or norm_b < 1e-8:
        cosine: Optional[float] = None
        notes.append("Cosine similarity undefined because at least one CAM map is all-zero.")
    else:
        cosine = float(np.dot(flat_a, flat_b) / (norm_a * norm_b))

    # Pearson & Spearman correlations (undefined for constant maps)
    if base_const or comp_const:
        pearson: Optional[float] = None
        spearman: Optional[float] = None
        notes.append("Pearson/Spearman correlation undefined because at least one CAM map is constant.")
    else:
        p_val = float(np.corrcoef(flat_a, flat_b)[0, 1])
        pearson = p_val if np.isfinite(p_val) else None
        s_res = spearmanr(flat_a, flat_b)
        s_val = float(s_res.statistic)
        spearman = s_val if np.isfinite(s_val) else None

    gt_iou: Optional[float] = None
    gt_energy: Optional[float] = None
    if ground_truth_mask is not None:
        overlap = compute_mask_overlap(base, ground_truth_mask, threshold=cam_threshold)
        gt_iou = overlap["cam_mask_iou"]
        gt_energy = overlap["energy_inside_mask"]
        notes.extend(overlap["notes"])

    return ExplanationAudit(
        cosine_similarity=cosine,
        pearson_correlation=pearson,
        spearman_correlation=spearman,
        mean_abs_diff=mae,
        cam_is_constant=(base_const or comp_const),
        gt_overlap_iou=gt_iou,
        gt_energy_inside_mask=gt_energy,
        notes=notes,
    )


def compute_mask_overlap(
    cam_map: np.ndarray,
    tumor_mask: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """
    Measure spatial overlap between a thresholded classification CAM map and
    an optional ground-truth tumor mask.

    Explicitly NOT a segmentation accuracy metric. Handles empty masks safely.
    """
    cam = _validate_cam(cam_map, "cam_map")
    if not isinstance(tumor_mask, np.ndarray) or tumor_mask.ndim != 2 or tumor_mask.size == 0:
        raise ValueError("tumor_mask must be a non-empty 2D numpy array.")

    if not (0.0 <= float(threshold) <= 1.0):
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")

    notes: list[str] = []
    mask = tumor_mask.copy()
    if mask.shape != cam.shape:
        mask = cv2.resize(mask.astype(np.uint8), (cam.shape[1], cam.shape[0]), interpolation=cv2.INTER_NEAREST)
        notes.append("tumor_mask resized to match cam_map shape.")

    mask_bool = mask > 0
    cam_bool = cam >= float(threshold)

    if int(np.sum(mask_bool)) == 0:
        notes.append("tumor_mask is empty; CAM-to-mask overlap is undefined.")
        return {
            "cam_mask_iou": None,
            "energy_inside_mask": None,
            "notes": notes,
        }

    inter = int(np.sum(cam_bool & mask_bool))
    union = int(np.sum(cam_bool | mask_bool))
    iou = float(inter / union) if union > 0 else None

    total_energy = float(np.sum(np.maximum(cam, 0.0)))
    if total_energy < 1e-8:
        energy_ratio = None
        notes.append("cam_map has zero positive activation energy.")
    else:
        energy_ratio = float(np.sum(np.maximum(cam[mask_bool], 0.0)) / total_energy)

    return {
        "cam_mask_iou": iou,
        "energy_inside_mask": energy_ratio,
        "notes": notes,
    }


def compute_occlusion_sensitivity(
    image: np.ndarray,
    predict_proba_fn: Callable[[np.ndarray], float],
    patch_size: int = 32,
    stride: int = 16,
    fill_value: float = 0.0,
) -> np.ndarray:
    """
    Model-agnostic occlusion sensitivity map for comparison against Grad-CAM.

    Slides a square occlusion patch over a *copy* of ``image`` and records the
    drop in target-class probability returned by ``predict_proba_fn``.
    Never mutates the original ``image``.

    Returns:
        H×W float32 sensitivity map normalized to [0, 1] (all-zero if constant).
    """
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("image must be a non-empty 2D or 3D numpy array.")
    if patch_size < 1 or stride < 1:
        raise ValueError("patch_size and stride must be >= 1.")

    h, w = image.shape[:2]
    base_score = float(predict_proba_fn(image.copy()))
    if not np.isfinite(base_score):
        raise ValueError("Baseline probability returned by predict_proba_fn must be finite.")

    heatmap = np.zeros((h, w), dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.float32)

    for y in range(0, h, stride):
        y2 = min(y + patch_size, h)
        for x in range(0, w, stride):
            x2 = min(x + patch_size, w)
            occluded = image.copy()
            occluded[y:y2, x:x2] = fill_value
            score = float(predict_proba_fn(occluded))
            drop = max(0.0, base_score - score) if np.isfinite(score) else 0.0
            heatmap[y:y2, x:x2] += drop
            counts[y:y2, x:x2] += 1.0

    counts = np.maximum(counts, 1.0)
    heatmap /= counts

    max_val = float(heatmap.max())
    if max_val > 1e-8:
        heatmap /= max_val
    else:
        heatmap.fill(0.0)

    return heatmap.astype(np.float32)
