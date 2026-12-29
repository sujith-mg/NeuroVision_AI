"""
src/self_audit/stress_simulator.py
Deterministic, non-destructive MRI stress testing simulator for NeuroVision AI 2.0.

Supported controlled transformations:
  - gaussian_noise
  - gaussian_blur
  - brightness
  - contrast
  - rotation
  - jpeg_degradation

Design guarantees:
  - Original input image arrays / PIL Images are never mutated.
  - Random perturbations (Gaussian noise) use an explicit numpy Generator seed
    for full reproducibility.
  - Outputs are always valid uint8 arrays clipped to [0, 255] with the same
    spatial shape and channel count as the normalized input copy.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Iterable, Optional, Sequence, Union

import cv2
import numpy as np
from PIL import Image


SUPPORTED_TRANSFORMATIONS: tuple[str, ...] = (
    "gaussian_noise",
    "gaussian_blur",
    "motion_blur",
    "brightness",
    "contrast",
    "rotation",
    "jpeg_degradation",
    "resolution_degradation",
)

# Default intensity presets (research defaults — not clinical standards)
STRESS_PRESETS: dict[str, dict[str, list[float]]] = {
    "mild": {
        "gaussian_noise": [5.0, 10.0],
        "gaussian_blur": [3.0],
        "motion_blur": [3.0],
        "brightness": [-15.0, 15.0],
        "contrast": [0.9, 1.1],
        "rotation": [-5.0, 5.0],
        "jpeg_degradation": [75.0],
        "resolution_degradation": [0.75],
    },
    "moderate": {
        "gaussian_noise": [10.0, 20.0],
        "gaussian_blur": [3.0, 5.0],
        "motion_blur": [5.0, 7.0],
        "brightness": [-30.0, 30.0],
        "contrast": [0.75, 1.25],
        "rotation": [-10.0, 10.0],
        "jpeg_degradation": [50.0, 30.0],
        "resolution_degradation": [0.5],
    },
    "severe": {
        "gaussian_noise": [20.0, 35.0],
        "gaussian_blur": [5.0, 7.0],
        "motion_blur": [9.0, 13.0],
        "brightness": [-50.0, 50.0],
        "contrast": [0.6, 1.4],
        "rotation": [-15.0, 15.0],
        "jpeg_degradation": [25.0, 15.0],
        "resolution_degradation": [0.3],
    },
}


@dataclass(frozen=True)
class PerturbationResult:
    """Container for one deterministic perturbed copy of an MRI image."""

    transformation: str
    intensity: float
    seed: int
    image: np.ndarray  # H×W×3 or H×W uint8 copy


def _to_uint8_copy(image: Union[np.ndarray, Image.Image]) -> np.ndarray:
    """Validate input image and return a fresh writable uint8 copy."""
    if isinstance(image, Image.Image):
        arr = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
        return arr

    if not isinstance(image, np.ndarray):
        raise TypeError(f"Unsupported image type: {type(image).__name__}")

    if image.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {image.shape}")

    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        raise ValueError(f"Expected 1, 3, or 4 channels, got shape {image.shape}")

    if image.size == 0:
        raise ValueError("Image array is empty.")

    arr = image.copy()
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError("Image array contains NaN or infinite values.")
        max_val = float(arr.max())
        if max_val <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    else:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]

    return arr


def _validate_intensity(transformation: str, intensity: float) -> float:
    """Validate finite numeric intensity parameter for a transformation."""
    try:
        val = float(intensity)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Intensity must be numeric, got {intensity!r}") from exc

    if not np.isfinite(val):
        raise ValueError(f"Intensity must be finite, got {val}")

    if transformation == "gaussian_noise" and val < 0:
        raise ValueError("gaussian_noise intensity (sigma) must be >= 0.")
    if transformation in ("gaussian_blur", "motion_blur") and val < 1:
        raise ValueError(f"{transformation} intensity (kernel size) must be >= 1.")
    if transformation == "contrast" and val <= 0:
        raise ValueError("contrast factor must be > 0.")
    if transformation == "jpeg_degradation" and not (1 <= val <= 100):
        raise ValueError("jpeg_degradation quality must be in [1, 100].")
    if transformation == "resolution_degradation" and not (0.1 <= val <= 1.0):
        raise ValueError("resolution_degradation scale must be in [0.1, 1.0].")

    return val


def apply_perturbation(
    image: Union[np.ndarray, Image.Image],
    transformation: str,
    intensity: float,
    seed: int = 42,
) -> PerturbationResult:
    """
    Apply a single controlled transformation to a copy of ``image``.

    Args:
        image:          Input PIL Image or numpy array (never modified).
        transformation: One of ``SUPPORTED_TRANSFORMATIONS``.
        intensity:      Transformation parameter:
                          - gaussian_noise:   noise std dev in [0..255] scale
                          - gaussian_blur:    kernel size (rounded up to odd int >= 1)
                          - brightness:       additive offset in [-255, 255]
                          - contrast:         multiplicative factor around mean (> 0)
                          - rotation:         angle in degrees
                          - jpeg_degradation: JPEG quality in [1, 100]
        seed:           Random seed for deterministic reproducibility.

    Returns:
        PerturbationResult containing the transformed uint8 copy.
    """
    if transformation not in SUPPORTED_TRANSFORMATIONS:
        raise ValueError(
            f"Unsupported transformation '{transformation}'. "
            f"Expected one of {SUPPORTED_TRANSFORMATIONS}."
        )

    val = _validate_intensity(transformation, intensity)
    src = _to_uint8_copy(image)

    if transformation == "gaussian_noise":
        if val == 0.0:
            out = src.copy()
        else:
            rng = np.random.default_rng(int(seed))
            noise = rng.normal(loc=0.0, scale=val, size=src.shape)
            out = np.clip(src.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    elif transformation == "gaussian_blur":
        k = int(round(val))
        if k < 1:
            k = 1
        if k % 2 == 0:
            k += 1
        out = src.copy() if k == 1 else cv2.GaussianBlur(src, (k, k), 0)

    elif transformation == "motion_blur":
        k = int(round(val))
        if k < 1:
            k = 1
        if k % 2 == 0:
            k += 1
        if k == 1:
            out = src.copy()
        else:
            kernel = np.zeros((k, k), dtype=np.float32)
            kernel[k // 2, :] = 1.0 / float(k)
            out = cv2.filter2D(src, -1, kernel)

    elif transformation == "resolution_degradation":
        h, w = src.shape[:2]
        small_w = max(8, int(round(w * val)))
        small_h = max(8, int(round(h * val)))
        down = cv2.resize(src, (small_w, small_h), interpolation=cv2.INTER_AREA)
        out = cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)

    elif transformation == "brightness":
        out = np.clip(src.astype(np.float32) + val, 0.0, 255.0).astype(np.uint8)

    elif transformation == "contrast":
        mean_val = float(src.mean())
        out = np.clip((src.astype(np.float32) - mean_val) * val + mean_val, 0.0, 255.0).astype(np.uint8)

    elif transformation == "rotation":
        h, w = src.shape[:2]
        center = (w / 2.0, h / 2.0)
        mat = cv2.getRotationMatrix2D(center, val, 1.0)
        out = cv2.warpAffine(
            src,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    else:  # jpeg_degradation
        quality = int(round(val))
        buf = BytesIO()
        pil_src = Image.fromarray(src)
        pil_src.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as decoded:
            out = np.array(decoded, dtype=np.uint8, copy=True)

    return PerturbationResult(
        transformation=transformation,
        intensity=val,
        seed=int(seed),
        image=out,
    )


def generate_stress_suite(
    image: Union[np.ndarray, Image.Image],
    preset: str = "moderate",
    seed: int = 42,
    transformations: Optional[Iterable[str]] = None,
) -> list[PerturbationResult]:
    """
    Generate a deterministic list of perturbed MRI copies for a named preset.

    Each perturbation receives a derived deterministic seed (`seed + index`).
    """
    if preset not in STRESS_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Expected one of {tuple(STRESS_PRESETS)}.")

    spec = STRESS_PRESETS[preset]
    selected = tuple(transformations) if transformations is not None else tuple(spec.keys())
    results: list[PerturbationResult] = []
    idx = 0

    for name in selected:
        if name not in SUPPORTED_TRANSFORMATIONS:
            raise ValueError(f"Unsupported transformation '{name}'.")
        for level in spec.get(name, []):
            results.append(apply_perturbation(image, name, level, seed=int(seed) + idx))
            idx += 1

    return results


def summarize_classification_stability(
    baseline_result: dict,
    perturbed_results: Sequence[dict],
) -> dict:
    """
    Compare baseline classification output against perturbed outputs.

    Returns flip rate, agreement rate, mean/max confidence drop, and per-run flags.
    """
    if "class" not in baseline_result or "confidence" not in baseline_result:
        raise ValueError("baseline_result must contain 'class' and 'confidence' keys.")

    base_class = str(baseline_result["class"])
    base_conf = float(baseline_result["confidence"])
    if not np.isfinite(base_conf):
        raise ValueError("baseline_result['confidence'] must be finite.")

    total = len(perturbed_results)
    if total == 0:
        return {
            "num_tests": 0,
            "baseline_class": base_class,
            "baseline_confidence": base_conf,
            "flips": 0,
            "flip_rate": 0.0,
            "agreement_rate": 1.0,
            "mean_confidence_drop": 0.0,
            "max_confidence_drop": 0.0,
            "per_test_changed": [],
        }

    flips = 0
    drops: list[float] = []
    changed_flags: list[bool] = []

    for res in perturbed_results:
        if "class" not in res or "confidence" not in res:
            raise ValueError("Each perturbed result must contain 'class' and 'confidence' keys.")
        p_conf = float(res["confidence"])
        if not np.isfinite(p_conf):
            raise ValueError("Perturbed confidence must be finite.")
        changed = str(res["class"]) != base_class
        if changed:
            flips += 1
        changed_flags.append(changed)
        drops.append(base_conf - p_conf)

    flip_rate = flips / total
    return {
        "num_tests": total,
        "baseline_class": base_class,
        "baseline_confidence": base_conf,
        "flips": flips,
        "flip_rate": float(flip_rate),
        "agreement_rate": float(1.0 - flip_rate),
        "mean_confidence_drop": float(np.mean(drops)),
        "max_confidence_drop": float(np.max(drops)),
        "per_test_changed": changed_flags,
    }


def _binary_dice_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> tuple[Optional[float], Optional[float]]:
    """
    Compute Dice and IoU between two binary masks.

    Returns (None, None) when both masks are empty (avoids misleading 0.0 or 1.0).
    """
    if mask_a.shape != mask_b.shape:
        raise ValueError(f"Mask shapes must match, got {mask_a.shape} vs {mask_b.shape}")

    a = mask_a > 0
    b = mask_b > 0
    sum_a = int(np.sum(a))
    sum_b = int(np.sum(b))

    if sum_a == 0 and sum_b == 0:
        return None, None

    inter = int(np.sum(a & b))
    union = int(np.sum(a | b))
    dice = (2.0 * inter) / (sum_a + sum_b)
    iou = inter / union if union > 0 else 0.0
    return float(dice), float(iou)


def summarize_segmentation_stability(
    baseline_mask: np.ndarray,
    perturbed_masks: Sequence[np.ndarray],
    ground_truth_mask: Optional[np.ndarray] = None,
) -> dict:
    """
    Quantify segmentation stability across perturbed masks.

    Computes mask-to-baseline Dice/IoU (stability) and, only when a valid
    ``ground_truth_mask`` is supplied, Dice/IoU vs. ground truth (accuracy).
    Handles empty masks safely by returning ``None`` when both masks are empty.
    """
    if baseline_mask.ndim != 2 or baseline_mask.size == 0:
        raise ValueError(f"baseline_mask must be a non-empty 2D array, got shape {baseline_mask.shape}")

    base_area = int(np.sum(baseline_mask > 0))
    stability_dices: list[Optional[float]] = []
    stability_ious: list[Optional[float]] = []
    area_deltas: list[int] = []
    gt_dices: list[Optional[float]] = []
    gt_ious: list[Optional[float]] = []

    if ground_truth_mask is not None and ground_truth_mask.shape != baseline_mask.shape:
        raise ValueError(
            f"ground_truth_mask shape {ground_truth_mask.shape} must match "
            f"baseline_mask shape {baseline_mask.shape}"
        )

    for p_mask in perturbed_masks:
        if p_mask.ndim != 2 or p_mask.shape != baseline_mask.shape:
            raise ValueError(
                f"Perturbed mask shape {p_mask.shape} must match baseline {baseline_mask.shape}"
            )
        d_val, i_val = _binary_dice_iou(baseline_mask, p_mask)
        stability_dices.append(d_val)
        stability_ious.append(i_val)
        area_deltas.append(int(np.sum(p_mask > 0)) - base_area)

        if ground_truth_mask is not None:
            gd, gi = _binary_dice_iou(ground_truth_mask, p_mask)
            gt_dices.append(gd)
            gt_ious.append(gi)

    valid_d = [v for v in stability_dices if v is not None]
    valid_i = [v for v in stability_ious if v is not None]
    valid_gd = [v for v in gt_dices if v is not None]
    valid_gi = [v for v in gt_ious if v is not None]

    baseline_gt_dice, baseline_gt_iou = (
        _binary_dice_iou(ground_truth_mask, baseline_mask)
        if ground_truth_mask is not None
        else (None, None)
    )

    return {
        "num_tests": len(perturbed_masks),
        "baseline_area_px": base_area,
        "stability_dice_per_test": stability_dices,
        "stability_iou_per_test": stability_ious,
        "mean_stability_dice": float(np.mean(valid_d)) if valid_d else None,
        "mean_stability_iou": float(np.mean(valid_i)) if valid_i else None,
        "area_delta_px_per_test": area_deltas,
        "baseline_gt_dice": baseline_gt_dice,
        "baseline_gt_iou": baseline_gt_iou,
        "mean_gt_dice": float(np.mean(valid_gd)) if valid_gd else None,
        "mean_gt_iou": float(np.mean(valid_gi)) if valid_gi else None,
    }
