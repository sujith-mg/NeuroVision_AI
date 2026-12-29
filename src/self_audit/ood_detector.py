"""
src/self_audit/ood_detector.py
Experimental out-of-distribution (OOD) / input-anomaly detector for NeuroVision AI 2.0.

IMPORTANT:
  - Explicitly marked EXPERIMENTAL (`is_experimental=True`).
  - Uses lightweight image statistics (intensity, std dev, aspect ratio, clipped
    pixel fraction) and optional penultimate feature-space L2 distance when a
    fitted validation reference centroid is provided.
  - Do NOT claim validated OOD detection accuracy without evaluating on a
    separate benchmark OOD dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image


_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent / "configs" / "self_audit_defaults.json"


@dataclass(frozen=True)
class OODThresholds:
    """Configurable heuristic thresholds for experimental input-anomaly flagging."""

    min_image_std: float = 8.0
    max_image_std: float = 115.0
    min_mean_intensity: float = 5.0
    max_mean_intensity: float = 235.0
    max_aspect_ratio: float = 2.5
    max_clipped_pixel_pct: float = 85.0
    max_feature_distance: Optional[float] = None


def load_ood_thresholds(config_path: Optional[Path] = None) -> OODThresholds:
    """Load OOD thresholds from JSON configuration."""
    path = Path(config_path) if config_path else _DEFAULT_CONFIG_PATH
    if not path.exists():
        return OODThresholds()
    data = json.loads(path.read_text(encoding="utf-8"))
    section = data.get("ood_experimental", {})
    return OODThresholds(
        min_image_std=float(section.get("min_image_std", 8.0)),
        max_image_std=float(section.get("max_image_std", 115.0)),
        min_mean_intensity=float(section.get("min_mean_intensity", 5.0)),
        max_mean_intensity=float(section.get("max_mean_intensity", 235.0)),
        max_aspect_ratio=float(section.get("max_aspect_ratio", 2.5)),
        max_clipped_pixel_pct=float(section.get("max_clipped_pixel_pct", 85.0)),
        max_feature_distance=(
            float(section["max_feature_distance"])
            if section.get("max_feature_distance") is not None
            else None
        ),
    )


@dataclass
class OODReport:
    """Structured output of the experimental OOD/anomaly check."""

    is_ood_flagged: bool
    is_experimental: bool = True
    flags: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    disclaimer: str = (
        "Experimental heuristic check only. OOD detection performance has NOT been "
        "validated on an independent out-of-distribution benchmark dataset."
    )


def _to_float_image(image: Union[np.ndarray, Image.Image]) -> np.ndarray:
    if isinstance(image, Image.Image):
        arr = np.array(image.convert("RGB"), dtype=np.float32, copy=True)
        return arr
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("image must be a non-empty 2D or 3D numpy array or PIL Image.")
    arr = image.astype(np.float32, copy=True)
    if not np.all(np.isfinite(arr)):
        raise ValueError("image contains NaN or infinite values.")
    if arr.max() <= 1.0:
        arr = arr * 255.0
    return arr


def detect_ood_input(
    image: Union[np.ndarray, Image.Image],
    feature_vector: Optional[np.ndarray] = None,
    reference_centroid: Optional[np.ndarray] = None,
    thresholds: Optional[OODThresholds] = None,
) -> OODReport:
    """
    Flag unusual / potentially unsupported MRI inputs using basic image stats
    and optional feature-space L2 distance to a validation centroid.
    """
    cfg = thresholds or load_ood_thresholds()
    try:
        arr = _to_float_image(image)
    except ValueError as exc:
        return OODReport(
            is_ood_flagged=True,
            flags=["invalid_image_input"],
            reasons=[str(exc)],
        )

    h, w = arr.shape[:2]
    aspect = float(max(h, w) / max(1, min(h, w)))
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr))
    clipped_pct = float(np.mean((arr <= 1.0) | (arr >= 254.0)) * 100.0)

    flags: list[str] = []
    reasons: list[str] = []
    metrics: dict = {
        "height": h,
        "width": w,
        "aspect_ratio": aspect,
        "mean_intensity": mean_val,
        "std_intensity": std_val,
        "clipped_pixel_pct": clipped_pct,
        "feature_distance": None,
    }

    if std_val < cfg.min_image_std:
        flags.append("low_variance_image")
        reasons.append(f"Image intensity std ({std_val:.2f}) below threshold ({cfg.min_image_std:.2f}).")
    elif std_val > cfg.max_image_std:
        flags.append("high_variance_image")
        reasons.append(f"Image intensity std ({std_val:.2f}) above threshold ({cfg.max_image_std:.2f}).")

    if mean_val < cfg.min_mean_intensity:
        flags.append("extremely_dark_image")
        reasons.append(f"Mean intensity ({mean_val:.2f}) below threshold ({cfg.min_mean_intensity:.2f}).")
    elif mean_val > cfg.max_mean_intensity:
        flags.append("extremely_bright_image")
        reasons.append(f"Mean intensity ({mean_val:.2f}) above threshold ({cfg.max_mean_intensity:.2f}).")

    if aspect > cfg.max_aspect_ratio:
        flags.append("extreme_aspect_ratio")
        reasons.append(f"Aspect ratio ({aspect:.2f}) exceeds maximum ({cfg.max_aspect_ratio:.2f}).")

    if clipped_pct > cfg.max_clipped_pixel_pct:
        flags.append("excessive_clipped_pixels")
        reasons.append(
            f"Clipped pixel fraction ({clipped_pct:.1f}%) exceeds threshold ({cfg.max_clipped_pixel_pct:.1f}%)."
        )

    # Optional feature-space L2 distance (only when both vector and centroid are supplied)
    if feature_vector is not None and reference_centroid is not None:
        fv = np.asarray(feature_vector, dtype=np.float64).ravel()
        rc = np.asarray(reference_centroid, dtype=np.float64).ravel()
        if fv.shape != rc.shape or fv.size == 0:
            flags.append("feature_shape_mismatch")
            reasons.append("feature_vector shape does not match reference_centroid.")
        elif not (np.all(np.isfinite(fv)) and np.all(np.isfinite(rc))):
            flags.append("nan_in_features")
            reasons.append("feature_vector or reference_centroid contains NaN/Inf.")
        else:
            dist = float(np.linalg.norm(fv - rc))
            metrics["feature_distance"] = dist
            if cfg.max_feature_distance is not None and dist > cfg.max_feature_distance:
                flags.append("high_feature_distance")
                reasons.append(
                    f"Feature distance ({dist:.3f}) exceeds threshold ({cfg.max_feature_distance:.3f})."
                )

    return OODReport(
        is_ood_flagged=len(flags) > 0,
        is_experimental=True,
        flags=flags,
        metrics=metrics,
        reasons=reasons,
    )
