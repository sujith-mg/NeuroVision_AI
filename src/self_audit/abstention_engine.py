"""
src/self_audit/abstention_engine.py
Adaptive abstention and reliability decision engine for NeuroVision AI 2.0.

Five explicit output states:
  1. RESULT ACCEPTED FOR REVIEW
  2. LOW CONFIDENCE
  3. NEEDS EXPERT REVIEW
  4. OUT-OF-DISTRIBUTION INPUT
  5. MODEL CONSISTENCY WARNING

SCIENTIFIC & SAFETY GUARANTEES:
  - Uses temperature scaling ONLY when a fitted validation temperature (T > 0)
    is explicitly provided. Never fits calibration parameters on the test set.
  - Low confidence NEVER automatically produces a Healthy prediction.
  - Empty segmentation masks NEVER independently establish a Healthy result.
  - Research decision-support mechanism only, not a clinical diagnosis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np


STATE_ACCEPTED = "RESULT ACCEPTED FOR REVIEW"
STATE_LOW_CONF = "LOW CONFIDENCE"
STATE_EXPERT_REVIEW = "NEEDS EXPERT REVIEW"
STATE_OOD = "OUT-OF-DISTRIBUTION INPUT"
STATE_CONSISTENCY_WARN = "MODEL CONSISTENCY WARNING"

ALL_ABSTENTION_STATES: tuple[str, ...] = (
    STATE_ACCEPTED,
    STATE_LOW_CONF,
    STATE_EXPERT_REVIEW,
    STATE_OOD,
    STATE_CONSISTENCY_WARN,
)

_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent / "configs" / "self_audit_defaults.json"


@dataclass(frozen=True)
class AbstentionThresholds:
    """Configurable thresholds loaded from configs/self_audit_defaults.json."""

    min_confidence: float = 0.70
    review_confidence: float = 0.85
    max_entropy_normalized: float = 0.65
    min_margin: float = 0.15
    max_flip_rate: float = 0.20
    min_cam_correlation: float = 0.50
    require_calibration_for_accept: bool = False


def load_abstention_thresholds(config_path: Optional[Path] = None) -> AbstentionThresholds:
    """Load abstention thresholds from JSON configuration."""
    path = Path(config_path) if config_path else _DEFAULT_CONFIG_PATH
    if not path.exists():
        return AbstentionThresholds()
    data = json.loads(path.read_text(encoding="utf-8"))
    section = data.get("abstention", {})
    return AbstentionThresholds(
        min_confidence=float(section.get("min_confidence", 0.70)),
        review_confidence=float(section.get("review_confidence", 0.85)),
        max_entropy_normalized=float(section.get("max_entropy_normalized", 0.65)),
        min_margin=float(section.get("min_margin", 0.15)),
        max_flip_rate=float(section.get("max_flip_rate", 0.20)),
        min_cam_correlation=float(section.get("min_cam_correlation", 0.50)),
        require_calibration_for_accept=bool(section.get("require_calibration_for_accept", False)),
    )


@dataclass
class AbstentionDecision:
    """Structured reliability decision and explanation."""

    state: str
    accepted_for_review: bool
    effective_confidence: Optional[float]
    is_calibrated: bool
    temperature_used: Optional[float]
    normalized_entropy: Optional[float]
    probability_margin: Optional[float]
    reasons: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    disclaimer: str = (
        "Research decision-support output only — NOT a clinical diagnosis. "
        "Low confidence or an empty segmentation mask never establishes a Healthy Brain."
    )


def apply_temperature_scaling(
    logits: Sequence[float],
    temperature: float,
) -> np.ndarray:
    """
    Apply post-hoc temperature scaling to raw logits.

    Caller must supply a ``temperature > 0`` fitted on a held-out validation split.
    Never fit temperature on test data.
    """
    t = float(temperature)
    if not np.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")

    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("logits must be a 1D sequence with at least 2 classes.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits contains NaN or infinite values.")

    scaled = arr / t
    scaled = scaled - np.max(scaled)  # numerical stability
    exp_vals = np.exp(scaled)
    return exp_vals / np.sum(exp_vals)


def _compute_entropy_and_margin(probs: np.ndarray) -> tuple[float, float]:
    p = np.clip(probs.astype(np.float64), 1e-12, 1.0)
    p = p / np.sum(p)
    entropy = float(-np.sum(p * np.log(p)))
    max_entropy = float(np.log(len(p)))
    norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
    sorted_p = np.sort(p)
    margin = float(sorted_p[-1] - sorted_p[-2]) if len(sorted_p) >= 2 else float(sorted_p[-1])
    return float(norm_entropy), float(margin)


def evaluate_abstention(
    probabilities: Sequence[float],
    logits: Optional[Sequence[float]] = None,
    validation_temperature: Optional[float] = None,
    consistency_status: Optional[str] = None,
    ood_flagged: bool = False,
    flip_rate: Optional[float] = None,
    cam_correlation: Optional[float] = None,
    mask_is_empty: Optional[bool] = None,
    thresholds: Optional[AbstentionThresholds] = None,
) -> AbstentionDecision:
    """
    Combine confidence calibration, entropy/margin, consistency, OOD, stress,
    and explanation stability signals into one of the five explicit states.

    Priority order (most conservative first):
      1. OUT-OF-DISTRIBUTION INPUT
      2. MODEL CONSISTENCY WARNING
      3. LOW CONFIDENCE
      4. NEEDS EXPERT REVIEW
      5. RESULT ACCEPTED FOR REVIEW
    """
    cfg = thresholds or load_abstention_thresholds()
    reasons: list[str] = []
    flags: list[str] = []

    is_calibrated = False
    temp_used: Optional[float] = None

    try:
        if validation_temperature is not None and logits is not None:
            probs_arr = apply_temperature_scaling(logits, validation_temperature)
            is_calibrated = True
            temp_used = float(validation_temperature)
        else:
            probs_arr = np.asarray(probabilities, dtype=np.float64)
            if probs_arr.ndim != 1 or probs_arr.size < 2:
                raise ValueError("probabilities must be a 1D sequence with at least 2 classes.")
            if not np.all(np.isfinite(probs_arr)):
                raise ValueError("probabilities contains NaN or infinite values.")
            if np.any(probs_arr < 0.0):
                raise ValueError("probabilities must be non-negative.")
            total = float(np.sum(probs_arr))
            if total <= 0.0:
                raise ValueError("probabilities sum must be > 0.")
            probs_arr = probs_arr / total
    except ValueError as exc:
        return AbstentionDecision(
            state=STATE_EXPERT_REVIEW,
            accepted_for_review=False,
            effective_confidence=None,
            is_calibrated=False,
            temperature_used=None,
            normalized_entropy=None,
            probability_margin=None,
            flags=["invalid_probability_input"],
            reasons=[f"Invalid model output: {exc}"],
        )

    eff_conf = float(np.max(probs_arr))
    norm_entropy, margin = _compute_entropy_and_margin(probs_arr)

    if validation_temperature is not None and logits is None:
        flags.append("missing_logits_for_calibration")
        reasons.append(
            "Validation temperature was supplied without raw logits; using uncalibrated probabilities."
        )

    if mask_is_empty is True:
        reasons.append("Empty segmentation mask observed; this does NOT independently indicate a Healthy Brain.")

    # 1. OOD input check (highest priority)
    if ood_flagged:
        flags.append("ood_flagged")
        reasons.append("Input flagged by experimental out-of-distribution/anomaly checks.")
        return AbstentionDecision(
            state=STATE_OOD,
            accepted_for_review=False,
            effective_confidence=eff_conf,
            is_calibrated=is_calibrated,
            temperature_used=temp_used,
            normalized_entropy=norm_entropy,
            probability_margin=margin,
            flags=flags,
            reasons=reasons,
        )

    # 2. Cross-task consistency warning
    if consistency_status == "CONSISTENCY_WARNING":
        flags.append("consistency_warning")
        reasons.append("Heuristic cross-task consistency check flagged a potential contradiction.")
        return AbstentionDecision(
            state=STATE_CONSISTENCY_WARN,
            accepted_for_review=False,
            effective_confidence=eff_conf,
            is_calibrated=is_calibrated,
            temperature_used=temp_used,
            normalized_entropy=norm_entropy,
            probability_margin=margin,
            flags=flags,
            reasons=reasons,
        )

    # 3. Low confidence check (never auto-declares Healthy)
    if eff_conf < cfg.min_confidence:
        flags.append("below_min_confidence")
        reasons.append(
            f"Effective confidence ({eff_conf:.2f}) is below minimum threshold ({cfg.min_confidence:.2f}). "
            "Model abstains rather than assuming Healthy."
        )
        return AbstentionDecision(
            state=STATE_LOW_CONF,
            accepted_for_review=False,
            effective_confidence=eff_conf,
            is_calibrated=is_calibrated,
            temperature_used=temp_used,
            normalized_entropy=norm_entropy,
            probability_margin=margin,
            flags=flags,
            reasons=reasons,
        )

    # 4. Expert review triggers
    if eff_conf < cfg.review_confidence:
        flags.append("moderate_confidence")
        reasons.append(
            f"Confidence ({eff_conf:.2f}) is below high-confidence review threshold ({cfg.review_confidence:.2f})."
        )
    if norm_entropy > cfg.max_entropy_normalized:
        flags.append("high_entropy")
        reasons.append(
            f"Normalized entropy ({norm_entropy:.2f}) exceeds threshold ({cfg.max_entropy_normalized:.2f})."
        )
    if margin < cfg.min_margin:
        flags.append("narrow_margin")
        reasons.append(f"Top-2 probability margin ({margin:.2f}) is below threshold ({cfg.min_margin:.2f}).")
    if flip_rate is not None:
        if not np.isfinite(float(flip_rate)):
            flags.append("invalid_flip_rate")
            reasons.append("Perturbation flip rate is NaN/infinite.")
        elif float(flip_rate) > cfg.max_flip_rate:
            flags.append("unstable_under_stress")
            reasons.append(
                f"Stress-test flip rate ({float(flip_rate):.2f}) exceeds threshold ({cfg.max_flip_rate:.2f})."
            )
    if cam_correlation is not None:
        if not np.isfinite(float(cam_correlation)):
            flags.append("invalid_cam_correlation")
            reasons.append("CAM correlation is NaN/infinite.")
        elif float(cam_correlation) < cfg.min_cam_correlation:
            flags.append("unstable_explanation")
            reasons.append(
                f"Grad-CAM correlation ({float(cam_correlation):.2f}) is below threshold ({cfg.min_cam_correlation:.2f})."
            )
    if consistency_status == "UNCERTAIN":
        flags.append("uncertain_consistency")
        reasons.append("Heuristic consistency check reported UNCERTAIN.")
    if cfg.require_calibration_for_accept and not is_calibrated:
        flags.append("uncalibrated_confidence")
        reasons.append("Calibration is required for acceptance, but no validation temperature was supplied.")

    review_flags = {
        "moderate_confidence",
        "high_entropy",
        "narrow_margin",
        "invalid_flip_rate",
        "unstable_under_stress",
        "invalid_cam_correlation",
        "unstable_explanation",
        "uncertain_consistency",
        "uncalibrated_confidence",
    }
    if any(f in review_flags for f in flags):
        return AbstentionDecision(
            state=STATE_EXPERT_REVIEW,
            accepted_for_review=False,
            effective_confidence=eff_conf,
            is_calibrated=is_calibrated,
            temperature_used=temp_used,
            normalized_entropy=norm_entropy,
            probability_margin=margin,
            flags=flags,
            reasons=reasons,
        )

    # 5. Accepted for research review
    reasons.append("All configured reliability checks passed; accepted for human research review.")
    return AbstentionDecision(
        state=STATE_ACCEPTED,
        accepted_for_review=True,
        effective_confidence=eff_conf,
        is_calibrated=is_calibrated,
        temperature_used=temp_used,
        normalized_entropy=norm_entropy,
        probability_margin=margin,
        flags=flags,
        reasons=reasons,
    )
