"""
src/evaluation/__init__.py
Quantitative evaluation metrics for NeuroVision AI 2.0 (Phase 4).
"""

from src.evaluation.classification_metrics import (
    compute_brier_score,
    compute_class_sensitivity_specificity,
    compute_classification_report,
    compute_ece,
    compute_risk_coverage_curve,
    compute_selective_risk_coverage,
)
from src.evaluation.calibration import (
    build_reliability_diagram_data,
    compute_nll,
    fit_temperature_scaling,
    softmax_with_temperature,
)
from src.evaluation.segmentation_metrics import (
    compute_dice_iou,
    compute_segmentation_measurements,
)
from src.evaluation.robustness_metrics import (
    compute_robustness_summary,
)

__all__ = [
    "compute_brier_score",
    "compute_class_sensitivity_specificity",
    "compute_classification_report",
    "compute_ece",
    "compute_risk_coverage_curve",
    "compute_selective_risk_coverage",
    "build_reliability_diagram_data",
    "compute_nll",
    "fit_temperature_scaling",
    "softmax_with_temperature",
    "compute_dice_iou",
    "compute_segmentation_measurements",
    "compute_robustness_summary",
]
