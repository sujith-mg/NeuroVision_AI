"""
src/evaluation/__init__.py
Quantitative evaluation metrics for NeuroVision AI 2.0 (Phase 4).
"""

from src.evaluation.classification_metrics import (
    compute_brier_score,
    compute_classification_report,
    compute_ece,
    compute_risk_coverage_curve,
    compute_selective_risk_coverage,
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
    "compute_classification_report",
    "compute_ece",
    "compute_risk_coverage_curve",
    "compute_selective_risk_coverage",
    "compute_dice_iou",
    "compute_segmentation_measurements",
    "compute_robustness_summary",
]
