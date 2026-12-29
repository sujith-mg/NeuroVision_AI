"""
src/self_audit/__init__.py
NeuroVision AI 2.0 — Core Self-Audit Engine (Phase 3).

Modules:
  - stress_simulator:   Deterministic, non-destructive MRI perturbations.
  - consistency_engine: Heuristic cross-task consistency checks.
  - explanation_tester: Quantitative Grad-CAM stability & optional mask overlap.
"""

from src.self_audit.stress_simulator import (
    PerturbationResult,
    STRESS_PRESETS,
    SUPPORTED_TRANSFORMATIONS,
    apply_perturbation,
    generate_stress_suite,
    summarize_classification_stability,
    summarize_segmentation_stability,
)
from src.self_audit.consistency_engine import (
    ConsistencyReport,
    ConsistencyThresholds,
    evaluate_cross_task_consistency,
)
from src.self_audit.explanation_tester import (
    ExplanationAudit,
    compare_cam_maps,
    compute_mask_overlap,
    compute_occlusion_sensitivity,
)
from src.self_audit.ood_detector import (
    OODReport,
    OODThresholds,
    detect_ood_input,
    load_ood_thresholds,
)
from src.self_audit.abstention_engine import (
    ALL_ABSTENTION_STATES,
    AbstentionDecision,
    AbstentionThresholds,
    STATE_ACCEPTED,
    STATE_CONSISTENCY_WARN,
    STATE_EXPERT_REVIEW,
    STATE_LOW_CONF,
    STATE_OOD,
    apply_temperature_scaling,
    evaluate_abstention,
    load_abstention_thresholds,
)

__all__ = [
    "PerturbationResult",
    "STRESS_PRESETS",
    "SUPPORTED_TRANSFORMATIONS",
    "apply_perturbation",
    "generate_stress_suite",
    "summarize_classification_stability",
    "summarize_segmentation_stability",
    "ConsistencyReport",
    "ConsistencyThresholds",
    "evaluate_cross_task_consistency",
    "ExplanationAudit",
    "compare_cam_maps",
    "compute_mask_overlap",
    "compute_occlusion_sensitivity",
    "OODReport",
    "OODThresholds",
    "detect_ood_input",
    "load_ood_thresholds",
    "ALL_ABSTENTION_STATES",
    "AbstentionDecision",
    "AbstentionThresholds",
    "STATE_ACCEPTED",
    "STATE_CONSISTENCY_WARN",
    "STATE_EXPERT_REVIEW",
    "STATE_LOW_CONF",
    "STATE_OOD",
    "apply_temperature_scaling",
    "evaluate_abstention",
    "load_abstention_thresholds",
]
