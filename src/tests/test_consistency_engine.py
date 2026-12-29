"""Unit tests for src/self_audit/consistency_engine.py."""

import numpy as np

from src.self_audit.consistency_engine import (
    ConsistencyThresholds,
    evaluate_cross_task_consistency,
)


def _clf(cls_name: str, conf: float) -> dict:
    classes = ["Glioma", "Meningioma", "Pituitary Tumor", "Healthy Brain"]
    rem = (1.0 - conf) / 3.0
    probs = {c: (conf if c == cls_name else rem) for c in classes}
    return {"class": cls_name, "confidence": conf, "probabilities": probs}


def test_tumor_with_empty_mask_triggers_warning_and_disclaimer():
    empty = np.zeros((64, 64), dtype=np.uint8)
    report = evaluate_cross_task_consistency(_clf("Glioma", 0.92), empty)

    assert report.is_heuristic is True
    assert report.status == "CONSISTENCY_WARNING"
    assert "tumor_class_with_empty_mask" in report.flags
    assert report.mask_is_empty is True
    assert "NOT prove" in report.disclaimer


def test_healthy_with_empty_mask_does_not_claim_proof_of_health():
    empty = np.zeros((64, 64), dtype=np.uint8)
    report = evaluate_cross_task_consistency(_clf("Healthy Brain", 0.95), empty)

    assert report.is_heuristic is True
    assert report.status == "CONSISTENT_HEURISTIC"
    assert any("NOT proof of a Healthy Brain" in n for n in report.notes)


def test_healthy_with_unexpected_mask_triggers_warning():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:30, 10:30] = 255  # 4% of slice
    prob_map = (mask > 0).astype(np.float32) * 0.85

    report = evaluate_cross_task_consistency(_clf("Healthy Brain", 0.90), mask, prob_map=prob_map)
    assert report.status == "CONSISTENCY_WARNING"
    assert "healthy_class_with_unexpected_mask" in report.flags
    assert report.mean_mask_prob_inside is not None


def test_tumor_with_substantial_mask_is_heuristic_consistent():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:40, 20:40] = 255  # 4% of slice
    report = evaluate_cross_task_consistency(
        _clf("Meningioma", 0.88),
        mask,
        thresholds=ConsistencyThresholds(min_tumor_area_pct=0.25),
    )
    assert report.status == "CONSISTENT_HEURISTIC"
    assert report.flags == []


def test_handles_nan_probabilities_and_invalid_mask_safely():
    bad_clf = {"class": "Glioma", "confidence": float("nan"), "probabilities": {}}
    mask = np.zeros((32, 32), dtype=np.uint8)
    r1 = evaluate_cross_task_consistency(bad_clf, mask)
    assert r1.status == "INVALID_INPUT"

    bad_mask = np.full((32, 32), np.nan, dtype=np.float32)
    r2 = evaluate_cross_task_consistency(_clf("Glioma", 0.9), bad_mask)
    assert r2.status == "INVALID_INPUT"
    assert "nan_in_segmentation_mask" in r2.flags


def test_handles_prob_map_shape_mismatch():
    mask = np.zeros((32, 32), dtype=np.uint8)
    prob_map = np.zeros((16, 16), dtype=np.float32)
    report = evaluate_cross_task_consistency(_clf("Glioma", 0.9), mask, prob_map=prob_map)
    assert report.status == "INVALID_INPUT"
    assert "prob_map_shape_mismatch" in report.flags
