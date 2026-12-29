"""Unit tests for src/evaluation/* modules."""

import numpy as np
import pytest

from src.evaluation.classification_metrics import (
    compute_brier_score,
    compute_classification_report,
    compute_ece,
    compute_risk_coverage_curve,
    compute_selective_risk_coverage,
)
from src.evaluation.robustness_metrics import compute_robustness_summary
from src.evaluation.segmentation_metrics import (
    compute_dice_iou,
    compute_segmentation_measurements,
)


def test_classification_report_handles_imbalance():
    y_true = [0, 0, 1, 2]
    y_pred = [0, 1, 1, 2]
    names = ["Glioma", "Meningioma", "Pituitary Tumor", "Healthy Brain"]
    rep = compute_classification_report(y_true, y_pred, class_names=names)
    assert rep["num_samples"] == 4
    assert rep["accuracy"] == pytest.approx(0.75)
    assert len(rep["confusion_matrix"]) == 4
    assert rep["per_class"]["Healthy Brain"]["support"] == 0
    assert rep["per_class"]["Healthy Brain"]["f1"] == 0.0


def test_ece_and_brier_perfect_predictions():
    y_true = [0, 1]
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert compute_ece(y_true, probs, num_bins=5)["ece"] == pytest.approx(0.0)
    assert compute_brier_score(y_true, probs) == pytest.approx(0.0)


def test_ece_rejects_nan():
    with pytest.raises(ValueError, match="NaN"):
        compute_ece([0, 1], np.array([[np.nan, 0.5], [0.2, 0.8]]))


def test_selective_risk_and_zero_accepted_denominator():
    res_none = compute_selective_risk_coverage([0, 1], [0, 0], [False, False])
    assert res_none["coverage"] == 0.0
    assert res_none["selective_risk"] is None
    assert "n_accepted" in res_none["selective_risk_definition"]

    res_some = compute_selective_risk_coverage([0, 1, 1, 0], [0, 1, 0, 0], [True, True, False, True])
    assert res_some["coverage"] == pytest.approx(0.75)
    assert res_some["selective_risk"] == pytest.approx(0.0)


def test_risk_coverage_curve_monotone_len():
    curve = compute_risk_coverage_curve([0, 1, 0], [0, 1, 1], [0.95, 0.80, 0.55], [0.5, 0.75, 0.9])
    assert len(curve) == 3
    assert curve[0]["coverage"] >= curve[1]["coverage"] >= curve[2]["coverage"]


def test_segmentation_dice_iou_and_measurements():
    empty = np.zeros((20, 20), dtype=np.uint8)
    assert compute_dice_iou(empty, empty)["both_empty"] is True
    assert compute_dice_iou(empty, empty)["dice"] is None

    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:6, 2:6] = 255
    m_no_space = compute_segmentation_measurements(mask)
    assert m_no_space["area_px"] == 16
    assert m_no_space["coverage_pct"] == pytest.approx(16.0)
    assert m_no_space["area_mm2"] is None
    assert m_no_space["physical_spacing_available"] is False

    m_space = compute_segmentation_measurements(mask, pixel_spacing_mm=(0.5, 0.5))
    assert m_space["area_mm2"] == pytest.approx(4.0)
    assert m_space["physical_spacing_available"] is True


def test_robustness_summary():
    out = compute_robustness_summary(
        {"flip_rate": 0.25, "mean_confidence_drop": 0.1},
        {"mean_stability_dice": 0.85, "mean_stability_iou": 0.74},
        cam_correlations=[0.9, None, 0.7],
    )
    assert out["classification_agreement_rate"] == pytest.approx(0.75)
    assert out["mean_cam_correlation"] == pytest.approx(0.8)
