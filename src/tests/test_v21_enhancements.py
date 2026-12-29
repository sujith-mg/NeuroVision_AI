"""Unit tests for NeuroVision AI 2.1 enhancements."""

import numpy as np
import pytest

from src.evaluation.calibration import (
    build_reliability_diagram_data,
    compute_nll,
    fit_temperature_scaling,
    softmax_with_temperature,
)
from src.evaluation.classification_metrics import compute_class_sensitivity_specificity
from src.self_audit.stress_simulator import (
    SUPPORTED_TRANSFORMATIONS,
    apply_perturbation,
    generate_stress_suite,
)


def test_calibration_refuses_test_split():
    logits = np.array([[2.0, 0.5], [0.2, 1.8]])
    with pytest.raises(ValueError, match="Refusing to fit temperature"):
        fit_temperature_scaling(logits, [0, 1], split_name="test")
    with pytest.raises(ValueError, match="Refusing to fit temperature"):
        fit_temperature_scaling(logits, [0, 1], split_name="held_out_test")


def test_calibration_fits_on_validation_split():
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3, size=(40, 4))
    labels = logits.argmax(axis=1)
    # Introduce a few errors so optimal T is finite
    labels[:5] = (labels[:5] + 1) % 4
    res = fit_temperature_scaling(logits, labels, split_name="validation")
    assert res["is_calibrated"] is True
    assert 0.1 <= res["temperature"] <= 10.0
    assert res["calibrated"]["nll"] <= res["raw"]["nll"] + 1e-6

    probs = softmax_with_temperature(logits, res["temperature"])
    assert np.isfinite(compute_nll(labels, probs))
    bins = build_reliability_diagram_data(labels, probs, num_bins=5)
    assert len(bins) > 0


def test_sensitivity_specificity():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    res = compute_class_sensitivity_specificity(y_true, y_pred, class_names=["A", "B"])
    assert res["A"]["sensitivity"] == pytest.approx(0.5)
    assert res["A"]["specificity"] == pytest.approx(1.0)
    assert res["B"]["sensitivity"] == pytest.approx(1.0)
    assert res["B"]["specificity"] == pytest.approx(0.5)


def test_new_stress_transforms_motion_blur_and_resolution():
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    orig = img.copy()

    mb = apply_perturbation(img, "motion_blur", 5.0)
    rd = apply_perturbation(img, "resolution_degradation", 0.5)

    assert "motion_blur" in SUPPORTED_TRANSFORMATIONS
    assert "resolution_degradation" in SUPPORTED_TRANSFORMATIONS
    assert mb.image.shape == img.shape and mb.image.dtype == np.uint8
    assert rd.image.shape == img.shape and rd.image.dtype == np.uint8
    assert np.array_equal(img, orig)

    with pytest.raises(ValueError, match="resolution_degradation"):
        apply_perturbation(img, "resolution_degradation", 1.5)

    suite = generate_stress_suite(img, preset="mild", seed=11)
    assert {r.transformation for r in suite} == set(SUPPORTED_TRANSFORMATIONS)
