"""Unit tests for src/self_audit/stress_simulator.py."""

import numpy as np
import pytest
from PIL import Image

from src.self_audit.stress_simulator import (
    SUPPORTED_TRANSFORMATIONS,
    apply_perturbation,
    generate_stress_suite,
    summarize_classification_stability,
    summarize_segmentation_stability,
)


def _sample_rgb(h: int = 64, w: int = 64) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


class TestApplyPerturbation:
    @pytest.mark.parametrize(
        "name,intensity",
        [
            ("gaussian_noise", 10.0),
            ("gaussian_blur", 3.0),
            ("brightness", 20.0),
            ("contrast", 1.2),
            ("rotation", 5.0),
            ("jpeg_degradation", 50.0),
        ],
    )
    def test_all_transformations_preserve_original_and_shape(self, name, intensity):
        img = _sample_rgb()
        original_copy = img.copy()
        res = apply_perturbation(img, name, intensity, seed=123)

        assert np.array_equal(img, original_copy)
        assert res.image.shape == img.shape
        assert res.image.dtype == np.uint8
        assert res.transformation == name
        assert res.image is not img

    def test_gaussian_noise_is_deterministic_with_seed(self):
        img = _sample_rgb()
        r1 = apply_perturbation(img, "gaussian_noise", 15.0, seed=42)
        r2 = apply_perturbation(img, "gaussian_noise", 15.0, seed=42)
        r3 = apply_perturbation(img, "gaussian_noise", 15.0, seed=99)

        assert np.array_equal(r1.image, r2.image)
        assert not np.array_equal(r1.image, r3.image)

    def test_accepts_pil_image(self):
        pil = Image.fromarray(_sample_rgb())
        res = apply_perturbation(pil, "brightness", -10.0)
        assert res.image.shape == (64, 64, 3)

    def test_rejects_nan_float_image(self):
        bad = np.zeros((32, 32, 3), dtype=np.float32)
        bad[0, 0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            apply_perturbation(bad, "gaussian_blur", 3.0)

    def test_rejects_invalid_transformation_and_intensity(self):
        img = _sample_rgb()
        with pytest.raises(ValueError, match="Unsupported transformation"):
            apply_perturbation(img, "invalid_op", 1.0)
        with pytest.raises(ValueError, match="jpeg_degradation"):
            apply_perturbation(img, "jpeg_degradation", 150.0)
        with pytest.raises(ValueError, match="contrast"):
            apply_perturbation(img, "contrast", 0.0)

    def test_generate_stress_suite_deterministic(self):
        img = _sample_rgb()
        s1 = generate_stress_suite(img, preset="mild", seed=7)
        s2 = generate_stress_suite(img, preset="mild", seed=7)
        assert len(s1) == len(s2) > 0
        assert {r.transformation for r in s1} == set(SUPPORTED_TRANSFORMATIONS)
        for a, b in zip(s1, s2):
            assert np.array_equal(a.image, b.image)


class TestStabilitySummaries:
    def test_classification_stability_metrics(self):
        base = {"class": "Glioma", "confidence": 0.90}
        pert = [
            {"class": "Glioma", "confidence": 0.80},
            {"class": "Meningioma", "confidence": 0.60},
        ]
        summary = summarize_classification_stability(base, pert)
        assert summary["num_tests"] == 2
        assert summary["flips"] == 1
        assert summary["flip_rate"] == pytest.approx(0.5)
        assert summary["agreement_rate"] == pytest.approx(0.5)
        assert summary["mean_confidence_drop"] == pytest.approx(0.20)
        assert summary["max_confidence_drop"] == pytest.approx(0.30)

    def test_segmentation_stability_handles_both_empty_masks(self):
        empty = np.zeros((32, 32), dtype=np.uint8)
        summary = summarize_segmentation_stability(empty, [empty.copy()], ground_truth_mask=empty.copy())
        assert summary["mean_stability_dice"] is None
        assert summary["mean_stability_iou"] is None
        assert summary["baseline_gt_dice"] is None

    def test_segmentation_stability_with_ground_truth(self):
        base = np.zeros((10, 10), dtype=np.uint8)
        base[2:6, 2:6] = 255
        gt = base.copy()
        pert = np.zeros((10, 10), dtype=np.uint8)
        pert[2:6, 2:4] = 255  # half overlap
        summary = summarize_segmentation_stability(base, [pert], ground_truth_mask=gt)
        assert summary["baseline_gt_dice"] == pytest.approx(1.0)
        assert summary["mean_stability_dice"] == pytest.approx(2 * 8 / (16 + 8))
        assert summary["mean_gt_iou"] == pytest.approx(8 / 16)
