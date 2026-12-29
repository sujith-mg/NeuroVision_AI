"""Unit tests for src/self_audit/explanation_tester.py."""

import numpy as np
import pytest

from src.self_audit.explanation_tester import (
    compare_cam_maps,
    compute_mask_overlap,
    compute_occlusion_sensitivity,
)


def _gradient_cam(h: int = 32, w: int = 32) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    cam = (xx + yy).astype(np.float32)
    return cam / cam.max()


def test_identical_cams_have_unit_similarity():
    cam = _gradient_cam()
    audit = compare_cam_maps(cam, cam.copy())
    assert audit.is_explanation_metric is True
    assert audit.cam_is_constant is False
    assert audit.cosine_similarity == pytest.approx(1.0, abs=1e-5)
    assert audit.pearson_correlation == pytest.approx(1.0, abs=1e-5)
    assert audit.spearman_correlation == pytest.approx(1.0, abs=1e-5)
    assert audit.mean_abs_diff == pytest.approx(0.0, abs=1e-6)


def test_constant_cam_handled_safely():
    cam = _gradient_cam()
    const_zero = np.zeros_like(cam)
    audit = compare_cam_maps(cam, const_zero)
    assert audit.cam_is_constant is True
    assert audit.cosine_similarity is None
    assert audit.pearson_correlation is None
    assert audit.spearman_correlation is None
    assert audit.mean_abs_diff is not None


def test_nan_cam_raises_value_error():
    cam = _gradient_cam()
    bad = cam.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        compare_cam_maps(cam, bad)


def test_empty_mask_overlap_returns_none():
    cam = _gradient_cam()
    empty_mask = np.zeros_like(cam, dtype=np.uint8)
    res = compute_mask_overlap(cam, empty_mask, threshold=0.5)
    assert res["cam_mask_iou"] is None
    assert res["energy_inside_mask"] is None
    assert any("empty" in n.lower() for n in res["notes"])


def test_mask_overlap_perfect_match():
    cam = np.zeros((20, 20), dtype=np.float32)
    cam[5:15, 5:15] = 1.0
    mask = (cam > 0).astype(np.uint8) * 255
    res = compute_mask_overlap(cam, mask, threshold=0.5)
    assert res["cam_mask_iou"] == pytest.approx(1.0)
    assert res["energy_inside_mask"] == pytest.approx(1.0)


def test_occlusion_sensitivity_non_destructive_and_localizes():
    img = np.zeros((32, 32, 3), dtype=np.float32)
    img[8:24, 8:24] = 1.0
    original = img.copy()

    def dummy_prob(arr: np.ndarray) -> float:
        return float(np.mean(arr[8:24, 8:24]))

    occ = compute_occlusion_sensitivity(img, dummy_prob, patch_size=8, stride=8)
    assert np.array_equal(img, original)
    assert occ.shape == (32, 32)
    assert occ.dtype == np.float32
    assert occ[12, 12] > occ[0, 0]
