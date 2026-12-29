"""Unit tests for src/self_audit/ood_detector.py."""

import numpy as np

from src.self_audit.ood_detector import OODThresholds, detect_ood_input, load_ood_thresholds


def _normal_mri(h: int = 128, w: int = 128) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.integers(30, 180, size=(h, w, 3), dtype=np.uint8)


def test_load_ood_thresholds():
    cfg = load_ood_thresholds()
    assert cfg.min_image_std < cfg.max_image_std
    assert cfg.max_aspect_ratio > 1.0


def test_normal_synthetic_image_not_flagged():
    report = detect_ood_input(_normal_mri())
    assert report.is_experimental is True
    assert report.is_ood_flagged is False
    assert report.flags == []
    assert "NOT been validated" in report.disclaimer


def test_all_black_image_flagged():
    black = np.zeros((64, 64, 3), dtype=np.uint8)
    report = detect_ood_input(black)
    assert report.is_ood_flagged is True
    assert "low_variance_image" in report.flags
    assert "extremely_dark_image" in report.flags


def test_extreme_aspect_ratio_flagged():
    wide = _normal_mri(h=20, w=200)
    report = detect_ood_input(wide)
    assert report.is_ood_flagged is True
    assert "extreme_aspect_ratio" in report.flags


def test_nan_image_handled_safely():
    bad = np.full((32, 32, 3), np.nan, dtype=np.float32)
    report = detect_ood_input(bad)
    assert report.is_ood_flagged is True
    assert "invalid_image_input" in report.flags


def test_optional_feature_distance_flag():
    img = _normal_mri()
    cfg = OODThresholds(max_feature_distance=2.0)
    report = detect_ood_input(
        img,
        feature_vector=np.array([5.0, 0.0, 0.0]),
        reference_centroid=np.array([0.0, 0.0, 0.0]),
        thresholds=cfg,
    )
    assert report.is_ood_flagged is True
    assert "high_feature_distance" in report.flags
    assert report.metrics["feature_distance"] == 5.0
