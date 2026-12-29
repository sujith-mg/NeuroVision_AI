"""Unit tests for src/self_audit/abstention_engine.py."""

import numpy as np
import pytest

from src.self_audit.abstention_engine import (
    ALL_ABSTENTION_STATES,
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


def test_config_loads_defaults():
    cfg = load_abstention_thresholds()
    assert 0.0 < cfg.min_confidence < cfg.review_confidence <= 1.0
    assert len(ALL_ABSTENTION_STATES) == 5


def test_temperature_scaling_softens_when_t_gt_1():
    logits = [4.0, 1.0, 0.5, 0.0]
    p_raw = apply_temperature_scaling(logits, temperature=1.0)
    p_cal = apply_temperature_scaling(logits, temperature=2.0)
    assert np.isclose(p_cal.sum(), 1.0)
    assert p_cal.max() < p_raw.max()


def test_temperature_scaling_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="temperature"):
        apply_temperature_scaling([1.0, 2.0], temperature=0.0)
    with pytest.raises(ValueError, match="NaN"):
        apply_temperature_scaling([1.0, float("nan")], temperature=1.0)


def test_all_five_states_reachable():
    # 1. OOD highest priority
    d_ood = evaluate_abstention([0.99, 0.01, 0.0, 0.0], ood_flagged=True, consistency_status="CONSISTENCY_WARNING")
    assert d_ood.state == STATE_OOD
    assert d_ood.accepted_for_review is False

    # 2. Consistency warning
    d_con = evaluate_abstention([0.95, 0.05, 0.0, 0.0], consistency_status="CONSISTENCY_WARNING")
    assert d_con.state == STATE_CONSISTENCY_WARN
    assert d_con.accepted_for_review is False

    # 3. Low confidence (never assumes Healthy)
    d_low = evaluate_abstention([0.40, 0.30, 0.20, 0.10], mask_is_empty=True)
    assert d_low.state == STATE_LOW_CONF
    assert d_low.accepted_for_review is False
    assert any("does NOT independently indicate a Healthy Brain" in r for r in d_low.reasons)

    # 4. Needs expert review (unstable under stress)
    d_rev = evaluate_abstention([0.92, 0.04, 0.02, 0.02], flip_rate=0.50)
    assert d_rev.state == STATE_EXPERT_REVIEW
    assert d_rev.accepted_for_review is False
    assert "unstable_under_stress" in d_rev.flags

    # 5. Accepted for review
    d_acc = evaluate_abstention(
        [0.95, 0.02, 0.02, 0.01],
        logits=[5.0, 1.0, 1.0, 0.5],
        validation_temperature=1.2,
        consistency_status="CONSISTENT_HEURISTIC",
        ood_flagged=False,
        flip_rate=0.0,
        cam_correlation=0.9,
    )
    assert d_acc.state == STATE_ACCEPTED
    assert d_acc.accepted_for_review is True
    assert d_acc.is_calibrated is True
    assert d_acc.temperature_used == pytest.approx(1.2)


def test_require_calibration_flag_blocks_uncalibrated_acceptance():
    cfg = AbstentionThresholds(require_calibration_for_accept=True)
    dec = evaluate_abstention([0.95, 0.02, 0.02, 0.01], thresholds=cfg)
    assert dec.state == STATE_EXPERT_REVIEW
    assert "uncalibrated_confidence" in dec.flags


def test_nan_probabilities_handled_safely():
    dec = evaluate_abstention([float("nan"), 0.5, 0.5])
    assert dec.state == STATE_EXPERT_REVIEW
    assert dec.accepted_for_review is False
    assert "invalid_probability_input" in dec.flags
