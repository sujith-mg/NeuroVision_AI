"""Unit tests for src/mlops/experiment_tracker.py."""

from pathlib import Path

import pytest

from src.mlops.experiment_tracker import (
    append_experiment,
    filter_experiments,
    load_experiments,
)


def test_append_load_and_filter_jsonl(tmp_path: Path):
    log_file = tmp_path / "experiments.jsonl"
    rec = append_experiment(
        experiment_id="exp_001",
        metrics={"dice": 0.83},
        config={"seed": 42},
        model_versions={"classifier": "v1.0"},
        model_sha256={"classifier": "abc123"},
        seed=42,
        file_path=log_file,
    )
    assert rec["experiment_id"] == "exp_001"

    records, malformed = load_experiments(log_file)
    assert len(records) == 1
    assert malformed == 0

    filtered = filter_experiments(records, experiment_id_contains="001", model_version="v1.0")
    assert len(filtered) == 1
    assert filter_experiments(records, model_version="v9.9") == []


def test_duplicate_experiment_id_rejected(tmp_path: Path):
    log_file = tmp_path / "experiments.jsonl"
    append_experiment("dup_1", file_path=log_file)
    with pytest.raises(ValueError, match="Duplicate experiment_id"):
        append_experiment("dup_1", file_path=log_file)


def test_malformed_lines_skipped_gracefully(tmp_path: Path):
    log_file = tmp_path / "experiments.jsonl"
    log_file.write_text('{"experiment_id": "ok_1"}\n{bad json\n[]\n', encoding="utf-8")
    records, malformed = load_experiments(log_file)
    assert len(records) == 1
    assert malformed == 2


def test_rejects_forbidden_pii_keys(tmp_path: Path):
    log_file = tmp_path / "experiments.jsonl"
    with pytest.raises(ValueError, match="Forbidden PII"):
        append_experiment("pii_1", config={"patient_name": "Alice"}, file_path=log_file)
