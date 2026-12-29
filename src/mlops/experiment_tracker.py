"""
src/mlops/experiment_tracker.py
Lightweight local JSONL experiment tracker for NeuroVision AI 2.0.

Privacy & Safety Guarantees:
  - Append-only JSONL storage (never overwrites existing experiment history).
  - Rejects duplicate experiment IDs.
  - Skips malformed JSONL lines gracefully without crashing the viewer.
  - Refuses known PII/image keys (patient_name, mrn, dob, image_bytes, raw_image).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Optional


PROJECT_ROOT = Path(__file__).parent.parent.parent
DEFAULT_EXPERIMENTS_FILE = PROJECT_ROOT / "logs" / "experiments.jsonl"

_FORBIDDEN_KEYS = {"patient_name", "mrn", "dob", "email", "phone", "image_bytes", "raw_image"}


def _check_no_forbidden_keys(obj: Any) -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k).lower() in _FORBIDDEN_KEYS:
                raise ValueError(f"Forbidden PII/raw-image key '{k}' is not allowed in experiment logs.")
            _check_no_forbidden_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _check_no_forbidden_keys(item)


def load_experiments(
    file_path: Optional[Path] = None,
) -> tuple[list[dict], int]:
    """
    Load valid JSONL experiment records safely.

    Returns:
        (records, malformed_line_count)
    """
    path = Path(file_path) if file_path else DEFAULT_EXPERIMENTS_FILE
    if not path.exists():
        return [], 0

    records: list[dict] = []
    malformed = 0

    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    records.append(parsed)
                else:
                    malformed += 1
            except json.JSONDecodeError:
                malformed += 1

    return records, malformed


def append_experiment(
    experiment_id: str,
    metrics: Optional[Mapping[str, Any]] = None,
    config: Optional[Mapping[str, Any]] = None,
    model_versions: Optional[Mapping[str, str]] = None,
    model_sha256: Optional[Mapping[str, Optional[str]]] = None,
    seed: Optional[int] = None,
    notes: str = "",
    file_path: Optional[Path] = None,
) -> dict:
    """
    Append a single reproducible experiment record to the local JSONL store.

    Raises:
        ValueError: if ``experiment_id`` is empty, duplicated, or contains forbidden keys.
    """
    exp_id = str(experiment_id).strip()
    if not exp_id:
        raise ValueError("experiment_id must be a non-empty string.")

    record: dict[str, Any] = {
        "experiment_id": exp_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": int(seed) if seed is not None else None,
        "config": dict(config) if config else {},
        "model_versions": dict(model_versions) if model_versions else {},
        "model_sha256": dict(model_sha256) if model_sha256 else {},
        "metrics": dict(metrics) if metrics else {},
        "notes": str(notes),
    }

    _check_no_forbidden_keys(record)

    path = Path(file_path) if file_path else DEFAULT_EXPERIMENTS_FILE
    existing, _ = load_experiments(path)
    if any(r.get("experiment_id") == exp_id for r in existing):
        raise ValueError(f"Duplicate experiment_id '{exp_id}' already exists in tracker.")

    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(record, ensure_ascii=False, allow_nan=False)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(serialized + "\n")

    return record


def filter_experiments(
    records: list[dict],
    experiment_id_contains: Optional[str] = None,
    model_version: Optional[str] = None,
) -> list[dict]:
    """Filter loaded experiment records by substring or model version."""
    out: list[dict] = []
    needle = experiment_id_contains.lower() if experiment_id_contains else None
    for rec in records:
        if needle and needle not in str(rec.get("experiment_id", "")).lower():
            continue
        if model_version:
            versions = rec.get("model_versions") or {}
            if model_version not in versions.values():
                continue
        out.append(rec)
    return out
