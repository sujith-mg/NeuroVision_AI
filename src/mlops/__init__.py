"""
src/mlops/__init__.py
Lightweight local MLOps package for NeuroVision AI 2.0 (Phase 6).
"""

from src.mlops.experiment_tracker import (
    DEFAULT_EXPERIMENTS_FILE,
    append_experiment,
    filter_experiments,
    load_experiments,
)
from src.mlops.model_registry import (
    DEFAULT_MODEL_REGISTRY,
    IntegrityResult,
    ModelMetadata,
    compute_file_sha256,
    get_registry_summary,
    verify_checkpoint,
)

__all__ = [
    "DEFAULT_EXPERIMENTS_FILE",
    "append_experiment",
    "filter_experiments",
    "load_experiments",
    "DEFAULT_MODEL_REGISTRY",
    "IntegrityResult",
    "ModelMetadata",
    "compute_file_sha256",
    "get_registry_summary",
    "verify_checkpoint",
]
