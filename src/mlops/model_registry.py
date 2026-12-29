"""
src/mlops/model_registry.py
Lightweight model metadata registry and SHA-256 checkpoint integrity verifier.

Never modifies or overwrites existing trained model checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Optional


PROJECT_ROOT = Path(__file__).parent.parent.parent


@dataclass(frozen=True)
class ModelMetadata:
    """Metadata record describing a registered trained model checkpoint."""

    name: str
    architecture: str
    version: str
    relative_path: str
    expected_sha256: Optional[str] = None
    expected_size_bytes: Optional[int] = None
    dataset_note: str = ""


@dataclass(frozen=True)
class IntegrityResult:
    """Outcome of verifying a checkpoint file against registered metadata."""

    name: str
    version: str
    exists: bool
    status: str  # "OK" | "MISSING" | "CHECKSUM_MISMATCH" | "SIZE_MISMATCH" | "UNVERIFIED" | "ERROR"
    actual_size_bytes: Optional[int]
    actual_sha256: Optional[str]
    expected_sha256: Optional[str]
    message: str


DEFAULT_MODEL_REGISTRY: dict[str, ModelMetadata] = {
    "classifier": ModelMetadata(
        name="EfficientNet-B0 Classifier",
        architecture="EfficientNet-B0 (4-class)",
        version="v1.0",
        relative_path="models/classifier_efficientnet.pth",
        expected_sha256="c1f5425e8f9004d6cbd41531d941ab23d47ef3a9bb88bc2c40e9df573d1cfeed",
        expected_size_bytes=16350159,
        dataset_note="Brain Tumor MRI Dataset (4 classes)",
    ),
    "segmenter": ModelMetadata(
        name="U-Net 2D Segmenter",
        architecture="2D U-Net (1->64..1024..1)",
        version="v1.0",
        relative_path="models/segmenter_unet_10epoch_best.pth",
        expected_sha256="96914acf0f9e19f4a5135fc6ae0f25ff2009b68f69adacf02da609274f893067",
        expected_size_bytes=124234871,
        dataset_note="BRISC 2025 2D MRI segmentation dataset",
    ),
}


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 checksum of a file without loading it all into RAM."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_checkpoint(
    metadata: ModelMetadata,
    root_dir: Optional[Path] = None,
    override_path: Optional[Path] = None,
) -> IntegrityResult:
    """
    Verify existence, size, and SHA-256 checksum of a registered checkpoint.
    Never modifies the file.
    """
    base = Path(root_dir) if root_dir else PROJECT_ROOT
    ckpt_path = Path(override_path) if override_path else (base / metadata.relative_path)

    if not ckpt_path.exists():
        return IntegrityResult(
            name=metadata.name,
            version=metadata.version,
            exists=False,
            status="MISSING",
            actual_size_bytes=None,
            actual_sha256=None,
            expected_sha256=metadata.expected_sha256,
            message=f"Checkpoint not found: {metadata.relative_path}",
        )

    try:
        actual_size = int(ckpt_path.stat().st_size)
        actual_sha = compute_file_sha256(ckpt_path)
    except OSError as exc:
        return IntegrityResult(
            name=metadata.name,
            version=metadata.version,
            exists=True,
            status="ERROR",
            actual_size_bytes=None,
            actual_sha256=None,
            expected_sha256=metadata.expected_sha256,
            message=f"Failed to read checkpoint: {exc}",
        )

    if metadata.expected_size_bytes is not None and actual_size != metadata.expected_size_bytes:
        return IntegrityResult(
            name=metadata.name,
            version=metadata.version,
            exists=True,
            status="SIZE_MISMATCH",
            actual_size_bytes=actual_size,
            actual_sha256=actual_sha,
            expected_sha256=metadata.expected_sha256,
            message=f"Size mismatch: expected {metadata.expected_size_bytes} bytes, got {actual_size} bytes.",
        )

    if metadata.expected_sha256 is not None:
        if actual_sha.lower() != metadata.expected_sha256.lower():
            return IntegrityResult(
                name=metadata.name,
                version=metadata.version,
                exists=True,
                status="CHECKSUM_MISMATCH",
                actual_size_bytes=actual_size,
                actual_sha256=actual_sha,
                expected_sha256=metadata.expected_sha256,
                message="SHA-256 checksum does not match registered v1.0 digest.",
            )
        return IntegrityResult(
            name=metadata.name,
            version=metadata.version,
            exists=True,
            status="OK",
            actual_size_bytes=actual_size,
            actual_sha256=actual_sha,
            expected_sha256=metadata.expected_sha256,
            message="Checkpoint verified (size and SHA-256 match).",
        )

    return IntegrityResult(
        name=metadata.name,
        version=metadata.version,
        exists=True,
        status="UNVERIFIED",
        actual_size_bytes=actual_size,
        actual_sha256=actual_sha,
        expected_sha256=None,
        message="Checkpoint present; no expected SHA-256 registered.",
    )


def get_registry_summary(root_dir: Optional[Path] = None) -> list[dict]:
    """Return integrity summaries for all default registered models."""
    summary: list[dict] = []
    for key, meta in DEFAULT_MODEL_REGISTRY.items():
        res = verify_checkpoint(meta, root_dir=root_dir)
        summary.append({
            "key": key,
            "name": meta.name,
            "architecture": meta.architecture,
            "version": meta.version,
            "relative_path": meta.relative_path,
            "dataset_note": meta.dataset_note,
            "exists": res.exists,
            "integrity_status": res.status,
            "actual_size_bytes": res.actual_size_bytes,
            "actual_sha256": res.actual_sha256,
            "expected_sha256": res.expected_sha256,
            "message": res.message,
        })
    return summary
