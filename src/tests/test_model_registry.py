"""Unit tests for src/mlops/model_registry.py."""

from pathlib import Path

from src.mlops.model_registry import (
    DEFAULT_MODEL_REGISTRY,
    ModelMetadata,
    compute_file_sha256,
    verify_checkpoint,
)


def test_missing_checkpoint_detected(tmp_path: Path):
    meta = ModelMetadata(
        name="Test Model",
        architecture="TestNet",
        version="v0.1",
        relative_path="models/missing.pth",
        expected_sha256="0" * 64,
        expected_size_bytes=10,
    )
    res = verify_checkpoint(meta, root_dir=tmp_path)
    assert res.exists is False
    assert res.status == "MISSING"


def test_sha256_match_and_mismatch(tmp_path: Path):
    ckpt = tmp_path / "models" / "dummy.pth"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"neurovision-test-checkpoint")
    real_sha = compute_file_sha256(ckpt)
    real_size = ckpt.stat().st_size

    meta_ok = ModelMetadata(
        name="Dummy",
        architecture="TestNet",
        version="v0.1",
        relative_path="models/dummy.pth",
        expected_sha256=real_sha,
        expected_size_bytes=real_size,
    )
    assert verify_checkpoint(meta_ok, root_dir=tmp_path).status == "OK"

    meta_bad_sha = ModelMetadata(
        name="Dummy",
        architecture="TestNet",
        version="v0.1",
        relative_path="models/dummy.pth",
        expected_sha256="f" * 64,
        expected_size_bytes=real_size,
    )
    assert verify_checkpoint(meta_bad_sha, root_dir=tmp_path).status == "CHECKSUM_MISMATCH"

    meta_bad_size = ModelMetadata(
        name="Dummy",
        architecture="TestNet",
        version="v0.1",
        relative_path="models/dummy.pth",
        expected_sha256=real_sha,
        expected_size_bytes=real_size + 5,
    )
    assert verify_checkpoint(meta_bad_size, root_dir=tmp_path).status == "SIZE_MISMATCH"


def test_real_v1_checkpoints_verify_ok():
    for key, meta in DEFAULT_MODEL_REGISTRY.items():
        res = verify_checkpoint(meta)
        assert res.status == "OK", f"{key} failed verification: {res.message}"
