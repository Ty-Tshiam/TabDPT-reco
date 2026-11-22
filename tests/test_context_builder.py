"""Tests for the canonical production context builder."""

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from src.stages.stage3_context_builder import (
    DEFAULT_SAMPLES_PER_CLASS,
    MANIFEST_NAME,
    build_context_tensor,
    write_context_artifacts,
    write_manifest_for_existing,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRODUCTION_MANIFEST = PROJECT_ROOT / "data" / "tensors" / MANIFEST_NAME


def _write_synthetic_dataset(path: Path, rows_per_class: int = 4) -> None:
    rows = rows_per_class * 16
    frame = pl.DataFrame(
        {
            "customer_id": [f"c{i}" for i in range(rows)],
            "snapshot_date": [date(2016, 1, 28)] * rows,
            "target_class": [c for c in range(16) for _ in range(rows_per_class)],
            "feat_a": np.linspace(-1000.0, 1000.0, rows),
            "feat_b": np.linspace(-1.0, 1.0, rows),
            "feat_c": np.arange(rows, dtype=np.float64),
            "feat_d": np.ones(rows, dtype=np.float64),
            "feat_e": np.zeros(rows, dtype=np.float64),
        }
    )
    frame.write_parquet(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _array_digest(array, dtype: str) -> str:
    """Match the container-independent digest recorded in the manifest."""
    contiguous = np.ascontiguousarray(array, dtype=np.dtype(dtype))
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def test_builds_uniform_padded_context(tmp_path):
    dataset = tmp_path / "normalized.parquet"
    output_dir = tmp_path / "tensors"
    _write_synthetic_dataset(dataset, rows_per_class=4)

    manifest = build_context_tensor(
        samples_per_class=4,
        seed=42,
        input_path=dataset,
        output_dir=output_dir,
    )

    context = torch.load(output_dir / "context.pt", map_location="cpu")
    targets = torch.load(output_dir / "y.pt", map_location="cpu")

    assert tuple(context.shape) == (64, 128)
    assert context.dtype == torch.bfloat16
    assert tuple(targets.shape) == (64,)
    assert torch.bincount(targets.long(), minlength=16).tolist() == [4] * 16

    # Features are clipped to [-10, 10] and padded with zeros to 128 columns.
    context_float = context.float()
    assert float(context_float[:, :5].max()) <= 10.0
    assert float(context_float[:, :5].min()) >= -10.0
    assert torch.count_nonzero(context_float[:, 5:]) == 0

    assert manifest["sampling"]["samples_per_class"] == 4
    assert manifest["features"]["count"] == 5
    assert manifest["features"]["padded_to"] == 128
    assert manifest["targets"]["per_class_counts"] == [4] * 16
    assert manifest["context"]["sha256"] == _sha256(output_dir / "context.pt")
    assert manifest["targets"]["sha256"] == _sha256(output_dir / "y.pt")
    assert manifest["context"]["content_sha256"] == _array_digest(
        context.float().numpy(), "float32"
    )
    assert manifest["targets"]["content_sha256"] == _array_digest(
        targets.numpy(), "int64"
    )

    stored = json.loads((output_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert stored["context"]["shape"] == [64, 128]


def test_existing_valid_artifact_is_not_overwritten(tmp_path):
    dataset = tmp_path / "normalized.parquet"
    output_dir = tmp_path / "tensors"
    _write_synthetic_dataset(dataset, rows_per_class=4)

    build_context_tensor(
        samples_per_class=4, seed=42, input_path=dataset, output_dir=output_dir
    )
    original_hash = _sha256(output_dir / "context.pt")

    # A second run validates and skips rather than resampling.
    build_context_tensor(
        samples_per_class=4, seed=42, input_path=dataset, output_dir=output_dir
    )
    assert _sha256(output_dir / "context.pt") == original_hash

    # Requesting a different shape against the existing artifact fails loudly.
    with pytest.raises(ValueError, match="Use --force to rebuild"):
        build_context_tensor(
            samples_per_class=5, seed=42, input_path=dataset, output_dir=output_dir
        )


def test_write_artifacts_refuses_overwrite_without_force(tmp_path):
    dataset = tmp_path / "normalized.parquet"
    output_dir = tmp_path / "tensors"
    _write_synthetic_dataset(dataset, rows_per_class=4)
    build_context_tensor(
        samples_per_class=4, seed=42, input_path=dataset, output_dir=output_dir
    )

    context = torch.load(output_dir / "context.pt", map_location="cpu").float().numpy()
    targets = torch.load(output_dir / "y.pt", map_location="cpu").numpy()

    with pytest.raises(FileExistsError, match="already exist"):
        write_context_artifacts(
            output_dir=output_dir,
            matrix=context,
            targets=targets,
            feature_columns=[f"feat_{c}" for c in "abcde"],
            samples_per_class=4,
            seed=42,
            input_path=dataset,
            force=False,
        )


def test_insufficient_class_rows_fail(tmp_path):
    dataset = tmp_path / "normalized.parquet"
    _write_synthetic_dataset(dataset, rows_per_class=3)

    with pytest.raises(ValueError, match="only 3 rows"):
        build_context_tensor(
            samples_per_class=4,
            seed=42,
            input_path=dataset,
            output_dir=tmp_path / "tensors",
        )


def test_manifest_only_records_existing_artifact(tmp_path):
    dataset = tmp_path / "normalized.parquet"
    output_dir = tmp_path / "tensors"
    _write_synthetic_dataset(dataset, rows_per_class=4)
    build_context_tensor(
        samples_per_class=4, seed=42, input_path=dataset, output_dir=output_dir
    )

    (output_dir / MANIFEST_NAME).unlink()
    manifest = write_manifest_for_existing(
        output_dir=output_dir,
        input_path=dataset,
        samples_per_class=4,
        seed=42,
    )

    assert manifest["mode"] == "manifest-only"
    assert manifest["targets"]["per_class_counts"] == [4] * 16
    assert (output_dir / MANIFEST_NAME).exists()


@pytest.mark.skipif(
    not PRODUCTION_MANIFEST.exists(), reason="production manifest not generated yet"
)
def test_production_manifest_matches_artifact():
    manifest = json.loads(PRODUCTION_MANIFEST.read_text(encoding="utf-8"))
    tensors_dir = PRODUCTION_MANIFEST.parent

    assert manifest["sampling"]["samples_per_class"] == DEFAULT_SAMPLES_PER_CLASS
    assert manifest["context"]["shape"] == [73968, 128]
    assert manifest["targets"]["per_class_counts"] == [DEFAULT_SAMPLES_PER_CLASS] * 16
    assert manifest["context"]["sha256"] == _sha256(tensors_dir / "context.pt")
    assert manifest["targets"]["sha256"] == _sha256(tensors_dir / "y.pt")

    # The content digests are what define reproducibility across torch versions.
    context = torch.load(tensors_dir / "context.pt", map_location="cpu")
    targets = torch.load(tensors_dir / "y.pt", map_location="cpu")
    assert manifest["context"]["content_sha256"] == _array_digest(
        context.float().numpy(), "float32"
    )
    assert manifest["targets"]["content_sha256"] == _array_digest(
        targets.numpy(), "int64"
    )
