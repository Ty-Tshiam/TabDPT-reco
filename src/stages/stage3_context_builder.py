"""
Stage 3: Production TabDPT Context Tensor Builder.

Samples a strictly uniform context (``samples_per_class`` rows for each of the
16 target classes) from the Stage-2 normalized dataset, clips and zero-pads the
features to 128 dimensions, and writes:

- ``data/tensors/context.pt`` (bfloat16, shape ``(16 * samples_per_class, 128)``)
- ``data/tensors/y.pt``       (int64, shape ``(16 * samples_per_class,)``)
- ``data/tensors/MANIFEST.json`` with hashes, counts, seed, and source metadata.

The manifest records both file hashes and container-independent ``content_sha256``
digests (raw array values), because ``torch.save`` output is not byte-stable
across torch versions. Reproducibility is defined by the content digests.

The production artifact is ``16 x 4,623 = 73,968`` rows (seed 42). This module is
the canonical replacement for the ad-hoc helper in
``scripts/build_and_benchmark_scaled_context.py``.

The temporally stratified ablation lives in ``stage3_stratified_ablation.py`` and
writes ``context_stratified.pt`` / ``y_stratified.pt``. It never overwrites the
production artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import torch

from src.config import (
    CONTEXT_TENSOR_PATH,
    NON_FEATURE_COLS,
    NORMALIZED_DATASET_PARQUET,
    PROJECT_ROOT,
    TENSORS_DIR,
    Y_TENSOR_PATH,
)

DEFAULT_SAMPLES_PER_CLASS = 4623
NUM_CLASSES = 16
TARGET_DIMENSION = 128
MANIFEST_NAME = "MANIFEST.json"


def _sha256(path: Path) -> str:
    """Return the SHA256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_digest(array: np.ndarray, dtype: str) -> str:
    """Return a SHA256 over the raw array values, independent of the file container.

    ``torch.save`` output is not byte-stable across torch versions, so the
    manifest records this value as the reproducibility check.
    """
    contiguous = np.ascontiguousarray(array, dtype=np.dtype(dtype))
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def _context_content_digest(matrix: np.ndarray) -> str:
    """Digest the stored bfloat16 context values, widened losslessly to float32."""
    quantized = torch.tensor(matrix, dtype=torch.bfloat16).float().numpy()
    return _array_digest(quantized, "float32")


def _git_commit() -> str | None:
    """Return the current git commit, or None when git is unavailable."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # noqa: BLE001
        return None


def _feature_columns(schema_names: list[str]) -> list[str]:
    """Return ordered feature columns, excluding identifiers and labels."""
    return [
        name
        for name in schema_names
        if name not in NON_FEATURE_COLS and name != "added_products"
    ]


def sample_uniform_context(
    input_path: Path | str,
    samples_per_class: int = DEFAULT_SAMPLES_PER_CLASS,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Sample a strictly uniform context from the normalized dataset.

    Returns:
        ``(X, y, feature_columns)`` where ``X`` has shape
        ``(16 * samples_per_class, 128)`` and ``y`` has shape
        ``(16 * samples_per_class,)``.
    """
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(
            f"Normalized dataset not found at {input_path}. Run Stage 2 first."
        )
    if samples_per_class <= 0:
        raise ValueError("samples_per_class must be a positive integer.")

    frame = pl.scan_parquet(str(input_path))
    feature_columns = _feature_columns(frame.collect_schema().names())
    if not feature_columns:
        raise ValueError(f"No feature columns discovered in {input_path}.")
    if len(feature_columns) > TARGET_DIMENSION:
        raise ValueError(
            f"Dataset has {len(feature_columns)} features, which exceeds "
            f"the TabDPT width of {TARGET_DIMENSION}."
        )

    sampled_frames = []
    for class_id in range(NUM_CLASSES):
        class_frame = frame.filter(pl.col("target_class") == class_id).collect()
        available = class_frame.height
        if available < samples_per_class:
            raise ValueError(
                f"Class {class_id} has only {available} rows, but "
                f"{samples_per_class} were requested. Lower --samples-per-class."
            )
        sampled_frames.append(class_frame.sample(n=samples_per_class, seed=seed))

    sampled = pl.concat(sampled_frames)
    matrix = sampled.select(feature_columns).to_numpy()
    matrix = np.clip(matrix, -10.0, 10.0)

    padding = np.zeros(
        (matrix.shape[0], TARGET_DIMENSION - matrix.shape[1]), dtype=np.float32
    )
    matrix = np.hstack([matrix, padding])

    targets = sampled["target_class"].to_numpy().astype(np.int64)
    permutation = np.random.default_rng(seed).permutation(len(targets))

    return matrix[permutation], targets[permutation], feature_columns


def _validate_arrays(
    matrix: np.ndarray, targets: np.ndarray, samples_per_class: int
) -> None:
    """Fail fast if the sampled context is not strictly uniform."""
    expected_rows = NUM_CLASSES * samples_per_class
    if matrix.shape != (expected_rows, TARGET_DIMENSION):
        raise ValueError(
            f"Unexpected context shape {matrix.shape}; expected "
            f"({expected_rows}, {TARGET_DIMENSION})."
        )
    if targets.shape != (expected_rows,):
        raise ValueError(
            f"Unexpected target shape {targets.shape}; expected ({expected_rows},)."
        )
    counts = np.bincount(targets, minlength=NUM_CLASSES).tolist()
    if counts != [samples_per_class] * NUM_CLASSES:
        raise ValueError(
            f"Context is not uniform across the 16 classes: {counts}. "
            f"Expected {[samples_per_class] * NUM_CLASSES}."
        )


def _build_manifest(
    context_path: Path,
    targets_path: Path,
    matrix: np.ndarray,
    targets: np.ndarray,
    feature_columns: list[str],
    samples_per_class: int,
    seed: int,
    input_path: Path,
    command: str,
    mode: str,
) -> dict:
    """Assemble the artifact manifest."""
    source_hash = _sha256(input_path) if input_path.exists() else None
    counts = np.bincount(targets, minlength=NUM_CLASSES).tolist()
    return {
        "artifact": "production_context",
        "mode": mode,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "command": command,
        "source": {
            "path": str(input_path),
            "sha256": source_hash,
        },
        "sampling": {
            "method": "uniform_per_class",
            "samples_per_class": samples_per_class,
            "seed": seed,
            "num_classes": NUM_CLASSES,
        },
        "features": {
            "count": len(feature_columns),
            "padded_to": TARGET_DIMENSION,
            "clip": [-10.0, 10.0],
            "names": feature_columns,
        },
        "context": {
            "path": context_path.name,
            "shape": list(matrix.shape),
            "dtype": "bfloat16",
            "sha256": _sha256(context_path),
            "content_sha256": _context_content_digest(matrix),
        },
        "targets": {
            "path": targets_path.name,
            "shape": list(targets.shape),
            "dtype": "int64",
            "sha256": _sha256(targets_path),
            "content_sha256": _array_digest(targets, "int64"),
            "per_class_counts": counts,
        },
    }


def _write_manifest(output_dir: Path, manifest: dict, force: bool) -> Path:
    manifest_path = output_dir / MANIFEST_NAME
    if manifest_path.exists() and not force:
        raise FileExistsError(
            f"Manifest already exists at {manifest_path}. Use --force to overwrite."
        )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def write_context_artifacts(
    output_dir: Path | str,
    matrix: np.ndarray,
    targets: np.ndarray,
    feature_columns: list[str],
    samples_per_class: int,
    seed: int,
    input_path: Path | str,
    force: bool = False,
    command: str | None = None,
) -> dict:
    """Persist context.pt, y.pt, and MANIFEST.json into ``output_dir``."""
    output_dir = Path(output_dir)
    input_path = Path(input_path)
    context_path = output_dir / CONTEXT_TENSOR_PATH.name
    targets_path = output_dir / Y_TENSOR_PATH.name

    if not force and (context_path.exists() or targets_path.exists()):
        raise FileExistsError(
            f"Context artifacts already exist in {output_dir}. Use --force to overwrite."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(torch.tensor(matrix, dtype=torch.bfloat16), context_path)
    torch.save(torch.tensor(targets, dtype=torch.long), targets_path)

    manifest = _build_manifest(
        context_path=context_path,
        targets_path=targets_path,
        matrix=matrix,
        targets=targets,
        feature_columns=feature_columns,
        samples_per_class=samples_per_class,
        seed=seed,
        input_path=input_path,
        command=command or " ".join(sys.argv),
        mode="build",
    )
    _write_manifest(output_dir, manifest, force=force)
    return manifest


def _load_existing(
    output_dir: Path, samples_per_class: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load and validate an existing production context artifact."""
    context_path = output_dir / CONTEXT_TENSOR_PATH.name
    targets_path = output_dir / Y_TENSOR_PATH.name
    if not context_path.exists() or not targets_path.exists():
        raise FileNotFoundError(
            f"Expected both {context_path} and {targets_path} to exist."
        )

    matrix = torch.load(context_path, map_location="cpu")
    targets = torch.load(targets_path, map_location="cpu")
    expected_rows = NUM_CLASSES * samples_per_class
    if tuple(matrix.shape) != (expected_rows, TARGET_DIMENSION):
        raise ValueError(
            f"Existing context has shape {tuple(matrix.shape)}, but the requested "
            f"configuration expects ({expected_rows}, {TARGET_DIMENSION}). "
            f"Use --force to rebuild."
        )
    counts = torch.bincount(targets.long(), minlength=NUM_CLASSES).tolist()
    if counts != [samples_per_class] * NUM_CLASSES:
        raise ValueError(
            f"Existing context is not uniform at {samples_per_class}/class: {counts}. "
            f"Use --force to rebuild."
        )
    return matrix, targets


def build_context_tensor(
    samples_per_class: int = DEFAULT_SAMPLES_PER_CLASS,
    seed: int = 42,
    input_path: Path | str = NORMALIZED_DATASET_PARQUET,
    output_dir: Path | str = TENSORS_DIR,
    force: bool = False,
    command: str | None = None,
) -> dict:
    """Build (or validate) the production context artifacts.

    When valid artifacts already exist and ``force`` is False, the existing files
    are left untouched and only a missing manifest is written.
    """
    output_dir = Path(output_dir)
    input_path = Path(input_path)

    if not force:
        context_path = output_dir / CONTEXT_TENSOR_PATH.name
        targets_path = output_dir / Y_TENSOR_PATH.name
        if context_path.exists() and targets_path.exists():
            _load_existing(output_dir, samples_per_class)
            print(
                f"[Stage 3] Existing artifacts in {output_dir} are valid "
                f"({NUM_CLASSES} x {samples_per_class} = "
                f"{NUM_CLASSES * samples_per_class} rows)."
            )
            manifest_path = output_dir / MANIFEST_NAME
            if not manifest_path.exists():
                return write_manifest_for_existing(
                    output_dir=output_dir,
                    input_path=input_path,
                    samples_per_class=samples_per_class,
                    seed=seed,
                    force=False,
                )
            print(
                "[Stage 3] Manifest already present; nothing to do. Use --force to rebuild."
            )
            return json.loads(manifest_path.read_text(encoding="utf-8"))

    print(
        f"[Stage 3] Sampling {samples_per_class} rows per class from {input_path} "
        f"(seed={seed})..."
    )
    started = time.time()
    matrix, targets, feature_columns = sample_uniform_context(
        input_path=input_path,
        samples_per_class=samples_per_class,
        seed=seed,
    )
    _validate_arrays(matrix, targets, samples_per_class)
    print(
        f"[Stage 3] Sampled {matrix.shape[0]:,} rows x {matrix.shape[1]} features "
        f"in {time.time() - started:.1f}s."
    )

    manifest = write_context_artifacts(
        output_dir=output_dir,
        matrix=matrix,
        targets=targets,
        feature_columns=feature_columns,
        samples_per_class=samples_per_class,
        seed=seed,
        input_path=input_path,
        force=force,
        command=command,
    )
    print(
        f"[Stage 3] Wrote {output_dir / CONTEXT_TENSOR_PATH.name}, "
        f"{output_dir / Y_TENSOR_PATH.name}, and {output_dir / MANIFEST_NAME}."
    )
    return manifest


def write_manifest_for_existing(
    output_dir: Path | str = TENSORS_DIR,
    input_path: Path | str = NORMALIZED_DATASET_PARQUET,
    samples_per_class: int = DEFAULT_SAMPLES_PER_CLASS,
    seed: int = 42,
    force: bool = False,
) -> dict:
    """Write a manifest for existing context artifacts without resampling."""
    output_dir = Path(output_dir)
    input_path = Path(input_path)
    matrix, targets = _load_existing(output_dir, samples_per_class)

    feature_columns: list[str] = []
    if input_path.exists():
        feature_columns = _feature_columns(
            pl.scan_parquet(str(input_path)).collect_schema().names()
        )

    manifest = _build_manifest(
        context_path=output_dir / CONTEXT_TENSOR_PATH.name,
        targets_path=output_dir / Y_TENSOR_PATH.name,
        matrix=matrix.float().numpy(),
        targets=targets.numpy(),
        feature_columns=feature_columns,
        samples_per_class=samples_per_class,
        seed=seed,
        input_path=input_path,
        command=(
            f"python scripts/build_context_tensor.py "
            f"--samples-per-class {samples_per_class} --seed {seed}"
        ),
        mode="manifest-only",
    )
    manifest_path = _write_manifest(output_dir, manifest, force=force)
    print(f"[Stage 3] Wrote manifest for existing artifacts to {manifest_path}.")
    return manifest


def run_stage3(force: bool = False) -> dict:
    """Execute Stage 3 end-to-end (production 73,968-row uniform context).

    Args:
        force: Rebuild the tensors even if valid artifacts already exist.
    """
    print("=" * 70)
    print("  STAGE 3: PRODUCTION CONTEXT TENSOR (16 x 4,623 = 73,968 rows)")
    print("=" * 70)
    return build_context_tensor(force=force)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the canonical production TabDPT context tensor.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=DEFAULT_SAMPLES_PER_CLASS,
        help="Rows sampled for each of the 16 target classes.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    parser.add_argument(
        "--input",
        type=Path,
        default=NORMALIZED_DATASET_PARQUET,
        help="Normalized Stage-2 Parquet dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=TENSORS_DIR,
        help="Directory for context.pt, y.pt, and MANIFEST.json.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing artifacts and manifest.",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Record metadata for existing artifacts without resampling.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.manifest_only:
        write_manifest_for_existing(
            output_dir=args.output_dir,
            input_path=args.input,
            samples_per_class=args.samples_per_class,
            seed=args.seed,
            force=args.force,
        )
        return 0

    build_context_tensor(
        samples_per_class=args.samples_per_class,
        seed=args.seed,
        input_path=args.input,
        output_dir=args.output_dir,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
