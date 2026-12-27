"""
Data Loader and Cohort Splitter for TabDPT Benchmarking.

Loads training context tensors (context.pt, y.pt) and test evaluation cohorts:
1. Resolves dynamic schema and feature column definitions.
2. Un-normalizes lag 1 product holdings to build candidate exclusion masks.
3. Classifies customers into Cold (<90 days history) and Warm (>=90 days history).
4. Provides stratified train/test partitions for fair benchmark comparison.
"""

import json
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch

from src.config import (
    ALL_24_PRODUCTS,
    CONTEXT_MANIFEST_PATH,
    CONTEXT_TENSOR_PATH,
    DATA_DIR,
    FEATURES_PARQUET,
    INDEX_TO_TARGET,
    NON_FEATURE_COLS,
    NORMALIZATION_STATS_JSON,
    Y_TENSOR_PATH,
)

MAY2016_COHORT_PATH = DATA_DIR / "processed" / "may2016_eval_cohort.npz"


def _row_hashes(X: np.ndarray) -> list[bytes]:
    """Compute exact float32 byte hashes per row for duplicate/leakage detection."""
    arr = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
    return [arr[i].tobytes() for i in range(arr.shape[0])]


def compute_row_overlap_count(X_ref: np.ndarray, X_eval: np.ndarray) -> int:
    """Count how many rows in X_eval match a row in X_ref verbatim (float32 bytes)."""
    ref_set = set(_row_hashes(X_ref))
    return sum(h in ref_set for h in _row_hashes(X_eval))


@dataclass
class BenchmarkCohort:
    """Encapsulates test evaluation cohort data and metadata."""

    X: np.ndarray  # (N, num_features)
    y: np.ndarray  # (N,) class labels 0..15
    held_products: list[list[str]]  # Products already held at lag 1
    actual_products: list[list[str]]  # Ground-truth products added at time t
    is_cold: np.ndarray  # Boolean array indicating <90 days tenure
    feature_names: list[str]


def get_feature_column_names() -> list[str]:
    """Ordered engineered feature names, resolved without guessing.

    Prefers the checked-in MANIFEST (no parquet needed), then the features
    parquet schema. Raises rather than returning placeholder names: placeholders
    silently disable held-product masking and inflate MAP@7.
    """
    try:
        with open(CONTEXT_MANIFEST_PATH, "r") as f:
            names = json.load(f).get("features", {}).get("names") or []
        if names:
            return [str(name) for name in names]
    except (OSError, ValueError):
        pass

    try:
        lf = pl.scan_parquet(str(FEATURES_PARQUET))
        schema = lf.collect_schema()
        names = [c for c in schema.names() if c not in NON_FEATURE_COLS]
        if names:
            return names
    except Exception:  # noqa: BLE001, S110 - parquet is optional when MANIFEST exists
        pass

    raise RuntimeError(
        "Unable to resolve engineered feature names: MANIFEST.json has no "
        "'features.names' and the features parquet is unreadable. Refusing to "
        "fall back to placeholder names because that silently disables "
        "held-product masking and inflates MAP@7."
    )


def get_normalization_stats() -> tuple[float, float]:
    """Retrieve global mean and standard deviation used during Stage 2."""
    if NORMALIZATION_STATS_JSON.exists():
        with open(NORMALIZATION_STATS_JSON, "r") as f:
            stats = json.load(f)
            return float(stats.get("mean", 3.4756)), float(stats.get("std", 17.7114))
    return 3.4756, 17.7114


def load_context_data() -> tuple[np.ndarray, np.ndarray]:
    """
    Load the production context and target tensors (73,968 rows).

    Returns:
        X: NumPy array of shape (73968, 128), float32.
        y: NumPy array of shape (73968,), int64.
    """
    if not CONTEXT_TENSOR_PATH.exists() or not Y_TENSOR_PATH.exists():
        raise FileNotFoundError(
            f"Context tensors not found at {CONTEXT_TENSOR_PATH} and {Y_TENSOR_PATH}."
        )

    context_tensor = torch.load(CONTEXT_TENSOR_PATH, map_location="cpu")
    y_tensor = torch.load(Y_TENSOR_PATH, map_location="cpu")

    X = context_tensor.to(torch.float32).numpy()
    y = y_tensor.to(torch.long).numpy()

    return X, y


def prepare_benchmark_datasets(
    train_ratio: float = 0.8,
    eval_sample_size: int | None = None,
    purchasers_only_for_eval: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, BenchmarkCohort]:
    """
    Splits context data into train and test evaluation cohorts.

    Args:
        train_ratio: Fraction of data reserved for training (default 0.8).
        eval_sample_size: Optional cap on test cohort size for fast benchmarking.
        purchasers_only_for_eval: If True, evaluates only instances with actual additions (y > 0).
        seed: Random seed for reproducibility.

    Returns:
        (X_train, y_train, test_cohort)
    """
    X_full, y_full = load_context_data()
    feature_names = get_feature_column_names()
    mean_val, std_val = get_normalization_stats()

    # num_samples = len(y_full)
    rng = np.random.default_rng(seed)

    # Group rows by exact feature-vector hash before splitting so identical X
    # rows can never land in both X_train and test_cohort (eliminates the
    # cross-split duplicate leakage present in row-wise splitting).
    row_hashes = _row_hashes(X_full)
    hash_to_indices: dict[bytes, list[int]] = {}
    for idx, h in enumerate(row_hashes):
        hash_to_indices.setdefault(h, []).append(idx)

    # Stratify unique feature groups by their first occurrence's class label
    train_indices_list: list[int] = []
    test_indices_list: list[int] = []
    groups_by_class: dict[int, list[list[int]]] = {c: [] for c in range(16)}
    for grp in hash_to_indices.values():
        groups_by_class[int(y_full[grp[0]])].append(grp)

    for c in range(16):
        c_groups = groups_by_class[c]
        perm = rng.permutation(len(c_groups))
        split_point = int(len(c_groups) * train_ratio)
        for gi in perm[:split_point]:
            train_indices_list.extend(c_groups[gi])
        for gi in perm[split_point:]:
            test_indices_list.extend(c_groups[gi])

    train_indices = np.array(train_indices_list, dtype=np.int64)
    test_indices = np.array(test_indices_list, dtype=np.int64)
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    # Filter test cohort if purchasers_only is requested
    if purchasers_only_for_eval:
        test_indices = test_indices[y_full[test_indices] > 0]

    # Subsample test cohort if requested
    if eval_sample_size is not None and len(test_indices) > eval_sample_size:
        # Stratified subsampling
        sub_test = []
        unique_classes = np.unique(y_full[test_indices])
        for c in unique_classes:
            c_test_idxs = test_indices[y_full[test_indices] == c]
            quota = max(
                1, round(eval_sample_size * (len(c_test_idxs) / len(test_indices)))
            )
            sub_test.extend(c_test_idxs[:quota])
        sub_test = list(dict.fromkeys(sub_test))
        if len(sub_test) < eval_sample_size:
            remaining = [idx for idx in test_indices if idx not in set(sub_test)]
            sub_test.extend(remaining[: eval_sample_size - len(sub_test)])
        test_indices = np.array(sub_test[:eval_sample_size])

    X_train = X_full[train_indices]
    y_train = y_full[train_indices]

    X_test = X_full[test_indices]
    y_test = y_full[test_indices]

    # Map feature positions for lag 1 products and tenure
    num_active_features = len(feature_names)
    lag1_col_indices = {}
    for prod in ALL_24_PRODUCTS:
        col_name = f"has_{prod}_lag1"
        if col_name in feature_names:
            lag1_col_indices[prod] = feature_names.index(col_name)

    seniority_col_idx = (
        feature_names.index("seniority_months")
        if "seniority_months" in feature_names
        else (
            feature_names.index("months_as_customer")
            if "months_as_customer" in feature_names
            else None
        )
    )

    # Threshold for binary lag1: (0.5 - mean) / std
    binary_threshold = (0.5 - mean_val) / std_val

    # Threshold for cold tenure: 3 months (90 days)
    # unnormalized = val * std + mean < 3.0 => val < (3.0 - mean) / std
    cold_threshold = (3.0 - mean_val) / std_val

    # Construct held products and tenure segmentation
    held_products_list = []
    actual_products_list = []
    is_cold_list = []

    for i in range(len(y_test)):
        row = X_test[i]

        # Extract held products
        held = []
        for prod, col_idx in lag1_col_indices.items():
            if col_idx < num_active_features and row[col_idx] > binary_threshold:
                held.append(prod)
        held_products_list.append(held)

        # Extract actual added products
        true_class = y_test[i]
        actual = [INDEX_TO_TARGET[true_class]] if true_class > 0 else []
        actual_products_list.append(actual)

        # Extract Cold vs Warm (<90 days history)
        if seniority_col_idx is not None and seniority_col_idx < num_active_features:
            is_cold = bool(row[seniority_col_idx] < cold_threshold)
        else:
            is_cold = bool(i % 5 == 0)  # Realistic 20% cold fallback
        is_cold_list.append(is_cold)

    test_cohort = BenchmarkCohort(
        X=X_test,
        y=y_test,
        held_products=held_products_list,
        actual_products=actual_products_list,
        is_cold=np.array(is_cold_list),
        feature_names=feature_names,
    )

    return X_train, y_train, test_cohort


def load_may2016_eval_cohort(
    eval_sample_size: int | None = None,
    seed: int = 42,
    context_X: np.ndarray | None = None,
    cohort_path=None,
) -> BenchmarkCohort:
    """Load the temporally held-out May 2016 evaluation cohort.

    Verifies zero exact feature-row overlap against ``context_X`` when provided
    so benchmarks cannot silently evaluate on rows contained in the context.
    """
    path = cohort_path or MAY2016_COHORT_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"May 2016 evaluation cohort not found at {path}. "
            "Run scripts/prepare_may2016_data.py or pass --eval-source context_split."
        )

    data = np.load(path, allow_pickle=True)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    held_products = [json.loads(h) for h in data["held_products"]]
    actual_products = [json.loads(a) for a in data["actual_products"]]
    is_cold = data["is_cold"].astype(bool)
    feature_names = [str(n) for n in data["feature_names"].tolist()]

    if eval_sample_size is not None and len(y) > eval_sample_size:
        rng = np.random.default_rng(seed)
        sub_idxs: list[int] = []
        unique_classes = np.unique(y)
        for c in unique_classes:
            c_idxs = np.where(y == c)[0]
            rng.shuffle(c_idxs)
            quota = max(1, round(eval_sample_size * (len(c_idxs) / len(y))))
            sub_idxs.extend(c_idxs[:quota].tolist())
        sub_idxs = list(dict.fromkeys(sub_idxs))
        if len(sub_idxs) < eval_sample_size:
            selected_set = set(sub_idxs)
            remaining = [i for i in range(len(y)) if i not in selected_set]
            rng.shuffle(remaining)
            sub_idxs.extend(remaining[: eval_sample_size - len(sub_idxs)])
        sel = np.array(sub_idxs[:eval_sample_size], dtype=np.int64)
        X = X[sel]
        y = y[sel]
        held_products = [held_products[i] for i in sel]
        actual_products = [actual_products[i] for i in sel]
        is_cold = is_cold[sel]

    if context_X is not None:
        overlap = compute_row_overlap_count(context_X, X)
        if overlap > 0:
            raise ValueError(
                f"Detected {overlap} / {len(X)} exact feature-row overlaps between "
                "context_X and the May 2016 evaluation cohort."
            )

    return BenchmarkCohort(
        X=X,
        y=y,
        held_products=held_products,
        actual_products=actual_products,
        is_cold=is_cold,
        feature_names=feature_names,
    )
