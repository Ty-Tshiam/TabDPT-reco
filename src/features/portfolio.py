"""
Runtime Portfolio State for Next-Best-Action Serving.

Tracks products a customer acquires during a live session without ever mutating
the lag-1 feature vector or the stored ground truth.

Design:
1. ``acquired:{customer_id}`` is a Redis SET with a short TTL (1 hour).
2. The exclusion set used at inference is ``held_products | acquired_products``.
3. ``regrade_vector`` renormalises the 16-class softmax over
   ``{do_nothing} | unheld`` so the displayed distribution matches the emitted
   recommendation while ``do_nothing`` keeps its true mass.

The Odds-Ratio Calibration gate is invariant under this renormalisation
(``p_c / p_0`` is unchanged because the normaliser cancels), so the gate must
still be evaluated on the raw probabilities.
"""

import logging
from collections.abc import Iterable
from typing import Any

try:
    from src.config import (
        ACQUIRED_TTL_SECONDS,
        INDEX_TO_TARGET,
        KEY_CUSTOMER_ACQUIRED,
        get_redis_client,
    )
except ImportError:  # pragma: no cover - direct script execution
    from config import (
        ACQUIRED_TTL_SECONDS,
        INDEX_TO_TARGET,
        KEY_CUSTOMER_ACQUIRED,
        get_redis_client,
    )

logger = logging.getLogger("portfolio")

DO_NOTHING = "do_nothing"
NUM_CLASSES = 16


def _key(customer_id: str) -> str:
    """Builds the Redis key for a customer's runtime acquired products."""
    return KEY_CUSTOMER_ACQUIRED.format(customer_id=str(customer_id))


def get_acquired_products(customer_id: str, r_client: Any = None) -> set[str]:
    """Returns the products acquired during this session (empty on cache miss)."""
    client = r_client if r_client is not None else get_redis_client()
    try:
        return {str(p) for p in client.smembers(_key(customer_id))}
    except Exception as exc:  # noqa: BLE001 - serving must not fail on cache errors
        logger.warning("[Portfolio] Unable to read acquired set: %s", exc)
        return set()


def add_acquired_product(
    customer_id: str,
    product: str,
    r_client: Any = None,
    ttl_seconds: int | None = None,
) -> set[str]:
    """
    Records a just-claimed product in the runtime portfolio set.

    Never touches the feature vector or the ``held_products`` field of the
    feature-store hash, so the lag-1 ground truth stays intact.
    """
    client = r_client if r_client is not None else get_redis_client()
    if not product or product == DO_NOTHING:
        return get_acquired_products(customer_id, r_client=client)

    key = _key(customer_id)
    try:
        client.sadd(key, product)
        client.expire(
            key,
            ACQUIRED_TTL_SECONDS if ttl_seconds is None else int(ttl_seconds),
        )
    except Exception as exc:  # noqa: BLE001 - best-effort UI/serving mutation
        logger.warning("[Portfolio] Unable to record acquired product: %s", exc)
        return set()

    return get_acquired_products(customer_id, r_client=client)


def get_excluded_products(
    customer_id: str,
    held_products: Iterable[str] | None = None,
    r_client: Any = None,
) -> set[str]:
    """Union of lag-1 held products and runtime acquired products."""
    return set(held_products or set()) | get_acquired_products(
        customer_id, r_client=r_client
    )


def allowed_class_indices(excluded: Iterable[str]) -> list[int]:
    """Class indices (1..15) that are still recommendable."""
    excluded_set = set(excluded or set())
    return [
        idx
        for idx in range(1, NUM_CLASSES)
        if INDEX_TO_TARGET.get(idx) not in excluded_set
    ]


def _normalise_length(probs_16d: Iterable[float]) -> list[float]:
    probs = [float(p) for p in probs_16d][:NUM_CLASSES]
    if len(probs) < NUM_CLASSES:
        probs.extend([0.0] * (NUM_CLASSES - len(probs)))
    return probs


def regrade_vector(probs_16d: Iterable[float], excluded: Iterable[str]) -> list[float]:
    """
    Renormalises a 16-class softmax over ``{do_nothing} | unheld``.

    Excluded classes are zeroed; ``do_nothing`` (class 0) is always retained so
    the resulting vector is a proper distribution and the ORC ratio keeps its
    meaning.
    """
    probs = _normalise_length(probs_16d)
    allowed = {0} | set(allowed_class_indices(excluded))

    total = sum(probs[i] for i in allowed)
    if total <= 0.0:
        # Degenerate input: fall back to a clean do-nothing distribution.
        return [1.0] + [0.0] * (NUM_CLASSES - 1)

    return [(probs[i] / total) if i in allowed else 0.0 for i in range(NUM_CLASSES)]


def regrade_distribution(
    probs_16d: Iterable[float], excluded: Iterable[str]
) -> dict[str, float]:
    """Name-keyed regraded distribution (excluded products map to ``0.0``)."""
    vector = regrade_vector(probs_16d, excluded)
    return {
        INDEX_TO_TARGET.get(i, DO_NOTHING): float(vector[i]) for i in range(NUM_CLASSES)
    }


def raw_distribution(probs_16d: Iterable[float]) -> dict[str, float]:
    """Name-keyed raw softmax, kept for the parenthesised display values."""
    probs = _normalise_length(probs_16d)
    return {
        INDEX_TO_TARGET.get(i, DO_NOTHING): float(probs[i]) for i in range(NUM_CLASSES)
    }


def chart_share_rows(
    distribution: dict[str, float], top_n: int = 10
) -> list[tuple[str, float]]:
    """
    Rows for the "Share of allowed set" chart.

    Drops zeroed (held/acquired) classes, keeps ``do_nothing``, sorts descending
    by share and truncates to ``top_n``. Returns ``(product_key, percent)`` so
    the caller owns display labels.
    """
    rows = [
        (key, float(value) * 100.0)
        for key, value in distribution.items()
        if float(value) > 0.0
    ]
    rows.sort(key=lambda row: row[1], reverse=True)
    return rows[:top_n]
