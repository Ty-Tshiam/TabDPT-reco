"""Regression tests for ORC gate candidate alignment and the runtime portfolio mask.

Covers the bug where the gate was evaluated on the global argmax while the
emitted recommendation used the top *unheld* product, and the all-held edge
case that previously recommended an already-owned product back to the customer.
"""

import fakeredis
import numpy as np
import pytest

from src.config import INDEX_TO_TARGET, KEY_CUSTOMER_ACQUIRED, SELECTED_15_TARGETS
from src.features.portfolio import (
    add_acquired_product,
    chart_share_rows,
    get_acquired_products,
    regrade_distribution,
    regrade_vector,
)
from src.streaming.event_processor import process_customer_event


def _probs(values: dict[int, float]) -> np.ndarray:
    """Builds a 16-class probability vector from {class_index: probability}."""
    probs = np.zeros(16, dtype=np.float32)
    for idx, value in values.items():
        probs[idx] = value
    return probs


class FakeGatekeeper:
    """Stand-in for the Stage 1 LightGBM binary propensity model."""

    def __init__(self, p_buy: float):
        self.p_buy = p_buy

    def predict_proba(self, _x):
        return np.array([[1.0 - self.p_buy, self.p_buy]], dtype=np.float32)


class FakeTabDPT:
    """Stand-in for the Stage 2 TabDPT engine returning fixed probabilities."""

    def __init__(self, probs: np.ndarray):
        self.probs = probs

    def predict_proba(self, _x):
        return self.probs.reshape(1, 16)


def _run(
    probs: dict[int, float],
    p_buy: float = 0.5,
    action: str = "salary_deposit",
    held: tuple = (),
    acquired: tuple = (),
):
    return process_customer_event(
        features_native=np.zeros((1, 1, 81), dtype=np.float32),
        action=action,
        lgbm_model=FakeGatekeeper(p_buy),
        tabdpt_model=FakeTabDPT(_probs(probs)),
        held_products=list(held),
        acquired_products=list(acquired),
    )


# Class 1 (current_account) dominates at 70% but is already held.
HELD_DOMINANT = {0: 0.20, 1: 0.70, 2: 0.05, 3: 0.03, 4: 0.02}


def test_gate_candidate_is_top_unheld_not_global_argmax():
    """The 70% held product must not carry the gate for the 5% unheld product."""
    result = _run(HELD_DOMINANT, p_buy=0.5, held=[INDEX_TO_TARGET[1]])

    assert INDEX_TO_TARGET[1] not in result["top_7_products"]
    assert result["top_7_products"][0] == INDEX_TO_TARGET[2]
    assert result["odds_ratio"] == pytest.approx(0.05 / 0.20, rel=1e-5)
    assert result["odds_ratio"] <= 1.8  # THETA_CLEAN
    assert result["prediction"] == 0
    assert result["predicted_product"] == "do_nothing"
    assert result["regime"] == "stage2_gate1c_hold"


def test_acquired_products_are_excluded_like_held_products():
    """A product claimed this session is masked without mutating ground truth."""
    result = _run(HELD_DOMINANT, p_buy=0.5, acquired=[INDEX_TO_TARGET[1]])

    assert INDEX_TO_TARGET[1] not in result["top_7_products"]
    assert result["top_7_products"][0] == INDEX_TO_TARGET[2]
    assert result["regime"] == "stage2_gate1c_hold"


def test_all_held_returns_clean_hold():
    """No recommendable product -> hold instead of pitching an owned product."""
    result = _run({0: 0.5, 1: 0.5}, p_buy=0.9, held=SELECTED_15_TARGETS)

    assert result["regime"] == "stage2_all_held_hold"
    assert result["prediction"] == 0
    assert result["predicted_product"] == "do_nothing"
    assert result["top_7_products"] == []
    assert result["top_7_indices"] == []


def test_live_push_when_unheld_odds_clear_the_gate():
    result = _run(
        {0: 0.01, 1: 0.01, 2: 0.80, 3: 0.10, 4: 0.08},
        p_buy=0.9,
        action="salary_deposit",
    )

    assert result["top_7_products"][0] == INDEX_TO_TARGET[2]
    assert result["prediction"] == 2
    assert result["is_active_trigger"] is True
    assert result["regime"] == "candidate_c_live_push"


def test_regrade_is_a_distribution_over_do_nothing_and_unheld():
    raw = _probs(HELD_DOMINANT)
    regraded = regrade_vector(raw, [INDEX_TO_TARGET[1]])

    # Z = 0.20 (do_nothing) + 0.05 + 0.03 + 0.02 = 0.30
    assert sum(regraded) == pytest.approx(1.0)
    assert regraded[1] == 0.0
    assert regraded[0] == pytest.approx(0.20 / 0.30, rel=1e-5)
    assert regraded[2] == pytest.approx(0.05 / 0.30, rel=1e-5)


def test_returned_distributions_are_aligned_and_raw():
    result = _run(HELD_DOMINANT, p_buy=0.5, held=[INDEX_TO_TARGET[1]])

    assert sum(result["probs_16d"]) == pytest.approx(1.0)
    assert sum(result["probs_raw"]) == pytest.approx(1.0)
    assert result["probs_raw"][1] == pytest.approx(0.70, rel=1e-5)
    assert result["probs_16d"][1] == 0.0


def test_chart_rows_keep_do_nothing_and_drop_excluded():
    dist = regrade_distribution(_probs(HELD_DOMINANT), [INDEX_TO_TARGET[1]])
    rows = chart_share_rows(dist)
    keys = [key for key, _ in rows]

    assert "do_nothing" in keys
    assert INDEX_TO_TARGET[1] not in keys
    assert sum(pct for _, pct in rows) == pytest.approx(100.0, rel=1e-5)

    percentages = [pct for _, pct in rows]
    assert percentages == sorted(percentages, reverse=True)

    payroll_pct = dict(rows)[INDEX_TO_TARGET[2]]
    assert payroll_pct == pytest.approx(0.05 / 0.30 * 100, rel=1e-5)


def test_chart_rows_respect_top_n():
    dist = {f"product_{i}": 0.01 for i in range(20)}
    dist["do_nothing"] = 0.5
    rows = chart_share_rows(dist, top_n=5)

    assert len(rows) == 5
    assert rows[0][0] == "do_nothing"


def test_chart_rows_handle_empty_distribution():
    assert chart_share_rows({}) == []
    assert chart_share_rows({"do_nothing": 0.0}) == []


def test_acquired_set_persists_with_ttl():
    client = fakeredis.FakeRedis(server=fakeredis.FakeServer(), decode_responses=True)

    assert get_acquired_products("c1", r_client=client) == set()

    stored = add_acquired_product("c1", "credit_card", r_client=client)
    assert stored == {"credit_card"}
    assert 0 < client.ttl(KEY_CUSTOMER_ACQUIRED.format(customer_id="c1")) <= 3600

    # do_nothing is never a portfolio acquisition
    add_acquired_product("c1", "do_nothing", r_client=client)
    assert get_acquired_products("c1", r_client=client) == {"credit_card"}
