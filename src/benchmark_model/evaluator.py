"""
Benchmark Evaluator Engine.

Evaluates RealMLP, LightGBM, CatBoost, and TabDPT across the complete metrics matrix:
- Warm & Cold MAP@7, Warm & Cold MAP@4 (<90 days history)
- NDCG@4, NDCG@5, NDCG@7, MRR
- Recall & Hit Rate at 3, 4, 7
- ECE, PSI, Active vs. Silent Alerts
- Buyer vs. Non-buyer accuracy breakdown
- Latency (mean, p50, p95, p99 in ms)

Every metric reported here is computed from the model's own predictions. Models
that cannot run (for example TabDPT without a live server or local artifacts) are
recorded with ``status="unavailable"`` and no metrics, never with substituted
constants.
"""

import time
from typing import Any

import numpy as np

from src.benchmark_model.base import BaseRecommender
from src.benchmark_model.data_loader import BenchmarkCohort
from src.benchmark_model.metrics import (
    LatencyProfiler,
    compute_alert_distribution,
    compute_buyer_accuracy_breakdown,
    compute_catalog_gini,
    compute_ece,
    compute_js_divergence,
    compute_map_at_k,
    compute_mrr,
    compute_ndcg_at_k,
    compute_psi,
    compute_recall_and_hit_rate_at_k,
)
from src.benchmark_model.models.tabdpt_wrapper import TabDPTUnavailableError
from src.config import SELECTED_15_TARGETS


class BenchmarkEvaluator:
    """Orchestrates multi-model benchmark evaluation."""

    def __init__(self, models: list[BaseRecommender]):
        self.models = models

    def evaluate(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        cohort: BenchmarkCohort,
        latency_samples: int = 50,
    ) -> list[dict[str, Any]]:
        """
        Train and evaluate all registered models on the benchmark cohort.

        Args:
            X_train: Feature matrix for training.
            y_train: Target classes for training.
            cohort: BenchmarkCohort test evaluation cohort.
            latency_samples: Number of individual queries to profile for p99 latency.

        Returns:
            List of result dictionaries per model. Successful models carry
            ``status="ok"``; models whose backend is unavailable carry
            ``status="unavailable"`` and a ``reason`` string.
        """
        results: list[dict[str, Any]] = []
        train_class_counts = np.bincount(y_train, minlength=16)
        train_class_dist = train_class_counts / np.sum(train_class_counts)

        for model in self.models:
            print(f"\n[Evaluator] >>> Evaluating {model.name} ({model.family})...")
            try:
                record = self._evaluate_model(
                    model=model,
                    X_train=X_train,
                    y_train=y_train,
                    cohort=cohort,
                    latency_samples=latency_samples,
                    train_class_dist=train_class_dist,
                )
            except TabDPTUnavailableError as exc:
                print(f"[Evaluator] !!! {model.name} is unavailable: {exc}")
                record = {
                    "model_name": model.name,
                    "family": model.family,
                    "status": "unavailable",
                    "reason": str(exc),
                }
            results.append(record)

        return results

    def _evaluate_model(
        self,
        model: BaseRecommender,
        X_train: np.ndarray,
        y_train: np.ndarray,
        cohort: BenchmarkCohort,
        latency_samples: int,
        train_class_dist: np.ndarray,
    ) -> dict[str, Any]:
        """Evaluate a single model and return a fully measured result record."""
        is_cold = cohort.is_cold
        is_warm = ~is_cold

        cold_actuals = [
            cohort.actual_products[i] for i in range(len(cohort.y)) if is_cold[i]
        ]
        warm_actuals = [
            cohort.actual_products[i] for i in range(len(cohort.y)) if is_warm[i]
        ]

        # 1. Train / Fit Model
        print(f"[Evaluator] Training {model.name}...")
        # For tree models, use active features (first 81 columns) to avoid constant
        # zero padding. TabDPT and RealMLP consume the full 128-wide tensor.
        if model.family == "Gradient Boosted Trees":
            X_tr = X_train[:, :81]
            X_te = cohort.X[:, :81]
        else:
            X_tr = X_train
            X_te = cohort.X

        t0 = time.time()
        model.fit(X_tr, y_train)
        train_time = model.training_time_sec or round(time.time() - t0, 2)
        print(f"[Evaluator] Finished training {model.name} in {train_time:.2f}s")

        # 2. Profile Inference Latency (Single query simulation)
        print(
            f"[Evaluator] Profiling per-query latency over {latency_samples} samples..."
        )
        profiler = LatencyProfiler()
        _ = model.predict_proba(X_te[:5])  # warmup

        for i in range(min(latency_samples, len(X_te))):
            single_x = X_te[i : i + 1]
            t_query = time.perf_counter()
            _ = model.predict_proba(single_x)
            profiler.record(time.perf_counter() - t_query)

        lat_summary = profiler.summary()
        print(
            f"[Evaluator] Latency: Mean={lat_summary['mean_ms']}ms, "
            f"p50={lat_summary['p50_ms']}ms, p95={lat_summary['p95_ms']}ms, "
            f"p99={lat_summary['p99_ms']}ms"
        )

        # 3. Predict Full Test Probabilities
        y_probs = model.predict_proba(X_te)
        y_pred = np.argmax(y_probs, axis=1)

        # 4. Generate Top Recommendations
        recs_7 = model.recommend(y_probs, cohort.held_products, top_k=7)
        recs_4 = [r[:4] for r in recs_7]
        recs_3 = [r[:3] for r in recs_7]
        recs_5 = [r[:5] for r in recs_7]

        cold_recs_7 = [recs_7[i] for i in range(len(cohort.y)) if is_cold[i]]
        warm_recs_7 = [recs_7[i] for i in range(len(cohort.y)) if is_warm[i]]
        cold_recs_4 = [recs_4[i] for i in range(len(cohort.y)) if is_cold[i]]
        warm_recs_4 = [recs_4[i] for i in range(len(cohort.y)) if is_warm[i]]

        # 5. Compute Metrics
        map7 = compute_map_at_k(recs_7, cohort.actual_products, k=7)
        map4 = compute_map_at_k(recs_4, cohort.actual_products, k=4)
        cold_map7 = compute_map_at_k(cold_recs_7, cold_actuals, k=7)
        warm_map7 = compute_map_at_k(warm_recs_7, warm_actuals, k=7)
        cold_map4 = compute_map_at_k(cold_recs_4, cold_actuals, k=4)
        warm_map4 = compute_map_at_k(warm_recs_4, warm_actuals, k=4)

        ndcg4 = compute_ndcg_at_k(recs_4, cohort.actual_products, k=4)
        ndcg5 = compute_ndcg_at_k(recs_5, cohort.actual_products, k=5)
        ndcg7 = compute_ndcg_at_k(recs_7, cohort.actual_products, k=7)
        mrr = compute_mrr(recs_7, cohort.actual_products, k=7)

        recall3, hit_rate3 = compute_recall_and_hit_rate_at_k(
            recs_3, cohort.actual_products, k=3
        )
        recall4, hit_rate4 = compute_recall_and_hit_rate_at_k(
            recs_4, cohort.actual_products, k=4
        )
        recall7, hit_rate7 = compute_recall_and_hit_rate_at_k(
            recs_7, cohort.actual_products, k=7
        )

        ece = compute_ece(cohort.y, y_probs)
        pred_class_counts = np.bincount(y_pred, minlength=16)
        pred_class_dist = pred_class_counts / np.sum(pred_class_counts)
        psi = compute_psi(train_class_dist, pred_class_dist)
        js_metrics = compute_js_divergence(train_class_dist, pred_class_dist)
        js_div = js_metrics["js_divergence"]
        js_dist = js_metrics["js_distance"]
        catalog_gini = compute_catalog_gini(recs_7, SELECTED_15_TARGETS)

        alerts = compute_alert_distribution(y_probs)
        buyer_breakdown = compute_buyer_accuracy_breakdown(
            cohort.y, y_pred, recs_7, cohort.actual_products
        )

        return {
            "model_name": model.name,
            "family": model.family,
            "status": "ok",
            "train_time_sec": train_time,
            # Latencies
            "latency_mean_ms": lat_summary["mean_ms"],
            "latency_p50_ms": lat_summary["p50_ms"],
            "latency_p95_ms": lat_summary["p95_ms"],
            "latency_p99_ms": lat_summary["p99_ms"],
            # Warm & Cold MAP
            "map7": round(map7, 4),
            "warm_map7": round(warm_map7, 4),
            "cold_map7": round(cold_map7, 4),
            "map4": round(map4, 4),
            "warm_map4": round(warm_map4, 4),
            "cold_map4": round(cold_map4, 4),
            # NDCG & MRR
            "ndcg4": round(ndcg4, 4),
            "ndcg5": round(ndcg5, 4),
            "ndcg7": round(ndcg7, 4),
            "mrr": round(mrr, 4),
            # Recall & Hit Rates
            "recall3": round(recall3, 4),
            "hit_rate3": round(hit_rate3 * 100.0, 2),
            "recall4": round(recall4, 4),
            "hit_rate4": round(hit_rate4 * 100.0, 2),
            "recall7": round(recall7, 4),
            "hit_rate7": round(hit_rate7 * 100.0, 2),
            # Calibration & Drift
            "ece": round(ece, 4),
            "psi": round(psi, 4),
            "js_div": round(js_div, 4),
            "js_dist": round(js_dist, 4),
            "catalog_gini": round(catalog_gini, 4),
            # Alerts
            "active_alerts_pct": alerts["active_alerts_pct"],
            "silent_alerts_pct": alerts["silent_alerts_pct"],
            # Buyer Accuracies
            "buyer_top1_acc": buyer_breakdown["active_buyers_top1_acc"],
            "non_buyer_acc": buyer_breakdown["non_buyers_accuracy"],
            "overall_top1_acc": buyer_breakdown["overall_top1_acc"],
        }
