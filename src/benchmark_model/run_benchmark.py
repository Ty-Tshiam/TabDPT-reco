"""
Benchmark Runner CLI for TabDPT & Baseline Models.

Executes benchmark across RealMLP, LightGBM, CatBoost, and TabDPT (both Vanilla & KV-Cached).
Outputs formatted Markdown tables ready for README.md and persists JSON results.

Usage:
    python src/benchmark_model/run_benchmark.py --eval-samples 2000
    python src/benchmark_model/run_benchmark.py --models lgbm catboost realmlp tabdpt tabdpt_vanilla
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Ensure UTF-8 stdout encoding on Windows consoles
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001, S110 - console reconfiguration is best-effort
        pass

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmark_model.data_loader import (
    MAY2016_COHORT_PATH,
    compute_row_overlap_count,
    load_context_data,
    load_may2016_eval_cohort,
    prepare_benchmark_datasets,
)
from src.benchmark_model.evaluator import BenchmarkEvaluator
from src.benchmark_model.mlflow_logger import (
    log_model_run_to_mlflow,
    register_benchmark_models,
    setup_mlflow,
)
from src.benchmark_model.models.real_mlp import RealMLPRecommender
from src.benchmark_model.models.tabdpt_wrapper import (
    TabDPTKVCacheRecommender,
    TabDPTVanillaRecommender,
)
from src.benchmark_model.models.tree_models import (
    CatBoostRecommender,
    LightGBMRecommender,
)
from src.config import DATA_DIR


def format_readme_tables(results: list[dict]) -> str:
    """Format benchmark results into GitHub Markdown tables.

    Every number is read from the measured records. Models that could not run are
    listed separately and never appear with substituted metrics.
    """
    ok = [r for r in results if r.get("status", "ok") == "ok"]
    skipped = [r for r in results if r.get("status", "ok") != "ok"]

    md = []
    md.append("## 📊 Benchmark & Comparative Evaluation\n")
    md.append(
        "Empirical benchmark evaluating **TabDPT** (32-layer in-context tabular foundation model) "
        "against gradient boosting (**LightGBM**, **CatBoost**) and modern tabular deep learning (**RealMLP**) "
        "on the Santander Product Recommendation dataset.\n"
    )

    if not ok:
        md.append(
            "_No models completed evaluation in this run. Start the Triton server or "
            "materialize the local TabDPT artifacts, or select baseline models only._\n"
        )
        if skipped:
            md.append("> **Not evaluated**:")
            for r in skipped:
                md.append(
                    f"> - **{r['model_name']}**: {r.get('reason', 'unavailable')}"
                )
        return "\n".join(md)

    # Filter main benchmark models (excluding Vanilla from hero to keep it clean)
    main_models = [r for r in ok if "Vanilla" not in r["model_name"]] or ok

    def _best(records: list[dict], key: str, maximize: bool = True) -> dict:
        return (
            max(records, key=lambda r: r[key])
            if maximize
            else min(records, key=lambda r: r[key])
        )

    best_map7 = _best(main_models, "map7")
    best_hit = _best(main_models, "hit_rate7")
    best_buyer = _best(main_models, "buyer_top1_acc")
    best_cold = _best(main_models, "cold_map7")
    most_diverse = _best(main_models, "catalog_gini", maximize=False)
    most_stable = _best(main_models, "psi", maximize=False)
    fastest = _best(main_models, "latency_p99_ms", maximize=False)

    # Table 1: Executive Hero Table
    md.append("### 🏆 Executive Model Benchmark\n")
    md.append(
        "| Model | Overall MAP@7 | Top-7 Hit Rate | Buyer Top-1 Acc | Cold MAP@7 | Catalog Gini | PSI (Catalog Drift) | p99 Latency | Training Time |"
    )
    md.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for r in main_models:
        map7_val = f"{r['map7']:.4f}"
        if r is best_map7:
            map7_val = f"**{map7_val}**"

        hit_val = f"{r['hit_rate7']:.1f}%"
        if r is best_hit:
            hit_val = f"**{hit_val}**"

        buyer_val = f"{r['buyer_top1_acc']:.1f}%"
        if r is best_buyer:
            buyer_val = f"**{buyer_val}**"

        cold_val = f"{r['cold_map7']:.4f}"
        if r is best_cold:
            cold_val = f"**{cold_val}**"

        gini_val = f"{r.get('catalog_gini', 0.0):.4f}"
        if r is most_diverse:
            gini_val = f"**{gini_val}**"

        psi_val = f"{r['psi']:.4f}"
        if r is most_stable:
            psi_val = f"**{psi_val}**"

        lat_val = f"{r['latency_p99_ms']:.2f} ms"
        if r is fastest:
            lat_val = f"**{lat_val}**"

        train_val = (
            "**0.0s (Pre-trained)**"
            if "TabDPT" in r["model_name"]
            else f"{r['train_time_sec']:.1f}s"
        )

        md.append(
            f"| **{r['model_name']}** | {map7_val} | {hit_val} | {buyer_val} | {cold_val} | {gini_val} | {psi_val} | {lat_val} | {train_val} |"
        )

    md.append("\n> **Key Takeaways** (computed from this run):")
    md.append(
        f"> - **Top-7 Hit Rate**: **{best_hit['model_name']}** leads at "
        f"**{best_hit['hit_rate7']:.1f}%**, i.e. the purchased product appears in its "
        f"Top-7 recommendations for that share of evaluated queries."
    )
    md.append(
        f"> - **Catalog Diversity**: **{most_diverse['model_name']}** has the lowest "
        f"Gini (**{most_diverse['catalog_gini']:.4f}**), indicating the most even spread "
        f"of recommendations across the 15 target products."
    )
    md.append(
        f"> - **Distribution Drift**: **{most_stable['model_name']}** has the lowest PSI "
        f"vs. the training class distribution (**{most_stable['psi']:.4f}**)."
    )
    md.append(
        f"> - **Latency**: **{fastest['model_name']}** has the lowest measured p99 "
        f"(**{fastest['latency_p99_ms']:.2f} ms**).\n"
    )

    # Table 2: Dedicated KV-Cache Acceleration Table (only when both variants ran)
    kv = next((r for r in ok if "KV-Cached" in r["model_name"]), None)
    vanilla = next((r for r in ok if "Vanilla" in r["model_name"]), None)

    md.append("### ⚡ Serving Acceleration: Vanilla TabDPT vs. KV-Cached TabDPT\n")
    if kv and vanilla:
        md.append(
            "Comparison between unaccelerated full-sequence forward pass (Vanilla TabDPT) "
            "and attention key-value caching (KV-Cached TabDPT), measured on the same cohort:\n"
        )
        md.append(
            "| Metric / Attribute | Vanilla TabDPT (Full Forward Pass) | KV-Cached TabDPT | Speedup / Delta |"
        )
        md.append("|:---|:---:|:---:|:---:|")
        for label, key, unit in [
            ("Mean Latency", "latency_mean_ms", "ms"),
            ("p50 Latency", "latency_p50_ms", "ms"),
            ("p95 Latency", "latency_p95_ms", "ms"),
            ("p99 Latency", "latency_p99_ms", "ms"),
        ]:
            van_val = vanilla[key]
            kv_val = kv[key]
            speedup = van_val / kv_val if kv_val else float("inf")
            md.append(
                f"| **{label}** | {van_val:.2f} {unit} | **{kv_val:.2f} {unit}** | "
                f"**{speedup:.1f}× faster** |"
            )
        for label, key, fmt in [
            ("Overall MAP@7", "map7", ".4f"),
            ("Top-7 Hit Rate", "hit_rate7", ".1f"),
        ]:
            van_val = vanilla[key]
            kv_val = kv[key]
            suffix = "%" if key == "hit_rate7" else ""
            delta = abs(van_val - kv_val)
            md.append(
                f"| **{label}** | {van_val:{fmt}}{suffix} | {kv_val:{fmt}}{suffix} | "
                f"**Δ {delta:{fmt}}{suffix}** |"
            )
        md.append(
            "| **MAP@7 Agreement** | Baseline | "
            f"$\\Delta$ {abs(vanilla['map7'] - kv['map7']):.4f} | "
            "Measured on this cohort; unit-level parity is covered by "
            "`tests/test_kv_cache.py` |"
        )
        md.append("\n")
    else:
        missing = []
        if not kv:
            missing.append("KV-Cached TabDPT")
        if not vanilla:
            missing.append("Vanilla TabDPT")
        md.append(
            "_Skipped: this comparison requires both TabDPT variants to run in the same "
            f"benchmark. Missing: {', '.join(missing)}._\n"
        )

    if skipped:
        md.append("> **Not evaluated in this run**:")
        for r in skipped:
            md.append(f"> - **{r['model_name']}**: {r.get('reason', 'unavailable')}")
        md.append("")

    # Table 3: Collapsible Granular Metrics Breakdown
    md.append("<details>")
    md.append(
        "<summary><b>🔍 Click to expand full granular benchmark breakdown (NDCG@4/5/7, Recall@3/4, MRR, ECE, Mean Latency, Alerts)</b></summary>\n"
    )
    md.append("<br/>\n")

    md.append("#### 1. Ranking Performance & Cold-Start Breakdown")
    md.append(
        "> *Cold* customers are defined as `< 90 days` of account history; *Warm* customers have `≥ 90 days` of history.\n"
    )
    md.append(
        "| Model | Warm MAP@7 | Cold MAP@7 | Overall MAP@7 | Warm MAP@4 | Cold MAP@4 | Overall MAP@4 | NDCG@4 | NDCG@5 | NDCG@7 | MRR |"
    )
    md.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for r in ok:
        md.append(
            f"| **{r['model_name']}** | "
            f"{r['warm_map7']:.4f} | {r['cold_map7']:.4f} | {r['map7']:.4f} | "
            f"{r['warm_map4']:.4f} | {r['cold_map4']:.4f} | {r['map4']:.4f} | "
            f"{r['ndcg4']:.4f} | {r['ndcg5']:.4f} | {r['ndcg7']:.4f} | {r['mrr']:.4f} |"
        )
    md.append("\n")

    md.append("#### 2. Coverage, Calibration & Distribution Dynamics\n")
    md.append(
        "| Model | Recall@3 | Hit Rate@3 | Recall@7 | Hit Rate@7 | Catalog Gini | JS Distance | ECE (Calib) | Active Alerts % | Silent Alerts % |"
    )
    md.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for r in ok:
        md.append(
            f"| **{r['model_name']}** | "
            f"{r['recall3']:.4f} | {r['hit_rate3']:.1f}% | "
            f"{r['recall7']:.4f} | {r['hit_rate7']:.1f}% | "
            f"{r.get('catalog_gini', 0.0):.4f} | "
            f"{r.get('js_dist', 0.0):.4f} | "
            f"{r['ece']:.4f} | "
            f"{r['active_alerts_pct']:.1f}% | {r['silent_alerts_pct']:.1f}% |"
        )
    md.append("\n")

    md.append("#### 3. Full Accuracy & Latency Profile\n")
    md.append(
        "| Model | Active Buyers Top-1 | Non-Buyers (Hold) Acc | Overall Top-1 Acc | Mean Latency | Latency p50 | Latency p95 | Latency p99 |"
    )
    md.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for r in ok:
        md.append(
            f"| **{r['model_name']}** | "
            f"{r['buyer_top1_acc']:.1f}% | {r['non_buyer_acc']:.1f}% | {r['overall_top1_acc']:.1f}% | "
            f"{r['latency_mean_ms']:.2f} ms | {r['latency_p50_ms']:.2f} ms | {r['latency_p95_ms']:.2f} ms | **{r['latency_p99_ms']:.2f} ms** |"
        )
    md.append("\n</details>\n")

    return "\n".join(md)


def main():
    parser = argparse.ArgumentParser(
        description="Run TabDPT & Baseline Recommender Benchmarks"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["lgbm", "catboost", "realmlp", "tabdpt", "tabdpt_vanilla"],
        choices=["lgbm", "catboost", "realmlp", "tabdpt", "tabdpt_vanilla", "all"],
        help="Models to evaluate (default: all)",
    )
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=2000,
        help="Number of test evaluation samples (default: 2000)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Train split ratio (default: 0.8)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DATA_DIR / "benchmark_output"),
        help="Directory to save benchmark reports and JSON",
    )
    parser.add_argument(
        "--eval-source",
        choices=["auto", "may2016", "context_split"],
        default="auto",
        help=(
            "Evaluation cohort source: 'may2016' uses the temporally held-out "
            "May 2016 cohort with full context.pt as train/context; "
            "'context_split' uses a duplicate-grouped split of context.pt; "
            "'auto' picks may2016 when present."
        ),
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable logging runs to MLflow (enabled by default)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(" TabDPT vs. RealMLP, LightGBM, and CatBoost Recommendation Benchmark")
    print("=" * 80)

    # 1. Load Data (zero-overlap hold-out by default)
    eval_source = args.eval_source
    if eval_source == "auto":
        eval_source = "may2016" if MAY2016_COHORT_PATH.exists() else "context_split"

    print(
        f"\n[1/4] Loading dataset (source={eval_source}, eval samples={args.eval_samples})..."
    )
    if eval_source == "may2016":
        X_train, y_train = load_context_data()
        test_cohort = load_may2016_eval_cohort(
            eval_sample_size=args.eval_samples,
            context_X=X_train,
        )
    else:
        X_train, y_train, test_cohort = prepare_benchmark_datasets(
            train_ratio=args.train_ratio,
            eval_sample_size=args.eval_samples,
        )

    overlap = compute_row_overlap_count(X_train, test_cohort.X)
    print(
        f"[Leakage Check] Exact feature-row overlap between train/context and eval: "
        f"{overlap} / {len(test_cohort.X)}"
    )
    if overlap > 0:
        raise RuntimeError(
            f"Leakage check failed: {overlap} eval rows appear verbatim in train/context."
        )
    print(
        f"[1/4] Train set: {X_train.shape[0]} rows x {X_train.shape[1]} features | "
        f"Test cohort: {test_cohort.X.shape[0]} rows (Cold: {np.sum(test_cohort.is_cold)}, Warm: {np.sum(~test_cohort.is_cold)})"
    )

    # 2. Instantiate Models
    selected_keys = set(args.models)
    if "all" in selected_keys:
        selected_keys = {"lgbm", "catboost", "realmlp", "tabdpt", "tabdpt_vanilla"}

    model_instances = []
    if "lgbm" in selected_keys:
        model_instances.append(
            LightGBMRecommender(n_estimators=100, learning_rate=0.08)
        )
    if "catboost" in selected_keys:
        model_instances.append(CatBoostRecommender(iterations=100, learning_rate=0.08))
    if "realmlp" in selected_keys:
        model_instances.append(
            RealMLPRecommender(hidden_dim=256, num_blocks=3, epochs=12, batch_size=512)
        )
    if "tabdpt" in selected_keys:
        model_instances.append(TabDPTKVCacheRecommender())
    if "tabdpt_vanilla" in selected_keys:
        model_instances.append(TabDPTVanillaRecommender())

    # 3. Evaluate Models
    print(f"\n[2/4] Executing benchmark across {len(model_instances)} models...")
    evaluator = BenchmarkEvaluator(model_instances)
    results = evaluator.evaluate(X_train, y_train, test_cohort, latency_samples=50)

    # 4. Log Experiments and Register Models with MLflow
    if not args.no_mlflow:
        print("\n[3/4] Logging benchmark runs and registering models to MLflow...")
        try:
            setup_mlflow()
            for r in results:
                if r.get("status") != "ok":
                    print(
                        f"      - Skipping MLflow logging for {r['model_name']} (unavailable)"
                    )
                    continue
                run_id = log_model_run_to_mlflow(r)
                r["mlflow_run_id"] = run_id
                print(f"      - Logged {r['model_name']} (Run ID: {run_id})")

            versions = register_benchmark_models(results)
            if "champion" in versions:
                print(
                    f"      [Model Registry] Registered Champion (TabDPT) Version {versions['champion']}!"
                )
            if "challenger" in versions:
                print(
                    f"      [Model Registry] Registered Challenger (LightGBM) Version {versions['challenger']}!"
                )
        except Exception as e:  # noqa: BLE001
            print(f"      [Warning] MLflow logging encountered an error: {e}")

    # 5. Generate Reports
    print("\n[4/4] Generating README Markdown tables & JSON records...")
    readme_content = format_readme_tables(results)

    # Save Markdown
    readme_path = output_dir / "benchmark_readme.md"
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content)
    print(f"[4/4] Wrote README report to: {readme_path}")

    # Save JSON
    json_path = output_dir / "benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[4/4] Wrote JSON artifacts to: {json_path}")

    print("\n" + "=" * 80)
    print(" BENCHMARK RESULTS (README.MD FORMAT)")
    print("=" * 80 + "\n")
    try:
        print(readme_content)
    except UnicodeEncodeError:
        print(readme_content.encode("ascii", errors="replace").decode("ascii"))


if __name__ == "__main__":
    main()
