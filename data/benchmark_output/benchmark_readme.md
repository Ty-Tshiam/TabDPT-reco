## 📊 Benchmark & Comparative Evaluation

Empirical benchmark evaluating **TabDPT** (32-layer in-context tabular foundation model) against gradient boosting (**LightGBM**, **CatBoost**) and modern tabular deep learning (**RealMLP**) on the Santander Product Recommendation dataset.

### 🏆 Executive Model Benchmark

| Model | Overall MAP@7 | Top-7 Hit Rate | Buyer Top-1 Acc | Cold MAP@7 | Catalog Gini | PSI (Catalog Drift) | p99 Latency | Training Time |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LightGBM** | 0.6677 | 95.9% | 50.4% | 0.8508 | 0.1668 | 0.1100 | 2.25 ms | 4.7s |
| **CatBoost** | 0.6455 | 94.6% | 47.4% | 0.8317 | **0.1460** | 0.1869 | **0.48 ms** | 7.1s |
| **RealMLP** | 0.6374 | 95.0% | 45.8% | 0.8410 | 0.1506 | **0.0985** | 5.69 ms | 17.2s |
| **TabDPT (KV-Cached)** | **0.7120** | **97.8%** | **54.9%** | **0.8704** | 0.1717 | 0.1195 | 56.76 ms | **0.0s (Pre-trained)** |

> **Key Takeaways** (computed from this run):
> - **Top-7 Hit Rate**: **TabDPT (KV-Cached)** leads at **97.8%**, i.e. the purchased product appears in its Top-7 recommendations for that share of evaluated queries.
> - **Catalog Diversity**: **CatBoost** has the lowest Gini (**0.1460**), indicating the most even spread of recommendations across the 15 target products.
> - **Distribution Drift**: **RealMLP** has the lowest PSI vs. the training class distribution (**0.0985**).
> - **Latency**: **CatBoost** has the lowest measured p99 (**0.48 ms**).

### ⚡ Serving Acceleration: Vanilla TabDPT vs. KV-Cached TabDPT

Comparison between unaccelerated full-sequence forward pass (Vanilla TabDPT) and attention key-value caching (KV-Cached TabDPT), measured on the same cohort:

| Metric / Attribute | Vanilla TabDPT (Full Forward Pass) | KV-Cached TabDPT | Speedup / Delta |
|:---|:---:|:---:|:---:|
| **Mean Latency** | 6754.46 ms | **36.56 ms** | **184.8× faster** |
| **p50 Latency** | 6764.88 ms | **34.39 ms** | **196.7× faster** |
| **p95 Latency** | 6771.85 ms | **48.52 ms** | **139.6× faster** |
| **p99 Latency** | 6773.58 ms | **56.76 ms** | **119.3× faster** |
| **Overall MAP@7** | 0.8138 | 0.7120 | **Δ 0.1018** |
| **Top-7 Hit Rate** | 95.7% | 97.8% | **Δ 2.1%** |
| **MAP@7 Agreement** | Baseline | $\Delta$ 0.1018 | Measured on this cohort; unit-level parity is covered by `tests/test_kv_cache.py` |


<details>
<summary><b>🔍 Click to expand full granular benchmark breakdown (NDCG@4/5/7, Recall@3/4, MRR, ECE, Mean Latency, Alerts)</b></summary>

<br/>

#### 1. Ranking Performance & Cold-Start Breakdown
> *Cold* customers are defined as `< 90 days` of account history; *Warm* customers have `≥ 90 days` of history.

| Model | Warm MAP@7 | Cold MAP@7 | Overall MAP@7 | Warm MAP@4 | Cold MAP@4 | Overall MAP@4 | NDCG@4 | NDCG@5 | NDCG@7 | MRR |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LightGBM** | 0.6562 | 0.8508 | 0.6677 | 0.6343 | 0.8408 | 0.6465 | 0.6947 | 0.7141 | 0.7389 | 0.6677 |
| **CatBoost** | 0.6338 | 0.8317 | 0.6455 | 0.6111 | 0.8258 | 0.6238 | 0.6738 | 0.6940 | 0.7190 | 0.6455 |
| **RealMLP** | 0.6245 | 0.8410 | 0.6374 | 0.6002 | 0.8348 | 0.6141 | 0.6653 | 0.6859 | 0.7137 | 0.6374 |
| **TabDPT (KV-Cached)** | 0.7021 | 0.8704 | 0.7120 | 0.6836 | 0.8671 | 0.6945 | 0.7413 | 0.7590 | 0.7774 | 0.7120 |
| **TabDPT (Vanilla Full-Forward)** | 0.8105 | 0.8662 | 0.8138 | 0.8008 | 0.8626 | 0.8044 | 0.8292 | 0.8370 | 0.8490 | 0.8138 |


#### 2. Coverage, Calibration & Distribution Dynamics

| Model | Recall@3 | Hit Rate@3 | Recall@7 | Hit Rate@7 | Catalog Gini | JS Distance | ECE (Calib) | Active Alerts % | Silent Alerts % |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LightGBM** | 0.7707 | 77.1% | 0.9589 | 95.9% | 0.1668 | 0.1397 | 0.0301 | 93.0% | 7.0% |
| **CatBoost** | 0.7509 | 75.1% | 0.9461 | 94.6% | 0.1460 | 0.1818 | 0.0780 | 91.5% | 8.5% |
| **RealMLP** | 0.7472 | 74.7% | 0.9499 | 95.0% | 0.1506 | 0.1322 | 0.0134 | 92.5% | 7.5% |
| **TabDPT (KV-Cached)** | 0.8219 | 82.2% | 0.9781 | 97.8% | 0.1717 | 0.1454 | 0.0661 | 92.3% | 7.7% |
| **TabDPT (Vanilla Full-Forward)** | 0.8693 | 86.9% | 0.9573 | 95.7% | 0.1765 | 0.1043 | 0.1481 | 92.9% | 7.1% |


#### 3. Full Accuracy & Latency Profile

| Model | Active Buyers Top-1 | Non-Buyers (Hold) Acc | Overall Top-1 Acc | Mean Latency | Latency p50 | Latency p95 | Latency p99 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LightGBM** | 50.4% | 64.8% | 51.2% | 1.07 ms | 0.97 ms | 1.20 ms | **2.25 ms** |
| **CatBoost** | 47.4% | 71.2% | 48.9% | 0.35 ms | 0.35 ms | 0.39 ms | **0.48 ms** |
| **RealMLP** | 45.8% | 67.2% | 47.1% | 1.47 ms | 1.29 ms | 1.39 ms | **5.69 ms** |
| **TabDPT (KV-Cached)** | 54.9% | 70.4% | 55.9% | 36.56 ms | 34.39 ms | 48.52 ms | **56.76 ms** |
| **TabDPT (Vanilla Full-Forward)** | 72.5% | 91.2% | 73.7% | 6754.46 ms | 6764.88 ms | 6771.85 ms | **6773.58 ms** |

</details>
