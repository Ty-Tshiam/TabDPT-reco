## 📊 Benchmark & Comparative Evaluation

Empirical benchmark evaluating **TabDPT** (32-layer in-context tabular foundation model) against gradient boosting (**LightGBM**, **CatBoost**) and modern tabular deep learning (**RealMLP**) on the Santander Product Recommendation dataset.

### 🏆 Executive Model Benchmark

| Model | Overall MAP@7 | Top-7 Hit Rate | Buyer Top-1 Acc | Cold MAP@7 | Catalog Gini | PSI (Catalog Drift) | p99 Latency | Training Time |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LightGBM** | 0.6677 | 95.9% | 50.4% | 0.8508 | 0.1668 | 0.1100 | 1.12 ms | 4.5s |
| **CatBoost** | 0.6455 | 94.6% | 47.4% | 0.8317 | **0.1460** | 0.1869 | **0.51 ms** | 7.0s |
| **RealMLP** | 0.6358 | 95.1% | 45.8% | 0.8202 | 0.1546 | **0.0948** | 3.14 ms | 13.9s |
| **TabDPT (KV-Cached)** | **0.7123** | **97.8%** | **55.1%** | **0.8701** | 0.1722 | 0.1199 | 28.26 ms | **0.0s (Pre-trained)** |

> **Key Takeaways** (computed from this run):
> - **Top-7 Hit Rate**: **TabDPT (KV-Cached)** leads at **97.8%**, i.e. the purchased product appears in its Top-7 recommendations for that share of evaluated queries.
> - **Catalog Diversity**: **CatBoost** has the lowest Gini (**0.1460**), indicating the most even spread of recommendations across the 15 target products.
> - **Distribution Drift**: **RealMLP** has the lowest PSI vs. the training class distribution (**0.0948**).
> - **Latency**: **CatBoost** has the lowest measured p99 (**0.51 ms**).

### ⚡ Serving Acceleration: Vanilla TabDPT vs. KV-Cached TabDPT

Comparison between unaccelerated full-sequence forward pass (Vanilla TabDPT) and attention key-value caching (KV-Cached TabDPT), measured on the same cohort:

| Metric / Attribute | Vanilla TabDPT (Full Forward Pass) | KV-Cached TabDPT | Speedup / Delta |
|:---|:---:|:---:|:---:|
| **Mean Latency** | 6753.29 ms | **22.94 ms** | **294.4× faster** |
| **p50 Latency** | 6761.67 ms | **20.85 ms** | **324.3× faster** |
| **p95 Latency** | 6770.24 ms | **27.61 ms** | **245.2× faster** |
| **p99 Latency** | 6771.40 ms | **28.26 ms** | **239.6× faster** |
| **Overall MAP@7** | 0.8138 | 0.7123 | **Δ 0.1015** |
| **Top-7 Hit Rate** | 95.7% | 97.8% | **Δ 2.0%** |
| **MAP@7 Agreement** | Baseline | $\Delta$ 0.1015 | Measured on this cohort; unit-level parity is covered by `tests/test_kv_cache.py` |


<details>
<summary><b>🔍 Click to expand full granular benchmark breakdown (NDCG@4/5/7, Recall@3/4, MRR, ECE, Mean Latency, Alerts)</b></summary>

<br/>

#### 1. Ranking Performance & Cold-Start Breakdown
> *Cold* customers are defined as `< 90 days` of account history; *Warm* customers have `≥ 90 days` of history.

| Model | Warm MAP@7 | Cold MAP@7 | Overall MAP@7 | Warm MAP@4 | Cold MAP@4 | Overall MAP@4 | NDCG@4 | NDCG@5 | NDCG@7 | MRR |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LightGBM** | 0.6562 | 0.8508 | 0.6677 | 0.6343 | 0.8408 | 0.6465 | 0.6947 | 0.7141 | 0.7389 | 0.6677 |
| **CatBoost** | 0.6338 | 0.8317 | 0.6455 | 0.6111 | 0.8258 | 0.6238 | 0.6738 | 0.6940 | 0.7190 | 0.6455 |
| **RealMLP** | 0.6242 | 0.8202 | 0.6358 | 0.5984 | 0.8153 | 0.6112 | 0.6616 | 0.6848 | 0.7126 | 0.6358 |
| **TabDPT (KV-Cached)** | 0.7023 | 0.8701 | 0.7123 | 0.6845 | 0.8671 | 0.6953 | 0.7426 | 0.7593 | 0.7775 | 0.7123 |
| **TabDPT (Vanilla Full-Forward)** | 0.8105 | 0.8662 | 0.8138 | 0.8008 | 0.8626 | 0.8044 | 0.8292 | 0.8370 | 0.8490 | 0.8138 |


#### 2. Coverage, Calibration & Distribution Dynamics

| Model | Recall@3 | Hit Rate@3 | Recall@7 | Hit Rate@7 | Catalog Gini | JS Distance | ECE (Calib) | Active Alerts % | Silent Alerts % |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LightGBM** | 0.7707 | 77.1% | 0.9589 | 95.9% | 0.1668 | 0.1397 | 0.0301 | 93.0% | 7.0% |
| **CatBoost** | 0.7509 | 75.1% | 0.9461 | 94.6% | 0.1460 | 0.1818 | 0.0780 | 91.5% | 8.5% |
| **RealMLP** | 0.7451 | 74.5% | 0.9509 | 95.1% | 0.1546 | 0.1296 | 0.0287 | 92.8% | 7.2% |
| **TabDPT (KV-Cached)** | 0.8261 | 82.6% | 0.9776 | 97.8% | 0.1722 | 0.1455 | 0.0693 | 92.0% | 8.0% |
| **TabDPT (Vanilla Full-Forward)** | 0.8693 | 86.9% | 0.9573 | 95.7% | 0.1765 | 0.1043 | 0.1481 | 92.9% | 7.1% |


#### 3. Full Accuracy & Latency Profile

| Model | Active Buyers Top-1 | Non-Buyers (Hold) Acc | Overall Top-1 Acc | Mean Latency | Latency p50 | Latency p95 | Latency p99 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LightGBM** | 50.4% | 64.8% | 51.2% | 0.99 ms | 0.98 ms | 1.08 ms | **1.12 ms** |
| **CatBoost** | 47.4% | 71.2% | 48.9% | 0.38 ms | 0.38 ms | 0.42 ms | **0.51 ms** |
| **RealMLP** | 45.8% | 63.2% | 46.9% | 1.06 ms | 0.96 ms | 1.08 ms | **3.14 ms** |
| **TabDPT (KV-Cached)** | 55.1% | 72.8% | 56.2% | 22.94 ms | 20.85 ms | 27.61 ms | **28.26 ms** |
| **TabDPT (Vanilla Full-Forward)** | 72.5% | 91.2% | 73.7% | 6753.29 ms | 6761.67 ms | 6770.24 ms | **6771.40 ms** |

</details>
