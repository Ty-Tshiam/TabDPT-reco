## 📊 Benchmark & Comparative Evaluation

Empirical benchmark evaluating **TabDPT** (32-layer in-context tabular foundation model) against gradient boosting (**LightGBM**, **CatBoost**) and modern tabular deep learning (**RealMLP**) on the Santander Product Recommendation dataset.

### 🏆 Executive Model Benchmark

| Model | Overall MAP@7 | Top-7 Hit Rate | Buyer Top-1 Acc | Cold MAP@7 | Catalog Gini | PSI (Catalog Drift) | p99 Latency | Training Time |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LightGBM** | 0.7805 | 97.5% | **61.0%** | 0.6543 | 0.2647 | **2.0054** | 1.06 ms | 5.6s |
| **CatBoost** | **0.7961** | 97.6% | 59.4% | **0.6657** | 0.2906 | 2.4604 | **0.56 ms** | 7.5s |
| **RealMLP** | 0.7739 | 97.2% | 60.3% | 0.6428 | **0.2528** | 2.4678 | 8.78 ms | 24.9s |
| **TabDPT (KV-Cached)** | 0.7653 | **98.0%** | 61.0% | 0.6441 | 0.2619 | 2.1494 | 60.98 ms | **0.0s (Pre-trained)** |

> **Key Takeaways** (computed from this run):
> - **Top-7 Hit Rate**: **TabDPT (KV-Cached)** leads at **98.0%**, i.e. the purchased product appears in its Top-7 recommendations for that share of evaluated queries.
> - **Catalog Diversity**: **RealMLP** has the lowest Gini (**0.2528**), indicating the most even spread of recommendations across the 15 target products.
> - **Distribution Drift**: **LightGBM** has the lowest PSI vs. the training class distribution (**2.0054**).
> - **Latency**: **CatBoost** has the lowest measured p99 (**0.56 ms**).

### ⚡ Serving Acceleration: Vanilla TabDPT vs. KV-Cached TabDPT

Comparison between unaccelerated full-sequence forward pass (Vanilla TabDPT) and attention key-value caching (KV-Cached TabDPT), measured on the same cohort:

| Metric / Attribute | Vanilla TabDPT (Full Forward Pass) | KV-Cached TabDPT | Speedup / Delta |
|:---|:---:|:---:|:---:|
| **Mean Latency** | 5697.03 ms | **39.27 ms** | **145.1× faster** |
| **p50 Latency** | 5698.07 ms | **37.93 ms** | **150.2× faster** |
| **p95 Latency** | 5728.78 ms | **48.66 ms** | **117.7× faster** |
| **p99 Latency** | 5731.24 ms | **60.98 ms** | **94.0× faster** |
| **Overall MAP@7** | 0.7653 | 0.7653 | **Δ 0.0000** |
| **Top-7 Hit Rate** | 98.0% | 98.0% | **Δ 0.0%** |
| **MAP@7 Agreement** | Baseline | $\Delta$ 0.0000 | Measured on this cohort; unit-level parity is covered by `tests/test_kv_cache.py` |


<details>
<summary><b>🔍 Click to expand full granular benchmark breakdown (NDCG@4/5/7, Recall@3/4, MRR, ECE, Mean Latency, Alerts)</b></summary>

<br/>

#### 1. Ranking Performance & Cold-Start Breakdown
> *Cold* customers are defined as `< 90 days` of account history; *Warm* customers have `≥ 90 days` of history.

| Model | Warm MAP@7 | Cold MAP@7 | Overall MAP@7 | Warm MAP@4 | Cold MAP@4 | Overall MAP@4 | NDCG@4 | NDCG@5 | NDCG@7 | MRR |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LightGBM** | 0.7908 | 0.6543 | 0.7805 | 0.7797 | 0.6386 | 0.7691 | 0.8148 | 0.8236 | 0.8336 | 0.8083 |
| **CatBoost** | 0.8067 | 0.6657 | 0.7961 | 0.7931 | 0.6423 | 0.7817 | 0.8202 | 0.8307 | 0.8433 | 0.8112 |
| **RealMLP** | 0.7846 | 0.6428 | 0.7739 | 0.7697 | 0.6234 | 0.7586 | 0.8015 | 0.8164 | 0.8265 | 0.7952 |
| **TabDPT (KV-Cached)** | 0.7752 | 0.6441 | 0.7653 | 0.7530 | 0.6288 | 0.7436 | 0.7908 | 0.8031 | 0.8254 | 0.8087 |
| **TabDPT (Vanilla Full-Forward)** | 0.7752 | 0.6441 | 0.7653 | 0.7530 | 0.6288 | 0.7436 | 0.7908 | 0.8031 | 0.8254 | 0.8087 |


#### 2. Coverage, Calibration & Distribution Dynamics

| Model | Recall@3 | Hit Rate@3 | Recall@7 | Hit Rate@7 | Catalog Gini | JS Distance | ECE (Calib) | Active Alerts % | Silent Alerts % |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LightGBM** | 0.8598 | 90.4% | 0.9596 | 97.5% | 0.2647 | 0.5117 | 0.0407 | 63.6% | 36.4% |
| **CatBoost** | 0.8694 | 90.3% | 0.9642 | 97.6% | 0.2906 | 0.5405 | 0.1148 | 63.6% | 36.4% |
| **RealMLP** | 0.8344 | 87.3% | 0.9585 | 97.2% | 0.2528 | 0.5432 | 0.0570 | 63.5% | 36.5% |
| **TabDPT (KV-Cached)** | 0.8176 | 89.2% | 0.9588 | 98.0% | 0.2619 | 0.5260 | 0.0552 | 63.3% | 36.7% |
| **TabDPT (Vanilla Full-Forward)** | 0.8176 | 89.2% | 0.9588 | 98.0% | 0.2619 | 0.5260 | 0.0552 | 63.3% | 36.7% |


#### 3. Full Accuracy & Latency Profile

| Model | Active Buyers Top-1 | Non-Buyers (Hold) Acc | Overall Top-1 Acc | Mean Latency | Latency p50 | Latency p95 | Latency p99 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LightGBM** | 61.0% | 71.0% | 65.4% | 0.90 ms | 0.89 ms | 1.03 ms | **1.06 ms** |
| **CatBoost** | 59.4% | 69.2% | 63.7% | 0.38 ms | 0.38 ms | 0.41 ms | **0.56 ms** |
| **RealMLP** | 60.3% | 70.7% | 64.8% | 1.57 ms | 1.26 ms | 1.44 ms | **8.78 ms** |
| **TabDPT (KV-Cached)** | 61.0% | 71.2% | 65.5% | 39.27 ms | 37.93 ms | 48.66 ms | **60.98 ms** |
| **TabDPT (Vanilla Full-Forward)** | 61.0% | 71.2% | 65.5% | 5697.03 ms | 5698.07 ms | 5728.78 ms | **5731.24 ms** |

</details>
