# TabDPT-reco: Real-Time Tabular Recommendation System

An event-driven banking recommendation platform built on **TabDPT** (a 32-layer
in-context tabular foundation model) over the Santander Product Recommendation
dataset. Offline feature engineering runs in native Polars; online serving uses a
Redis feature store, a LightGBM gatekeeper, TabDPT behind a Triton-compatible gRPC
server with a precomputed attention KV-cache, and a Streamlit demo portal.

> **Scope of this document.** Every number below was measured on the hardware and
> cohort named next to it. Anything not measured is not claimed. Open issues are
> tracked in [`docs/OUTSTANDING.md`](docs/OUTSTANDING.md).

---

## Architecture

```mermaid
flowchart TD
    subgraph Offline["Offline pipeline (Polars)"]
        raw["Raw Santander CSVs"] --> S1["Stage 1: clean + 81 features"]
        S1 --> S2["Stage 2: frequency encoding + global z-score"]
        S2 --> S3["Stage 3: uniform context<br/>16 classes x 4,623 = 73,968 rows<br/>bf16, 128-wide"]
        S3 --> ctx[("context.pt / y.pt<br/>MANIFEST.json")]
        ctx --> kv["Precompute KV-cache<br/>(scripts/build_kv_cache.py)"]
    end

    subgraph Online["Online serving"]
        FE["Customer event"] --> FS[("Redis feature store<br/>128-d normalized vector<br/>held products + metadata")]
        FS --> G1{"Stage 1: LightGBM<br/>p_buy &lt; 0.20 ?"}
        G1 -->|hold| OUT["Redis stream + recs cache"]
        G1 -->|"p_buy >= 0.20"| TR["TabDPT via Triton gRPC<br/>KV-cached context"]
        TR --> G2{"Stage 2: ORC gate<br/>top unheld candidate"}
        G2 -->|hold| OUT
        G2 -->|pass| G3{"Stage 3: dual-gamma<br/>+ action relevance"}
        G3 --> OUT
        kv -.-> TR
    end
```

### Offline pipeline

| Stage | Module | Output |
|---|---|---|
| 1 | `src/stages/stage1_polars_features.py` | Cleaning, province-median income imputation, 81 lag/velocity/bundle/seasonal features, 16-class target |
| 2 | `src/stages/stage2_encode_normalize.py` | Frequency-ranked categorical encoding, global z-score, `categorical_mappings.json`, `normalization_stats.json` |
| 3 | `src/stages/stage3_context_builder.py` | Strictly uniform context: 16 classes x 4,623 = **73,968 rows**, clipped to +/-10, zero-padded to **128** columns, `context.pt` / `y.pt` / `MANIFEST.json` (sha256, seed, source hash) |

`MANIFEST.json` is the source of truth for the 81 feature names; the benchmark
loader reads it rather than guessing.

### Online serving

- **Feature store** (`src/features/feature_store.py`): each customer is a Redis
  hash holding a 128-d normalized float32 vector serialized to a 512-byte base64
  buffer, the lag-1 held-product list, and demographic metadata. Cache misses fall
  back to on-demand Polars extraction.
- **Portfolio state** (`src/features/portfolio.py`): a claimed product is excluded
  at inference time via a session-scoped set, so the stored feature vector and the
  lag-1 ground truth are never mutated. Worker-side `claim_offer` /
  `product_acquired` events use an `acquired:{customer_id}` Redis set (1 h TTL).
- **Stage 1 gatekeeper** (`src/streaming/event_processor.py`): binary LightGBM
  propensity `p_buy`; below `GAMMA_CACHE = 0.20` the GPU is never touched.
- **Stage 2**: TabDPT inference against the 73,968-row context, then the
  Odds-Ratio Calibration gate. The gate candidate is the **top unheld product**,
  and `odds = p_candidate / p_do_nothing` is computed on the raw softmax, so the
  gate decision and the emitted recommendation cannot disagree. If every target
  product is already held, the cascade returns `stage2_all_held_hold`.
- **Display distribution**: the 16-class softmax is regraded over
  `{do_nothing} | unheld`, so the NBA Hub chart shows a proper distribution over
  the products the customer does not own. The raw probability is shown alongside
  it. Regrading is invariant for the gate (the normalizer cancels), so the gate is
  always evaluated on the raw ratio.
- **Stage 3**: `GAMMA_LIVE = 0.30` plus action-relevance matching decides between a
  live push and a silent cache update.

---

## Engineering highlights

- **100% native Polars offline pipeline** — no Spark/JVM. Stage 1 engineers the 81
  lag/velocity/bundle/seasonal features; Stage 2 does frequency encoding plus a
  global z-score; Stage 3 builds the uniform context.
- **Strictly uniform context** — 16 classes x 4,623 rows = 73,968 rows, chosen so
  the rarest target class is represented without oversampling. `MANIFEST.json`
  records shapes, per-class counts, seed, source hash, and a content sha256.
- **Top-unheld ORC gate** — the gate scores the best product the customer does not
  already own, so a held 90% product can no longer lend its odds to a 0.9%
  candidate. All-held customers get a clean hold.
- **Session-scoped portfolio** — claims mask a product for the current session
  without touching the stored lag-1 snapshot or the 128-d vector; worker claims use
  an expiring Redis set.
- **Online feature store** — 128-d normalized vectors as 512-byte base64 buffers,
  with transparent Polars fallback on a miss.
- **KV-cached serving** — 4.6 GB attention cache + 121 MB model, served through a
  Triton-compatible gRPC endpoint with an in-process fallback.
- **Reproducible artifacts** — the cache is encoded eagerly (deterministic), and
  every tensor is hashed in `MANIFEST.json`.
- **Ops** — MLflow experiment tracking and model registry, Docker Compose for the
  five-service stack, and a one-command Vast.ai deployment script.
- **Tests** — 91 passed / 1 skipped locally, covering the offline stages, feature
  store, portfolio masking, ORC gate alignment, chart rows, KV-cache parity
  (including `float32` stats and Python `float` SDPA scale), leak-free splits,
  and feature-name resolution.

---

## Measured results

**Hardware:** NVIDIA RTX 3090 (24 GB), CUDA 13.2, PyTorch 2.14.1+cu132.
**Cohort:** 2,000 queries from the temporally held-out May 2016 cohort
(`may2016_eval_cohort.npz`, buyer-enriched at 56.2% buyers / 43.8% non-buyers;
**0 / 2,000** exact feature-row overlap with the 73,968-row `context.pt`).
**Latency:** single-query, `batch = 1`, 50 samples after warmup.

### Executive model benchmark

| Model | MAP@7 | Top-7 Hit Rate | Buyer Top-1 | Cold MAP@7 | Catalog Gini | PSI | p99 latency | Training |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.7805 | 97.5% | **61.0%** | 0.6543 | 0.2647 | **2.0054** | 1.06 ms | 5.6 s |
| **CatBoost** | **0.7961** | 97.6% | 59.4% | **0.6657** | 0.2906 | 2.4604 | **0.56 ms** | 7.5 s |
| RealMLP | 0.7739 | 97.2% | 60.3% | 0.6428 | **0.2528** | 2.4678 | 8.78 ms | 24.9 s |
| TabDPT (KV-cached) | 0.7653 | **98.0%** | **61.0%** | 0.6441 | 0.2619 | 2.1494 | 60.98 ms | **0.0 s (pre-trained)** |

- CatBoost leads on overall MAP@7 (0.7961), Cold MAP@7 (0.6657), and p99 latency (0.56 ms).
- TabDPT (zero training) leads on Top-7 hit rate (98.0%), overall Top-1 accuracy (65.5%), non-buyer hold accuracy (71.2%), MRR (0.8087), and ties LightGBM on Buyer Top-1 (61.0%).
- RealMLP has the most even catalog spread (Gini 0.2528); LightGBM has the lowest PSI (2.0054) and ECE (0.0407).

### Serving acceleration

Same 73,968-row context, same leak-free May 2016 cohort (`n = 2,000`, `0` overlap), rebuilt with `float32` preprocessing stats.

| Metric | Vanilla full forward | KV-cached | Ratio / Delta |
|---|---:|---:|---:|
| Mean latency | 5,697.03 ms | **39.27 ms** | **145.1x faster** |
| p50 latency | 5,698.07 ms | **37.93 ms** | **150.2x faster** |
| p95 latency | 5,728.78 ms | **48.66 ms** | **117.7x faster** |
| p99 latency | 5,731.24 ms | **60.98 ms** | **94.0x faster** |
| Overall MAP@7 | 0.7653 | 0.7653 | **Δ 0.0000** |
| Top-7 Hit Rate | 98.0% | 98.0% | **Δ 0.0%** |

All reported benchmark metrics match identically between Vanilla full forward and KV-cached TabDPT on this held-out cohort (`Δ = 0.0000`). The earlier `0.8138` vs `0.7120` gap was caused by `data_loader.py` leaking verbatim context rows into the evaluation split combined with `bfloat16` GEMM batch-shape non-invariance on exact copies; see [`docs/KV_CACHE_INVESTIGATION.md`](docs/KV_CACHE_INVESTIGATION.md).

### Cascade calibration (KV-cached, May 2016, `n = 5,000`)

Measured with the saved 81-feature LightGBM gatekeeper (`ROC-AUC = 0.8892`), the `float32`-stats `context_kv_cache.pt`, and the production P0.6 unheld ORC gate (`data/benchmark_output/kv_cache_cascade_calibration.json`). True-prevalence bypass is reweighted to the full May 2016 cohort (96.82% non-buyers / 3.18% buyers).

| Operating point | Hold acc | Buyer Top-1 | Overall Top-1 | GPU bypass (sample / reweighted) | Cond. Alert MAP@7 | Uncond. Cached MAP@7 |
|---|---:|---:|---:|---:|---:|---:|
| Cache (`gamma=0.20, theta_n=6.0, theta_c=1.8`) | 84.61% | **54.77%** | 67.84% | 41.78% / 73.19% | 0.8155 | 0.7698 |
| Live (`gamma=0.30, theta_n=6.0, theta_c=1.8`) | **91.14%** | 50.21% | **68.14%** | 55.68% / 87.07% | **0.8232** | 0.7698 |

### Ranking performance and cold start

Cold = `< 90 days` of history; warm = `>= 90 days`.

| Model | Warm MAP@7 | Cold MAP@7 | Overall MAP@7 | Warm MAP@4 | Cold MAP@4 | Overall MAP@4 | NDCG@4 | NDCG@5 | NDCG@7 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.7908 | 0.6543 | 0.7805 | 0.7797 | 0.6386 | 0.7691 | 0.8148 | 0.8236 | 0.8336 | 0.8083 |
| CatBoost | **0.8067** | **0.6657** | **0.7961** | **0.7931** | **0.6423** | **0.7817** | **0.8202** | **0.8307** | **0.8433** | **0.8112** |
| RealMLP | 0.7846 | 0.6428 | 0.7739 | 0.7697 | 0.6234 | 0.7586 | 0.8015 | 0.8164 | 0.8265 | 0.7952 |
| TabDPT (KV-cached) | 0.7752 | 0.6441 | 0.7653 | 0.7530 | 0.6288 | 0.7436 | 0.7908 | 0.8031 | 0.8254 | 0.8087 |
| TabDPT (Vanilla) | 0.7752 | 0.6441 | 0.7653 | 0.7530 | 0.6288 | 0.7436 | 0.7908 | 0.8031 | 0.8254 | 0.8087 |

### Coverage, calibration and distribution

| Model | Recall@3 | Hit Rate@3 | Recall@7 | Hit Rate@7 | Catalog Gini | JS Distance | ECE | Active alerts | Silent alerts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.8598 | **90.4%** | 0.9596 | 97.5% | 0.2647 | **0.5117** | **0.0407** | 63.6% | 36.4% |
| CatBoost | **0.8694** | 90.3% | **0.9642** | 97.6% | 0.2906 | 0.5405 | 0.1148 | 63.6% | 36.4% |
| RealMLP | 0.8344 | 87.3% | 0.9585 | 97.2% | **0.2528** | 0.5432 | 0.0570 | 63.5% | 36.5% |
| TabDPT (KV-cached) | 0.8176 | 89.2% | 0.9588 | **98.0%** | 0.2619 | 0.5260 | 0.0552 | 63.3% | 36.7% |
| TabDPT (Vanilla) | 0.8176 | 89.2% | 0.9588 | **98.0%** | 0.2619 | 0.5260 | 0.0552 | 63.3% | 36.7% |

### Accuracy and latency profile

| Model | Active buyer Top-1 | Non-buyer hold acc | Overall Top-1 | Mean | p50 | p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | **61.0%** | 71.0% | 65.4% | 0.90 ms | 0.89 ms | 1.03 ms | 1.06 ms |
| CatBoost | 59.4% | 69.2% | 63.7% | 0.38 ms | 0.38 ms | 0.41 ms | **0.56 ms** |
| RealMLP | 60.3% | 70.7% | 64.8% | 1.57 ms | 1.26 ms | 1.44 ms | 8.78 ms |
| TabDPT (KV-cached) | **61.0%** | **71.2%** | **65.5%** | 39.27 ms | 37.93 ms | 48.66 ms | 60.98 ms |
| TabDPT (Vanilla) | **61.0%** | **71.2%** | **65.5%** | 5,697.03 ms | 5,698.07 ms | 5,728.78 ms | 5,731.24 ms |

### Feature store

Point lookups (local `fakeredis`, `tests/test_feature_store_latency.py`):
**0.068 ms mean / 0.064 ms p50 / 0.130 ms p99**.

Reproduce the model benchmark:

```bash
python src/benchmark_model/run_benchmark.py --eval-source may2016 --models all --eval-samples 2000 --no-mlflow
```

Artifacts are written to `data/benchmark_output/` (`benchmark_results.json`,
`benchmark_readme.md`).

---

## Quickstart

### 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.14 is what the Docker images and CI use.

### 2. Offline data and model artifacts

```bash
python src/run_pipeline.py --stage all          # Stages 1 -> 2 -> 3
python scripts/train_and_save_lgbm_gatekeeper.py
python scripts/save_model.py                    # model.pt + context_kv_cache.pt
python src/run_pipeline.py --stage sync-redis   # populate the Redis feature store
```

`save_model.py` downloads the `Layer6/TabDPT` weights and encodes the KV-cache.
The measured artifacts are a **121 MB** `model_repo/tabdpt/3/model.pt` and a
**4.6 GB** `data/tensors/context_kv_cache.pt`.

### 3. Run the stack

```bash
python src/triton_grpc_server.py     # gRPC on :8001 (or use NVIDIA Triton)
python src/streaming/event_processor.py
streamlit run src/frontend/app.py    # portal on :8501
```

`USE_FAKE_REDIS` defaults to `true`, so the portal runs standalone without a Redis
server. Set `USE_FAKE_REDIS=false` to share one Redis instance across processes.

To point a local portal at a remote GPU, tunnel the gRPC port and keep the
defaults:

```bash
ssh -N -p <port> root@<gpu-host> -L 8001:localhost:8001
streamlit run src/frontend/app.py
```

---

## Docker

```bash
docker compose up --build
```

| Service | Role |
|---|---|
| `init-model` | Generates `model.pt` and `context_kv_cache.pt` |
| `triton` | Triton Inference Server (gRPC :8001) |
| `redis` | Feature store and event streams |
| `worker` | Streaming event processor |
| `frontend` | Streamlit portal (:8501) |

---

## Tests

```bash
python -m pytest -q
```

Current state: **88 passed** on this machine. The Triton integration test is skipped
automatically when no server is reachable on `localhost:8001`; the feature-store
latency test is skipped when the processed parquet is absent. `ruff check .` and
`ruff format --check .` are clean.

Coverage includes the ORC gate candidate alignment, runtime portfolio masking,
all-held handling, the regraded chart rows, feature-name resolution, the Redis
feature store, and the offline stages.

---

## Repository layout

```
data/
  benchmark_output/      # measured JSON + markdown artifacts
  metadata/              # categorical mappings, normalization stats, gatekeeper
  processed/             # Parquet datasets from Stages 1-2
  tensors/               # context.pt, y.pt, MANIFEST.json, KV-cache
docs/
  OUTSTANDING.md         # open issues and measured facts
  DEPLOYMENT_RUNBOOK.md  # cloud GPU operations
model_repo/tabdpt/       # Triton model repository
scripts/                 # pipeline, benchmark, and serving utilities
src/
  benchmark_model/       # comparative evaluation + MLflow tracking
  features/              # feature store, portfolio state, Polars extractor
  frontend/              # Streamlit portal
  stages/                # offline pipeline stages
  streaming/             # cascade worker
  config.py              # paths, schemas, thresholds
  run_pipeline.py        # pipeline CLI
  triton_grpc_server.py  # standalone Triton-compatible gRPC server
tests/
```

---

## Status

Known gaps and open work are tracked in [`docs/OUTSTANDING.md`](docs/OUTSTANDING.md).
P0.7 (KV-cache parity and benchmark leakage) is resolved and documented in
[`docs/KV_CACHE_INVESTIGATION.md`](docs/KV_CACHE_INVESTIGATION.md); the
benchmark and cascade tables above are regenerated from the leak-free May 2016
holdout cohort with `float32` preprocessing stats.
