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
- **Tests** — 88 passed on this machine, covering the offline stages, feature
  store, portfolio masking, ORC gate alignment, chart rows, and feature-name
  resolution.

---

## Measured results

**Hardware:** NVIDIA RTX 3090 (24 GB), driver 580.159.03, CUDA 13.0,
PyTorch 2.14.1+cu130.
**Cohort:** 2,000 evaluation samples drawn from the 73,968-row context.
**Latency:** single-query, `batch = 1`, 50 samples after warmup.

### Executive model benchmark

| Model | MAP@7 | Top-7 Hit Rate | Buyer Top-1 | Cold MAP@7 | Catalog Gini | PSI | p99 latency | Training |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.6677 | 95.9% | 50.4% | 0.8508 | 0.1668 | 0.1100 | 2.25 ms | 4.7 s |
| CatBoost | 0.6455 | 94.6% | 47.4% | 0.8317 | **0.1460** | 0.1869 | **0.48 ms** | 7.1 s |
| RealMLP | 0.6374 | 95.0% | 45.8% | 0.8410 | 0.1506 | **0.0985** | 5.69 ms | 17.2 s |
| **TabDPT (KV-cached)** | **0.7120** | **97.8%** | **54.9%** | **0.8704** | 0.1717 | 0.1195 | 56.76 ms | **0.0 s (pre-trained)** |

- TabDPT leads on MAP@7 (0.7120) and Top-7 hit rate (97.8%).
- CatBoost has the most even catalog spread (Gini 0.1460); RealMLP has the lowest
  PSI (0.0985) against the training class distribution.

### Serving acceleration

Same 73,968-row context, same cohort.

| Metric | Vanilla full forward | KV-cached | Ratio |
|---|---:|---:|---:|
| Mean latency | 6,754.46 ms | **36.56 ms** | **184.8x** |
| p50 latency | 6,764.88 ms | **34.39 ms** | 196.7x |
| p95 latency | 6,771.85 ms | **48.52 ms** | 139.6x |
| p99 latency | 6,773.58 ms | **56.76 ms** | 119.3x |

The cached path measured 22.94 ms mean / 28.26 ms p99 on an earlier identical run,
so treat single-query latency as roughly **23-37 ms** depending on GPU clocks.

> The vanilla and KV-cached paths are **not numerically identical** at this
> context size (MAP@7 0.8138 vs 0.7120). Compare latency here, not accuracy; see
> `docs/OUTSTANDING.md` P0.7.

### Ranking performance and cold start

Cold = `< 90 days` of history; warm = `>= 90 days`.

| Model | Warm MAP@7 | Cold MAP@7 | Overall MAP@7 | Warm MAP@4 | Cold MAP@4 | Overall MAP@4 | NDCG@4 | NDCG@5 | NDCG@7 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.6562 | 0.8508 | 0.6677 | 0.6343 | 0.8408 | 0.6465 | 0.6947 | 0.7141 | 0.7389 | 0.6677 |
| CatBoost | 0.6338 | 0.8317 | 0.6455 | 0.6111 | 0.8258 | 0.6238 | 0.6738 | 0.6940 | 0.7190 | 0.6455 |
| RealMLP | 0.6245 | 0.8410 | 0.6374 | 0.6002 | 0.8348 | 0.6141 | 0.6653 | 0.6859 | 0.7137 | 0.6374 |
| **TabDPT (KV-cached)** | 0.7021 | 0.8704 | **0.7120** | 0.6836 | 0.8671 | 0.6945 | 0.7413 | 0.7590 | 0.7774 | **0.7120** |

### Coverage, calibration and distribution

| Model | Recall@3 | Hit Rate@3 | Recall@7 | Hit Rate@7 | Catalog Gini | JS Distance | ECE | Active alerts | Silent alerts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.7707 | 77.1% | 0.9589 | 95.9% | 0.1668 | 0.1397 | 0.0301 | 93.0% | 7.0% |
| CatBoost | 0.7509 | 75.1% | 0.9461 | 94.6% | 0.1460 | 0.1818 | 0.0780 | 91.5% | 8.5% |
| RealMLP | 0.7472 | 74.7% | 0.9499 | 95.0% | 0.1506 | 0.1322 | **0.0134** | 92.5% | 7.5% |
| **TabDPT (KV-cached)** | **0.8219** | **82.2%** | **0.9781** | **97.8%** | 0.1717 | 0.1454 | 0.0661 | 92.3% | 7.7% |

### Accuracy and latency profile

| Model | Active buyer Top-1 | Non-buyer hold acc | Overall Top-1 | Mean | p50 | p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 50.4% | 64.8% | 51.2% | 1.07 ms | 0.97 ms | 1.20 ms | 2.25 ms |
| CatBoost | 47.4% | 71.2% | 48.9% | 0.35 ms | 0.35 ms | 0.39 ms | **0.48 ms** |
| RealMLP | 45.8% | 67.2% | 47.1% | 1.47 ms | 1.29 ms | 1.39 ms | 5.69 ms |
| **TabDPT (KV-cached)** | **54.9%** | 70.4% | **55.9%** | 36.56 ms | 34.39 ms | 48.52 ms | 56.76 ms |

### Feature store

Point lookups (local `fakeredis`, `tests/test_feature_store_latency.py`):
**0.068 ms mean / 0.064 ms p50 / 0.130 ms p99**.

Reproduce the model benchmark:

```bash
python src/benchmark_model/run_benchmark.py --models all --eval-samples 2000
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
Notably: KV-cache parity with the reference full forward is under investigation at
production context size (P0.7), and cascade hold/alert metrics have not been
re-measured against the current artifacts, so they are intentionally not quoted
here.
