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

## Measured results

**Hardware:** NVIDIA RTX 3090 (24 GB), driver 580.159.03, CUDA 13.0,
PyTorch 2.14.1+cu130.
**Cohort:** 2,000 evaluation samples drawn from the 73,968-row context.
**Latency:** single-query, `batch = 1`, 50 samples after warmup.

| Model | MAP@7 | Top-1 | Buyer Top-1 | p99 latency |
|---|---:|---:|---:|---:|
| LightGBM | 0.6677 | 51.2% | 50.4% | 2.25 ms |
| CatBoost | 0.6455 | 48.9% | 47.4% | 0.48 ms |
| RealMLP | 0.6374 | 47.2% | 45.8% | 5.69 ms |
| **TabDPT (KV-cached)** | **0.7120** | **55.9%** | **54.9%** | **56.76 ms** |

TabDPT single-query latency, KV-cached: **36.56 ms mean / 34.39 ms p50 /
48.52 ms p95 / 56.76 ms p99** on the recorded run. An earlier identical run
measured 22.94 / 20.85 / 27.61 / 28.26 ms, so treat single-query latency as
roughly **23-37 ms** depending on GPU clocks.

Serving acceleration, same 73,968-row context: a full forward pass (re-encoding
the context for every query) measures **6,754 ms** mean versus **36.56 ms** for the
KV-cached path on the same run (about 185x; 295x on the faster cached run). The two
paths are **not** numerically identical at this context size; see
`docs/OUTSTANDING.md` P0.7.

Feature-store point lookups (local `fakeredis`, `tests/test_feature_store_latency.py`):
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
