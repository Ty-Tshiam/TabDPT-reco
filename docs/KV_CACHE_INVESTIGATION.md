# TabDPT KV-Cache Parity Investigation (P0.7)

**Date:** 2026-12-27  
**Hardware:** NVIDIA GeForce RTX 3090 (24,576 MiB, compute capability 8.6), PyTorch `2.14.1+cu130`, CUDA `13.0`, Python `3.12.16` (remote), Python `3.14` / PyTorch `2.14.0+cpu` (local CI/tests)  
**Model:** `Layer6/TabDPT` (`tabdpt1_3.safetensors`, 32 layers, `ninp=512`, `nhead=8`, `n_thinking_rows=64`, `clip_sigma=8.0`, `base_len=64`, `max_len=1,048,576`)  
**Production context:** `data/tensors/context.pt` (`73,968 × 128`, stored as `bfloat16`; 81 active features, 16 balanced classes × 4,623 rows)  
**Held-out cohort:** `data/processed/may2016_eval_cohort.npz` (`5,000` May 2016 rows; **0 / 5,000** exact feature-row overlap with `context.pt`)

---

## Executive Summary

1. **The KV-cache math is correct.** In pure `float32` (`EFFICIENT_ATTENTION`, `n_ctx = 73,968`), `encode_context` + `predict_with_cache` matches the full sequence forward pass `model(x_full, y_ctx, is_cls=True)` to **`max|Δp| = 0.0001` on in-context exact copies** and **`0.0000` on held-out May 2016 rows**.
2. **Why did the benchmark show `MAP@7 = 0.8138` (Vanilla) vs `0.7120` (KV-Cached) and `|Δp| = 0.17–0.75`?** Two issues stacked together:
   - **Evaluation data leakage in `data_loader.py`:** `prepare_benchmark_datasets()` split `context.pt` 80/20, while `TabDPTRecommender` always loaded all `73,968` rows of `context.pt` / `context_kv_cache.pt`. As a result, **2,000 / 2,000** evaluation rows were verbatim copies inside TabDPT's context (and even for tree/MLP baselines, **749 / 14,800** row-split test rows had exact duplicate feature vectors inside `X_train`, since `context.pt` contains `71,558` unique `X` rows out of `73,968`).
   - **`bfloat16` GEMM batch-shape non-invariance on exact duplicates:** On Layer 0, `enc_diff = 0.0` and `layernorm_diff = 0.0`, but running `q_proj` (`Linear(512, 512)`) in `bfloat16` at shape `(74,040, 512)` vs `(8, 512)` introduces a **1-ULP difference (`0.0078125`)** strictly from cuBLAS tiling/reduction order (vs `4.77e-07` in `float32`). In `model(x_full)`, an exact-copy query and its matching context row pass through the **same** `(74,040, 512)` GEMM (`exact_q_full_vs_ctx_diff = 0.0`), preserving a razor-sharp self-copy shortcut boosted by the `6.09×` attention temperature scaling (`scale = 0.7617` at `eval_pos = 74,032`) and amplified across layers 28–31 (`self_attn_w` at layer 31: `0.0796` full vs `0.0493` cached). Adding just **`eps = 1e-4`** noise drops `max|Δp|` 45× from **`0.5564 → 0.0122`**.
3. **Both prior top suspects are ruled out:**
   - **Tensor `scale` argument bug:** **Ruled out.** Direct `F.scaled_dot_product_attention` probes show `tensor_vs_float_max_diff = 0.0` across all four CUDA SDPA backends (`FLASH_ATTENTION`, `EFFICIENT_ATTENTION`, `MATH`, `CUDNN_ATTENTION`) and shapes (`q_len ∈ {1, 8, 74,032}`, `kv_len = 74,032`).
   - **SDPA backend mismatch across `q_len`:** **Ruled out as primary cause.** Forcing the same backend on `full`, `encode_context`, and `forward_query` still leaves `max|Δp| = 0.58–0.76` on exact duplicates (and `0.003–0.010` on held-out queries).
4. **Independent bugs found and fixed:**
   - **`bfloat16` preprocessing distortion:** Computing `clip_outliers`/`normalize_data` statistics over `73,968` rows in `bfloat16` collapsed **15** of 81 active columns to `c3_min == c3_max` (including `employee_index`, col 0) and shifted 22 of 81 columns by `> 0.1`. Moving preprocessing and stored `stats` to `float32` cuts collapsed columns down to **3** genuinely constant columns, restores held-out May 2016 `MAP@7` from **`0.7680 → 0.7747` (`+0.0067`)**, and cuts held-out `p95|Δp|` from **`0.0108 → 0.0070`** with **no latency or VRAM penalty** (`23.2 ms`, `4.85 GB` KV cache).
   - **`torch.compile(predict_with_cache)` drift in Triton serving:** Eager vs compiled drifted up to `max|Δp| = 0.0038` on `M = 1` (flipping a borderline argmax, class 6 vs 8) and `0.0140` on `M = 8`. Serving now runs eagerly.
   - **`self.head(src.float())` dtype crash with `use_flash=False` on `bfloat16` models:** Fixed by casting `head` input to `self.head[0].weight.dtype`.
   - **Data leakage in benchmarking:** Fixed via feature-hash group splitting in `prepare_benchmark_datasets()`, a verified zero-overlap `load_may2016_eval_cohort()`, `--eval-source {auto,may2016,context_split}` in `run_benchmark.py`, and leakage guards in `TabDPTRecommender.fit()`.

---

## Ruled-Out Hypotheses

### 1. Direct SDPA `scale` Tensor vs Python `float` Probe (RTX 3090)

| Shape `(q_len, kv_len)` | Backend | `tensor_vs_float_max_diff` | `tensor_vs_none_max_diff` | `out_std_float` | `out_std_none` |
|---|---|---:|---:|---:|---:|
| `(1, 74,032)` | `FLASH_ATTENTION` | `0.0` | `1.9418` | `0.6314` | `0.00568` |
| `(1, 74,032)` | `EFFICIENT_ATTENTION` | `0.0` | `1.9418` | `0.6314` | `0.00568` |
| `(1, 74,032)` | `MATH` | `0.0` | `1.9418` | `0.6314` | `0.00568` |
| `(1, 74,032)` | `CUDNN_ATTENTION` | `0.0` | `1.9418` | `0.6315` | `0.00568` |
| `(8, 74,032)` | All 4 backends | `0.0` | `3.1978` | `0.5718` | `0.00627` |
| `(74,032, 74,032)` | `FLASH` / `EFFICIENT` / `CUDNN` | `0.0` | `5.1425` | `0.5675` | `0.00607` |

*(For `(74,032, 74,032)` under `MATH`, skipped by the OOM guard.)*  
Setting `scale=None` (`0.125` instead of `0.7617`) destroys attention sharpness (`std: 0.63 → 0.0057`), confirming the custom scale tensor **is** honored by every CUDA backend. (We still pass Python `float` computed in `float32` as API hygiene, avoiding `bf16` rounding of `eval_pos = 74,032 → 74,240`.)

### 2. Eager Determinism & SDPA Backend Pinning (`n_ctx = 4,096` and `73,968`)

- Eager `encode_context` self-determinism across two runs at `n_ctx = 73,968`: `max|ΔK| = 0.0`, `max|ΔV| = 0.0`, `max|Δstats| = 0.0`.
- At `n_ctx = 4,096` (`bf16` weights, exact-copy queries, compared vs `full` with the **same** backend):
  - `FLASH_ATTENTION`: `max|Δp| = 0.5847` (`scale=None`: `0.0123`)
  - `EFFICIENT_ATTENTION`: `max|Δp| = 0.5901` (`scale=None`: `0.0107`)
  - `MATH`: `max|Δp| = 0.5817` (`scale=None`: `0.0112`)
  - `CUDNN_ATTENTION`: `max|Δp| = 0.5766` (`scale=None`: `0.0158`)

Notice that disabling attention temperature scaling (`scale=None`) collapses the gap even under `bfloat16`, confirming the `6.09×` sharpening amplifies tiny `bf16` query differences.

---

## Root-Cause Evidence

### 1. Exact Layer-0 Divergence Point (`n_ctx = 73,968`, `bf16` weights, `fp32` stats)

| Stage / Check | `max\|Δ\|` |
|---|---:|
| Post-`enc_norm` (`full[73,968:]` vs `query`) | `0.0` |
| Post-Layer-0 `attn_norm` (`LayerNorm`) | `0.0` |
| `q_proj` GEMM only (`(74,040, 512)` vs `(8, 512)` on identical `h`) in `bf16` | **`0.0078125`** (1 `bf16` ULP) |
| `q_proj` GEMM only in `float32` | **`4.77e-07`** (16,000× smaller) |
| Exact copy alignment in `full`: `q_full[qry]` vs `q_full[ctx_match]` | **`0.0`** |
| Exact copy alignment in `cache`: `q_qry` vs `q_full[ctx_match]` | **`0.0078125`** |

### 2. Layer Amplification & Self-Copy Attention Mass (`n_ctx = 73,968`, `bf16` weights)

| Layer | `max\|Δq\|` | `wf` (full self-attn) | `wc` (cached self-attn) | `max\|Δsrc_q\|` | `ctx_drift` |
|---:|---:|---:|---:|---:|---:|
| 0 | `0.0078` | `0.0000` | `0.0000` | `0.0156` | `0.0000` |
| 10 | `0.0312` | `0.0001` | `0.0001` | `0.0312` | `0.0000` |
| 25 | `0.2299` | `0.0109` | `0.0103` | `0.0471` | `0.0000` |
| 28 | `0.4434` | `0.0412` | `0.0454` | `0.2642` | `0.0000` |
| 29 | `1.4785` | `0.0455` | `0.0453` | `0.4834` | `0.0000` |
| 30 | `2.4414` | `0.0319` | `0.0312` | `0.3945` | `0.0000` |
| 31 | `2.1641` | **`0.0796`** | **`0.0493`** | **`1.3691`** | `0.0000` |

`ctx_drift` is strictly `0.0000` at every layer—context encoding is unaffected.

### 3. Perturbation Cliff (`x_qry = x_ctx[i] + eps * N(0,1)`, `n_ctx = 73,968`, `bf16` + `fp32` stats)

| `eps` | `max\|Δp\|` | `mean\|Δp\|` | Argmax match | `mean_max_p` (full) | `mean_max_p` (cache) |
|---:|---:|---:|---:|---:|---:|
| `0.0` (exact copy) | **`0.5564`** | `0.0214` | `75%` | `0.5554` | `0.4806` |
| `0.0001` | **`0.0122`** | `0.0010` | `88%` | `0.4748` | `0.4723` |
| `0.001` | **`0.0053`** | `0.0006` | `100%` | `0.4197` | `0.4192` |
| `0.005` | `0.0031` | `0.0004` | `100%` | `0.2628` | `0.2621` |
| `0.01` | `0.0050` | `0.0004` | `100%` | `0.2046` | `0.2046` |
| `0.05` | `0.0024` | `0.0005` | `100%` | `0.2142` | `0.2140` |
| `0.1` | `0.0053` | `0.0004` | `100%` | `0.1867` | `0.1858` |

### 4. Pure `float32` Parity Across Context Lengths

| `n_ctx` | Backend | In-context exact-copy `max\|Δp\|` | Held-out May 2016 `max\|Δp\|` |
|---:|---|---:|---:|
| `4,096` | `MATH` | `0.000238` | `0.000002` |
| `16,384` | `EFFICIENT_ATTENTION` | `0.000063` | `0.000001` |
| `73,968` | `EFFICIENT_ATTENTION` | **`0.0001`** | **`0.0000`** |

### 5. Note on `held_out` Single-Row `bf16` Sensitivity

During the initial native sweep at `n_ctx = 73,968`, May 2016 row 0 (a rare-class borderline row with `min L_inf` distance `3.48` after `bf16` preprocessing and `max_p ≈ 0.21`) jumped to `max|Δp| = 0.2096` in one `bf16`-stats custom full-forward call vs `0.0129` in the native call (`nat_cache_vs_cus_cache = 0.0`). On the full 2,000-row May 2016 benchmark (below), **no row** exceeded `max|Δp| = 0.0297` (baseline `bf16`) or `0.0281` (`fp32` stats).

---

## Option (a) vs Option (b) Comparison (`n_ctx = 73,968`, RTX 3090)

We evaluated both precision options (**Option a**) and SDPA backend pinning (**Option b**) side by side. Note that `MAP@7` below is **raw 16-class `MAP@7`** (unmasked over classes 0–15) computed directly from model probabilities for apples-to-apples comparison across ablations.

### Ablation Matrix (Single-Query Latency, Cache Size, and 2,000-Row Accuracy)

| Configuration | KV Cache | `M=1` p50 | Leaked `dl_2000` `full` vs `cache` `max\|Δp\|` | Disjoint `may_2000` `full` vs `cache` `max\|Δp\|` | `dl_2000` Cached `MAP@7` / `ECE` | **Held-out `may_2000` Cached `MAP@7` / `ECE`** |
|---|---:|---:|---:|---:|---:|---:|
| Baseline `bf16w + bf16s` (`default` SDPA) | `4.85 GB` | `23.1 ms` | `0.7558` (8-row) / `0.9420` (2k) | `0.0098` (8-row) / `0.0297` (2k) | `0.6958` / `0.0322` | `0.7679` / `0.0546` |
| `bf16w + bf16s + float scale` | `4.85 GB` | `23.2 ms` | `0.7558` (8-row) | `0.0098` (8-row) | `0.6958` / `0.0322` | `0.7679` / — |
| **Option (b):** `bf16w + bf16s`, pin `FLASH` | `4.85 GB` | `23.4 ms` | `0.7558` (8-row) | `0.0098` (8-row) | `0.6958` / `0.0322` | `0.7679` / — |
| **Option (b):** `bf16w + bf16s`, pin `EFFICIENT` | `4.85 GB` | `122.8 ms` | `0.7059` (8-row) | `0.0050` (8-row) | `0.6924` / `0.0319` | `0.7680` / — |
| **Option (b):** `bf16w + bf16s`, pin `CUDNN` | `4.85 GB` | `23.6 ms` | `0.7333` (8-row) | `0.0065` (8-row) | — | — |
| **Option (b):** `enc=FLASH`, `qry=MATH` | `4.85 GB` | `51.3 ms` | `0.7538` (8-row) | `0.0044` (8-row) | — | — |
| **Option (b):** `enc=EFFICIENT`, `qry=MATH` | `4.85 GB` | `51.7 ms` | `0.7029` (8-row) | `0.0072` (8-row) | — | — |
| **Option (a1) — Adopted:** `bf16w + fp32s + float scale` | **`4.85 GB`** | **`23.2 ms`** | `0.5564` (8-row) / `0.8435` (2k) | `0.0091` (8-row) / **`0.0281`** (2k) | `0.6970` / `0.0475` | **`0.7747` / `0.0745`** |
| **Option (a2):** `fp32w + autocast(bf16) + fp32s` (`k` fp32) | `7.28 GB` | `40.6 ms` | `0.4661` (8-row) | `0.0063` (8-row) | `0.6980` / `0.0474` | `0.7727` / — |
| **Option (a2'):** `fp32w + autocast(bf16) + fp32s` (`bf16` KV) | `4.85 GB` | `49.6 ms` | `0.8230` (2k) | `0.0299` (2k) | `0.6980` / `0.0474` | `0.7727` / `0.0703` |
| **Option (a3):** `pure_fp32 + EFFICIENT_ATTENTION` | `9.70 GB` | `419.4 ms` | **`0.0001`** (8-row) | **`0.0000`** (8-row) | `0.7608` / `0.1230` | `0.7735` / — |

### `torch.compile(predict_with_cache)` & Batch-Size (`M`) Sensitivity

| Comparison | `max\|Δp\|` | `mean\|Δp\|` | Argmax match |
|---|---:|---:|---:|
| Eager vs `torch.compile(predict_with_cache)` (`M = 1`) | `0.0038` | `0.0008` | `0/1` (borderline flip: 6 vs 8 at `max_p = 0.2598`) |
| Eager vs `torch.compile(predict_with_cache)` (`M = 8`) | `0.0140` | `0.0008` | `8/8` (`100%`) |
| `M = 1` vs `M = 64` held-out (`bf16w + fp32s`, 64 rows) | `0.0116` | — | `63/64` (`98.44%`) |
| `M = 1` vs `M = 64` held-out (`fp32w + ac + fp32s + bf16kv`, 64 rows) | `0.0082` | — | `64/64` (`100%`) |

### Native Post-Fix Verification (`TabDPTModel`, `n_ctx = 73,968`, RTX 3090)

Verified directly through `model.encode_context`, `model.predict_with_cache`, and `model(x_full)`:
- **Encode time:** `6.06 s` | **KV cache:** `4.85 GB` (`4,851,761,152` bytes) | **Stats dtype:** `torch.float32`
- **Single-query latency (`M = 1`, 50 iters):** `mean = 23.22 ms`, `p50 = 23.21 ms`, `p95 = 23.31 ms`, `p99 = 23.32 ms`
- **Collapsed active columns (`c3_min == c3_max`):** reduced from `15` (`bf16` stats) to `3` (column 11 is strictly constant `std = 0.0`, and 2 additional active columns collapse to a single value under `8σ` masking in `float32`).
- **GPU `use_flash` smoke test (final `model.py`, `bfloat16` weights, `n_ctx = 512`):** `use_flash=True` (`finite=True, max|Δp|=0.002601`), `use_flash=False` (`finite=True, max|Δp|=0.007880`, no longer crashes on `self.head`).
- **Disjoint May 2016 (`n = 2,000`, 0 overlap):**
  - Vanilla: `MAP@7 = 0.7744`, `Hit Rate@7 = 97.20%`, `overall_top1 = 66.20%`, `non_buyer_acc = 70.18%`, `buyer_top1 = 63.06%`, `ECE = 0.0743`
  - KV-Cached: `MAP@7 = 0.7747`, `Hit Rate@7 = 97.20%`, `overall_top1 = 66.25%`, `non_buyer_acc = 69.95%`, `buyer_top1 = 63.33%`, `ECE = 0.0745`
  - Agreement: **`max|Δp| = 0.0281`**, **`mean|Δp| = 0.00047`**, **`p95|Δp| = 0.0070`**, **`argmax_agree = 99.55%` (`1,991 / 2,000`)**
- **Leaked `dl_2000` (`n = 2,000`, 100% verbatim in `context.pt`):**
  - Vanilla: `MAP@7 = 0.8022`, `ECE = 0.1472`
  - KV-Cached: `MAP@7 = 0.6970`, `ECE = 0.0475` (`max|Δp| = 0.8435`, `argmax_agree = 73.35%`)

---

## Decision & Trade-Offs

**Adopted fix:** **Option (a1) — `bfloat16` weights + `float32` preprocessing/stats + Python `float` SDPA scale + eager serving (no `torch.compile`)**.

- Matches `pure_fp32_eff` on genuine held-out May 2016 (`0.7747` vs `0.7735`) at **18× lower latency** (`23.2 ms` vs `419.4 ms`) and **half the VRAM** (`4.85 GB` vs `9.70 GB`).
- Beats the previous `bf16`-stats production cache by **`+0.0067` `MAP@7`** on held-out May 2016 (`0.7680 → 0.7747`) and tightens held-out `p95|Δp|` by **35%** (`0.0108 → 0.0070`).
- **Residual limitation (honest caveat):** Under `bfloat16` weights, *exact verbatim duplicates* of context rows (`eps = 0`) still diverge vs `model(x_full)` due to cuBLAS `bfloat16` GEMM batch-shape non-invariance. If strict parity on exact in-context duplicates is ever required, switch to `pure_fp32` (`9.70 GB` KV cache, `419 ms` latency).
- **Operational follow-up:** **Completed on a fresh RTX 3090 (`torch 2.14.1+cu132`, CUDA `13.2`):** see the end-to-end validation section below.

---

## End-to-End Post-Fix Validation (New RTX 3090, Leak-Free May 2016)

1. **Artifacts rebuilt (`python src/save_model.py --force`):** `data/tensors/context_kv_cache.pt` (`4.6G`, `stats_dtypes = ['torch.float32']`) and `model_repo/tabdpt/3/model.pt` (`121M`).
2. **Full 5-model leak-free benchmark (`run_benchmark.py --eval-source may2016 --eval-samples 2000 --models lgbm catboost realmlp tabdpt tabdpt_vanilla --no-mlflow`):**
   - Overlap check: **`0 / 2,000`** exact feature-row overlap with `context.pt`.
   - **`TabDPT (KV-Cached)` vs `TabDPT (Vanilla Full-Forward)`:** **identical across every reported metric** (`MAP@7 = 0.7653`, `Δ = 0.0000`, `Top-7 Hit Rate = 98.0%`, `Warm/Cold MAP@7 = 0.7752 / 0.6441`, `Buyer Top-1 = 61.0%`, `Non-Buyer Hold = 71.2%`, `Overall Top-1 = 65.5%`, `ECE = 0.0552`, `MRR = 0.8087`) at **`145.1×` mean speedup** (`39.27 ms` vs `5,697.03 ms`) / **`150.2×` p50 speedup** (`37.93 ms` vs `5,698.07 ms`).
   - **5-model context (`may2016`, `n = 2,000`):** CatBoost leads `MAP@7` (`0.7961`, `0.56 ms` p99); LightGBM is #2 (`0.7805`, lowest `ECE = 0.0407` and `PSI = 2.0054`); RealMLP is #3 (`0.7739`, lowest `Gini = 0.2528`); TabDPT leads `Top-7 Hit Rate` (`98.0%`), `Overall Top-1` (`65.5%`), `Non-Buyer Hold` (`71.2%`), and ties LightGBM on `Buyer Top-1` (`61.0%`) with zero training.
   - Artifacts saved to `data/benchmark_output/benchmark_results.json` and `data/benchmark_output/benchmark_readme.md`.
3. **Production cascade calibration (`scripts/calibrate_cascade_kv.py`, May 2016 `n = 5,000`, saved 81-feature `lgbm_gatekeeper.pkl` ROC-AUC `0.8892`, P0.6 unheld ORC gate):**
   - `5,000` KV-cached queries completed in `3.24 s`.
   - **Cache (`gamma=0.20, theta_n=6.0, theta_c=1.8`):** Hold `84.61%`, Buyer Top-1 `54.77%`, Overall Top-1 `67.84%`, GPU bypass `41.78%` sample / **`73.19%` reweighted**, Cond Alert `MAP@7 = 0.8155`, Uncond Cached `MAP@7 = 0.7698`.
   - **Live (`gamma=0.30, theta_n=6.0, theta_c=1.8`):** Hold **`91.14%`**, Buyer Top-1 `50.21%`, Overall Top-1 `68.14%`, GPU bypass `55.68%` sample / **`87.07%` reweighted**, Cond Alert `MAP@7 = 0.8232`, Uncond Cached `MAP@7 = 0.7698`.
   - Saved to `data/benchmark_output/kv_cache_cascade_calibration.json`.
4. **Live Triton gRPC parity (`src/triton_grpc_server.py` eager vs in-process `predict_with_cache`):**
   - `tests/test_triton_grpc.py` passed (`Top-1 = pensions`, `p = 0.1563`).
   - Across 8 real May 2016 queries: **`max_dp = 0.00000000`**, **`mean_dp = 0.00000000`**, **`argmax_agree = 1.0000`**.

---

## Changes Included in This PR

1. **`src/TabDPT-inference/src/tabdpt/model.py`**: Compute preprocessing clipping/normalization and stored `stats` strictly in `float32` in `forward`, `encode_context`, and `predict_with_cache`; compute attention `beta` in `float32` and pass Python `float` `scale` to SDPA; match `self.head` input dtype to `self.head[0].weight.dtype` so `use_flash=False` works on `bfloat16` models.
2. **`src/save_model.py`, `scripts/build_kv_cache.py`**: Keep context tensors in `float32` entering `encode_context`.
3. **`src/triton_grpc_server.py`, `model_repo/tabdpt/3/model.py`**: Remove `torch.compile(predict_with_cache)` (run eagerly) and keep incoming query tensors in `float32` entering `predict_with_cache`.
4. **`src/benchmark_model/data_loader.py`**:
   - Add `compute_row_overlap_count()` and `load_may2016_eval_cohort()` (verifies zero exact row overlap against `context_X`).
   - Group rows by exact `float32` feature-row hash before splitting in `prepare_benchmark_datasets()` so duplicate feature vectors never span `X_train` and `test_cohort` (fixes the `749 / 14,800` cross-split duplicate leak).
5. **`src/benchmark_model/models/tabdpt_wrapper.py`**:
   - Block evaluating a precomputed full-context `KV_CACHE` against a strict subset split (`ValueError` unless `allow_context_leakage=True`).
   - Slice Vanilla TabDPT's context strictly to `(X, y)` when `fit()` receives a split subset.
   - Pass context and query tensors in `float32` so `TabDPTModel` applies `float32` preprocessing cleanly.
6. **`src/benchmark_model/run_benchmark.py`**: Add `--eval-source {auto,may2016,context_split}` (defaults to `may2016` when present) and enforce a hard zero-overlap leakage assertion before evaluation.
7. **`scripts/diagnose_kv_cache.py`, `scripts/diagnose_root_cause.py`**: Reproducible standalone diagnostic scripts used for Phases 0–3 and root-cause verification.
8. **`tests/test_kv_cache.py`, `tests/test_benchmark.py`**: Regression tests covering `float32` stats preventing `bf16` collapse, Python `float` SDPA scale, zero duplicate leakage across splits, May 2016 zero-overlap check, and `TabDPTRecommender` leakage guards.
