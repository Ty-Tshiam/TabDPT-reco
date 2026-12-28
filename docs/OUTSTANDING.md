# TabDPT-reco — Outstanding Work

Handoff document for the next session. Everything below was found/decided in the
previous sessions; items marked **Done** are already committed.

Repo: `C:\Users\ty725\documents\tabdpt-reco`
Branch: `feat/kv-caching-inference` (local commits on top of `main@967daae`, **not pushed**)
Remotes: `origin = Ty-Tshiam/TabDPT-reco` (fork), `upstream = layer6ai-labs/TabDPT-inference`

## Commits (local only)

```
730bc3e fix(serving): invoke TabDPT once per event and own the engine in the cascade
f690bad refactor: standardize the native feature width on 81
44d8c0b chore: remove the legacy inference.py skeleton
20183e0 docs: align README with Stage 3 and honest benchmark provenance
76affa1 chore(ci): make ruff, format, and pytest pass end to end
42d4219 fix(benchmark): remove synthetic TabDPT metrics and require a real backend
79158ca feat(pipeline): make the production context builder Stage 3
```

`main` is itself 3 commits ahead of `origin/main`. Nothing has been pushed.

---

## Done (do not redo)

| Area | What changed |
|---|---|
| Stage 3 | `src/stages/stage3_context_builder.py` is the production 73,968-row context builder. `--stage 3` / `--stage all` run it; `--stage ablation` writes the stratified ~91k sample to `context_stratified.pt`. |
| Reproducibility | `data/tensors/MANIFEST.json` records file + content SHA256, seed, source hash, command. Rebuild verified content-identical. |
| Evaluator | `tabdpt_wrapper.py` raises `TabDPTUnavailableError` instead of returning noise. `evaluator.py` records `status="unavailable"` with no metrics. `run_benchmark.py` computes tables from measured records. |
| CI | `ruff check .` = 0, `ruff format --check .` = 0, `pytest` = **76 passed / 1 skipped**. CI runs on every push with the pinned ruff. |
| Duplication | `src/inference.py` deleted. |
| Feature width | Standardized on **81**; gatekeeper retrained (ROC-AUC 0.8892). |
| Single inference | **7c done:** `process_customer_event` returns `probs_16d`; the frontend reuses it and no longer calls TabDPT twice. |
| Engine ownership | The cascade owns the engine via `get_tabdp_engine()`; the frontend only loads the LightGBM gatekeeper. |
| README | Provenance note added; fabricated TabDPT gini/PSI/latency/Top-4/Cold cells replaced with `— †`. |
| ORC gate | Gate candidate is the top **unheld** product (`odds = p_cand / p_0` on raw); all-15-held returns `stage2_all_held_hold`. |
| Portfolio mask | `src/features/portfolio.py`: session-scoped frontend claims + `acquired:{id}` (1h) for worker events; `update_held_products` deleted. |

---

## P0 — blocks a credible demo

### P0.1 Bring Triton up and materialize artifacts — **Done**
- **Built on an RTX 3090** (cc 8.6, bf16): `data/tensors/context_kv_cache.pt` **4.6 GB** and `model_repo/tabdpt/3/model.pt` **121 MB** via `python src/save_model.py`.
- `tests/test_triton_grpc.py` passes against the live `src/triton_grpc_server.py` on `:8001` (top-1 `pensions`, p=0.1607).
- **Note:** the artifacts are gitignored and exist only on the GPU box; that container has **no persistent volume**, so they are lost on recycle/destroy.

### P0.2 Re-run the full benchmark and regenerate artifacts — **Done**
- **Run (RTX 3090, `may2016`, `n = 2,000`, `0 / 2,000` overlap, `float32`-stats cache):**
  ```bash
  python src/benchmark_model/run_benchmark.py --eval-source may2016 --eval-samples 2000 --models lgbm catboost realmlp tabdpt tabdpt_vanilla --no-mlflow
  ```
- **Artifacts regenerated:** `data/benchmark_output/benchmark_results.json` + `benchmark_readme.md` and `README.md` updated to match.
- **Result:** TabDPT (KV-Cached) and TabDPT (Vanilla) match **identically** across every metric (`MAP@7 = 0.7653`, `Δ = 0.0000`, `Top-7 Hit Rate = 98.0%`, `145.1×` mean / `150.2×` p50 speedup). CatBoost leads overall `MAP@7` (`0.7961`).

### P0.3 Re-run the cascade with the 81-feature gatekeeper — **Done**
- **Run (`scripts/calibrate_cascade_kv.py`, May 2016 `n = 5,000`, `lgbm_gatekeeper.pkl` ROC-AUC `0.8892`, `float32`-stats `context_kv_cache.pt`, P0.6 unheld ORC gate):**
  - Cache (`gamma=0.20, theta_n=6.0, theta_c=1.8`): Hold `84.61%`, Sniper `54.77%`, Bypass `41.78%` sample / **`73.19%` reweighted**, Cond Alert `MAP@7 = 0.8155`.
  - Live (`gamma=0.30, theta_n=6.0, theta_c=1.8`): Hold **`91.14%`**, Sniper `50.21%`, Bypass `55.68%` sample / **`87.07%` reweighted**, Cond Alert `MAP@7 = 0.8232`.
- **Artifact:** `data/benchmark_output/kv_cache_cascade_calibration.json`. Existing thresholds (`gamma=0.20/0.30, theta=6.0/1.8`) hold up cleanly without retuning.

### P0.4 Silent cache: stop overclaiming (or build the reader)
- **Problem:** nothing in production reads `recs:{customer_id}`; only `tests/test_stream_telemetry.py` does. Candidate A is telemetry-only, but the README says "stored for passive retrieval".
- **Also:** `publish_reco()` writes **every** decision to `recs:{customer_id}`, including `stage1_cpu_hold` with `top_7_products: []`.
- **Decision:** the restraint is intentional for a demo; prefer rewording over building a UI.
- **Minimal fix:** skip the cache write for `stage1_cpu_hold` / `stage2_gate1c_hold`; reword the README.
- **Done when:** README no longer claims retrieval that doesn't exist.

### P0.5 Document the buyer-enriched evaluation cohort
- **Problem:** `may2016_eval_cohort.npz` is **43.80% class 0** by construction (`target_buyers = round(5000 * 0.562)` in `scripts/prepare_may2016_data.py`). The real May 2016 cohort is **96.82% non-buyers** (901,842 / 29,611 of 931,453).
- **Consequence:** the reported 42–56% GPU bypass is sample-specific. Reweighted to true prevalence: **73.2%** at γ=0.20 and **87.1%** at γ=0.30.
- **Also:** the gatekeeper is trained on a 43.8% non-buyer pool, so `p_buy` is inflated relative to real odds (~39× in odds terms).
- **Minimal fix:** document the enrichment and report both numbers.
- **Done when:** the README labels the cohort as buyer-enriched and quotes the reweighted bypass.

### P0.6 Fix the ORC gate candidate — **Done**
- **Problem:** `process_customer_event()` gated on the raw argmax, which may be a held product, while the recommendation used the top *unheld* product.
- **Fix (shipped):** candidate = top **unheld** product; `odds_ratio = p_cand / p_0` on the **raw** softmax; all-15-held returns a clean `stage2_all_held_hold`; the cascade now returns both the regraded distribution (`probs_16d`) and the raw one (`probs_raw`).
- **Math note:** regrading over `{do_nothing} | unheld` is a no-op for the ratio (the normaliser cancels). Class 0 must stay in the denominator — dropping it makes the gate fire unconditionally.
- **Tests:** `tests/test_portfolio_gate.py` covers candidate alignment, acquisitions, all-held, live push, and regrade invariants.

### P0.7 KV-cache parity does not hold at production context — **Diagnosed & Fixed (see `docs/KV_CACHE_INVESTIGATION.md`)**
- **Root cause (RTX 3090, 73,968-row context):** Two compounding causes explained the `0.8138` vs `0.7120` gap and `|Δp| = 0.17–0.75`:
  1. `data_loader.py` leaked **2,000 / 2,000** eval rows into TabDPT's full 73,968-row context (plus **749 / 14,800** exact duplicate rows across `train`/`test`).
  2. On exact verbatim copies (`eps = 0`), `bfloat16` cuBLAS GEMM batch-shape non-invariance (`q_proj` `(74,040, 512)` vs `(8, 512)` → `0.0078125`, 1 `bf16` ULP) breaks the razor-sharp `6.09×` self-copy lookup (`max|Δp| = 0.5564` at `eps = 0`, collapsing 45× to `0.0122` at `eps = 1e-4`).
- **Confirmed:** Pure `float32` (`EFFICIENT_ATTENTION`, `73,968` rows) matches to **`max|Δp| = 0.0001` in-context** and **`0.0000` held-out**. Tensor `scale` bug and SDPA backend mismatch are both **ruled out** (`tensor_vs_float_max_diff = 0.0` across all 4 CUDA backends).
- **Shipped fix:** `float32` preprocessing/stats (`bf16` weights retained), Python `float` SDPA scale, `head` dtype match for `use_flash=False`, eager Triton serving (removed `torch.compile`, which flipped a borderline `M=1` argmax), and zero-overlap benchmark splits/guards.
- **Measured post-fix (May 2016 hold-out, `n = 2,000`, 0 overlap):** Vanilla `MAP@7 = 0.7744` vs KV-Cached **`0.7747`** (`+0.0067` vs prior `bf16`-stats `0.7680`), `max|Δp| = 0.0281`, `p95|Δp| = 0.0070`, `argmax_agree = 99.55%`, `M=1` p50 `23.2 ms`, cache `4.85 GB`.
- **Follow-up:** **Done** on the new RTX 3090 (`model.pt` + `context_kv_cache.pt` rebuilt with `float32` stats, 5-model May 2016 benchmark shows `Δ = 0.0000` at `MAP@7 = 0.7653` and `145.1×` mean speedup, cascade calibration verified).

---

## P1 — should land before the demo

### P1.1 Runtime acquired set (do not mutate features) — **Done**
- **Decision:** never update the 128-d feature vector or the lag-1 ground truth on a claim.
- **Implemented:**
  - `src/features/portfolio.py` owns `acquired:{customer_id}` (Redis SET, 1h TTL).
  - Frontend claims are **session-scoped**: `st.session_state["claimed_products"]` only,
    so a page reload unmasks the product and the sidebar stays consistent.
  - Worker `claim_offer` / `product_acquired` events write the Redis set; the sidebar
    and inference both union it.
  - `RedisFeatureStore.update_held_products` **deleted** — it mutated the stored
    lag-1 mask (and therefore drifted from the feature vector).
- **Done when:** a just-claimed product cannot be recommended again in the same session.

### P1.2 README Python version
- README says 3.11/3.12; CI and the local venv are **3.14**.

### P1.3 Train/serve feature parity test
- `stage1_polars_features.py` (training) and `features/extractor.py` (serving) independently implement the 81-feature contract. Nothing asserts they agree.
- **Fix:** one test that runs both on a sample customer and asserts identical names/values.

### P1.4 Repo hygiene
- Still tracked despite `.gitignore`: `mlflow.db`, `catboost_info/*`, `data/tensors/context.pt` + `y.pt` (18.9 MB).
- `src/stages/stage1_spark_features.py` is a legacy leftover.
- Uncommitted/unrelated: `docs/TYLOGO.png`, `docs/TYLOGO_original.png`, `scratch/*` deletions, `scripts/manage_remote_server.sh`, `scripts/setup_remote_docker.sh`, `data/metadata/province_median_incomes.json`.

---

## P2 — after the demo

### P2.1 Silent-cache write policy (downgraded from P0)
- **Why downgraded:** with a static feature vector the cascade is deterministic per customer. A `stage1_cpu_hold` at 10:05 implies a hold at 10:00, so a good reco cannot be replaced by an empty one without feature drift.
- **When it matters:** if features are ever refreshed, or a reader is added.
- **Fix:** write `recs:*` only for `candidate_a_silent_cache` / `candidate_c_live_push`; leave holds alone. Do **not** use `top_7_products` emptiness — the ORC-hold path carries a non-empty list for telemetry.

### P2.2 Recommendation cache keyed on (feature hash, held set)
- **Idea:** with static features the recommendation is deterministic. Cache it and skip Stage 2 when neither the feature vector nor the held set changed. Bigger win than the old double-call.
- **Caveat:** changes the "every event is a fresh inference" demo semantics.

### P2.3 Per-column normalization
- `stage2_encode_normalize.py` uses one global mean/std for all features.

### P2.4 Relevance-aware candidate set + denominator ablation
- Try `unheld ∩ relevant(action)` and `OR = p_cand / (p_0 + Σ p_held)`. Both change θ semantics; treat as experiments.

### P2.5 Fix `*_logits.npz` export
- All files in `data/benchmark_output/` have `held_products = []` (the string `"[]"`), so gate experiments can't be validated from artifacts.

### P2.6 Passive-retrieval UI
- Only if the product wants it. Requires the `recs:*` reader.

---

## Architecture note: fakeredis vs worker delegation

`USE_FAKE_REDIS` defaults to **true** (`src/config.py`). The fake server is a
process-local singleton, so a separate worker process and the Streamlit frontend
**cannot share it**. Consequences:

- The local "no Redis" demo works because the frontend runs the cascade in-process.
- True worker delegation (frontend publishes an event, worker replies) requires
  `USE_FAKE_REDIS=false` + a real Redis, as `docker-compose.yml` already does.
- Today the frontend both runs the cascade **and** `xadd`s to
  `STREAM_CUSTOMER_EVENTS`, so with a live worker the event is processed twice.
  Decide which side owns inference before changing this.

---

## Facts to reuse (measured)

| Fact | Value |
|---|---|
| Feature count | **81** (parquet: 84 cols = 3 non-features + 81) |
| Feature at index 80 | `is_summer_season` (was dropped by `[:80]`) |
| Production context | 73,968 rows = 16 × 4,623, bfloat16, 128 wide |
| Full May 2016 cohort | 931,453 rows; 901,842 non-buyers (96.82%); 29,611 buyers (3.18%) |
| `may2016_eval_cohort.npz` | 5,000 rows; 2,190 non-buyers (43.80%); built at 56.2% buyers |
| Reweighted GPU bypass | 73.2% @ γ=0.20; 87.1% @ γ=0.30 |
| Gatekeeper | 81 features; May 2016 holdout ROC-AUC **0.8892** |
| Old→new gatekeeper drift | mean \|Δp\|=0.0137, Spearman 0.9974, <0.5 pp bypass change |
| Thresholds | `GAMMA_CACHE=0.20`, `GAMMA_LIVE=0.30`, `THETA_NOISY=6.0`, `THETA_CLEAN=1.8` |
| Noisy sinks | `{1, 7, 9, 14, 15}` |

## Cascade semantics

| `p_buy` | ORC gate | relevant? | Outcome |
|---|---|---|---|
| < 0.20 | — | — | CPU hold, GPU skipped (`stage1_cpu_hold`) |
| ≥ 0.20 | fails | — | GPU ran, held (`stage2_gate1c_hold`) |
| 0.20–0.30 | passes | — | GPU ran, silent cache (`candidate_a_silent_cache`) |
| ≥ 0.30 | passes | no | GPU ran, silent cache |
| ≥ 0.30 | passes | yes | live push (`candidate_c_live_push`) |

`process_customer_event` returns `probs_16d` for every regime (None on CPU hold),
so callers never need to re-run Stage 2.

## Verification (must stay green)

```bash
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .
.venv\Scripts\python.exe -m pytest -q
```

Current: `ruff` clean, `format` clean, **91 passed / 1 skipped** (Triton integration).

## Constraints / decisions to respect

- No overengineering; minimal, surgical changes.
- Do not mutate the 128-d feature vector or ground truth on claims.
- Silent cache is intentionally write-only for the demo; fix the wording, don't build a UI unless asked.
- Standardize on 81 features everywhere.
- Every benchmark number must come from a measured run or an artifact; no hardcoded fallbacks.
