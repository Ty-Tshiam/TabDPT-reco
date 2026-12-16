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

### P0.2 Re-run the full benchmark and regenerate artifacts
- **Why:** `data/benchmark_output/benchmark_results.json` has LightGBM `map7=0.7335`; the README says `0.6758`. Neither is verified, and CatBoost/RealMLP have no checked-in artifact.
- **How:**
  ```bash
  python src/benchmark_model/run_benchmark.py --models lgbm catboost realmlp tabdpt tabdpt_vanilla --eval-samples 2000
  ```
- **Done when:** `benchmark_results.json` + `benchmark_readme.md` are regenerated, the LightGBM discrepancy is explained, and every README cell is artifact-backed.

### P0.3 Re-run the cascade with the 81-feature gatekeeper
- **Why:** the gatekeeper was retrained; stored cascade JSONs (`max_scaled_calibration_results.json`, etc.) are slightly stale.
- **Measured drift:** old 80-feature vs new 81-feature gatekeeper: mean |Δp_buy| = 0.0137, Spearman 0.9974, bypass Δ < 0.5 pp, ~1.8% of decisions flip.
- **Done when:** cascade JSONs regenerated and the README cascade table matches.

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

### P0.7 KV-cache parity does not hold at production context
- **Measured (RTX 3090, 73,968-row context, same weights):** in-process `predict_with_cache` vs `model(x_full)` gives max **|Δp| 0.17-0.75** across sampled rows, with argmax flips. The benchmark shows MAP@7 **0.7120 (cached)** vs **0.8138 (vanilla)**.
- **Contradicts:** the former "zero mathematical loss (Δ < 10^-5)" claim and `docs/pr_kv_cache/`. `tests/test_kv_cache.py` only exercises a tiny synthetic model.
- **Ruled out:**
  - Normalisation: the cached `stats` and `forward`'s `clip_outliers`/`normalize_data` match to ~1e-6 after rebuilding the cache eagerly.
  - Cache build: `torch.compile(model.encode_context)` did change the encoding (c3 by 0.41, layer-0 K by 0.81) versus eager, but eager-vs-eager is bit-identical (0.0), and the parity gap persists with an eager cache. `save_model.py` now encodes eagerly.
- **Remaining suspect:** the attention path. Both `forward` and `predict_with_cache` are wrapped in `flash_context` (autocast + forced SDPA backend), but SDPA selects different kernels for a 1-row query versus a 73,969-row sequence. `use_flash=False` is not a usable comparison path (dtype mismatch in `head`).
- **Impact:** the "identical outputs" claim and the vanilla-vs-cached *accuracy* comparison are not citable. Latency is unaffected (36.56 ms vs 6,754 ms on the same run).
- **Decision (demo):** accept the cached path as the deployed model and quote only its measured numbers (MAP@7 0.7120, top-1 55.9%); do not claim parity anywhere. Post-demo: force a single SDPA backend (e.g. `sdpa_kernel([SDPBackend.MATH])`) for both paths and re-check; if that closes the gap, re-calibrate gamma/theta because cached outputs would change.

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

Current: `ruff` clean, `format` clean, **87 passed / 1 skipped** (Triton integration).

## Constraints / decisions to respect

- No overengineering; minimal, surgical changes.
- Do not mutate the 128-d feature vector or ground truth on claims.
- Silent cache is intentionally write-only for the demo; fix the wording, don't build a UI unless asked.
- Standardize on 81 features everywhere.
- Every benchmark number must come from a measured run or an artifact; no hardcoded fallbacks.
