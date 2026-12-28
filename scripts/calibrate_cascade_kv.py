"""Re-evaluate the production 3-stage cascade on May 2016 using the KV-cached model.

Uses:
- data/tensors/context_kv_cache.pt + model_repo/tabdpt/3/model.pt (fp32 stats)
- data/metadata/lgbm_gatekeeper.pkl (81-feature gatekeeper)
- data/processed/may2016_eval_cohort.npz (5,000 queries, 0 overlap with context.pt)
- Exact P0.6 ORC gate semantics: candidate = top UNHELD product in classes 1..15;
  odds_ratio = p_cand / (p_0 + 1e-9) on raw softmax probabilities.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABDPT_SRC = PROJECT_ROOT / "src" / "TabDPT-inference" / "src"
for p in (PROJECT_ROOT, TABDPT_SRC):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from tabdpt.model import TabDPTModel

from src.benchmark_model.data_loader import load_context_data, load_may2016_eval_cohort
from src.benchmark_model.metrics import compute_map_at_k
from src.config import (
    DATA_DIR,
    INDEX_TO_TARGET,
    KV_CACHE,
    LGBM_GATEKEEPER_PATH,
    MODEL_ARTIFACT,
    MODEL_CONFIG,
    SELECTED_15_TARGETS,
)

NOISY_SINKS = {1, 7, 9, 14, 15}


def _rank_unheld(probs_row: np.ndarray, held: set[str]) -> list[tuple[int, str, float]]:
    scored = []
    for cls_idx in range(1, 16):
        name = INDEX_TO_TARGET[cls_idx]
        if name not in held:
            scored.append((cls_idx, name, float(probs_row[cls_idx])))
    scored.sort(key=lambda t: -t[2])
    return scored


def _eval_operating_point(
    p_buy: np.ndarray,
    probs: np.ndarray,
    held_sets: list[set[str]],
    actual_products: list[list[str]],
    y: np.ndarray,
    gamma: float,
    theta_noisy: float,
    theta_clean: float,
) -> dict:
    n = len(y)
    buyer_mask = y > 0
    nb_mask = y == 0
    top1_preds = np.zeros(n, dtype=np.int64)
    active_recs: list[list[str]] = []
    base_recs: list[list[str]] = []
    gpu_saved = 0
    all_held_holds = 0

    # Real May 2016 prevalence: 901,842 non-buyers / 29,611 buyers (total 931,453)
    real_nb_w = 901842.0 / 931453.0
    real_b_w = 29611.0 / 931453.0
    sample_nb_rate = float(nb_mask.mean())
    sample_b_rate = float(buyer_mask.mean())

    for i in range(n):
        ranked = _rank_unheld(probs[i], held_sets[i])
        base_recs.append([t[1] for t in ranked[:7]])
        if p_buy[i] < gamma:
            gpu_saved += 1
            active_recs.append([])
            continue
        if not ranked:
            all_held_holds += 1
            active_recs.append([])
            continue
        cand_idx, _cand_name, p_cand = ranked[0]
        p0 = float(probs[i, 0])
        odds = p_cand / (p0 + 1e-9)
        req = theta_noisy if cand_idx in NOISY_SINKS else theta_clean
        if odds > req:
            top1_preds[i] = cand_idx
            active_recs.append([t[1] for t in ranked[:7]])
        else:
            active_recs.append([])

    nb_acc = float((top1_preds[nb_mask] == 0).mean())
    b_top1 = float((top1_preds[buyer_mask] == y[buyer_mask]).mean())
    overall_top1 = float((top1_preds == y).mean())
    nb_bypass = float((p_buy[nb_mask] < gamma).mean())
    b_bypass = float((p_buy[buyer_mask] < gamma).mean())
    reweighted_bypass = real_nb_w * nb_bypass + real_b_w * b_bypass

    # Conditional alert MAP@7 on buyers who received an alert
    cond_recs = [
        active_recs[i]
        for i in range(n)
        if buyer_mask[i] and actual_products[i] and top1_preds[i] > 0
    ]
    cond_acts = [
        actual_products[i]
        for i in range(n)
        if buyer_mask[i] and actual_products[i] and top1_preds[i] > 0
    ]
    buyer_recs = [
        base_recs[i] for i in range(n) if buyer_mask[i] and actual_products[i]
    ]
    buyer_acts = [
        actual_products[i] for i in range(n) if buyer_mask[i] and actual_products[i]
    ]
    cov_recs = [
        active_recs[i] if top1_preds[i] > 0 else []
        for i in range(n)
        if buyer_mask[i] and actual_products[i]
    ]
    cond_map7 = compute_map_at_k(cond_recs, cond_acts, k=7) if cond_recs else 0.0
    uncond_map7 = compute_map_at_k(buyer_recs, buyer_acts, k=7) if buyer_recs else 0.0
    cov_map7 = compute_map_at_k(cov_recs, buyer_acts, k=7) if buyer_acts else 0.0
    cond_hit7 = (
        float(
            np.mean(
                [
                    1.0 if set(r[:7]).intersection(a) else 0.0
                    for r, a in zip(cond_recs, cond_acts, strict=True)
                ]
            )
        )
        * 100.0
        if cond_recs
        else 0.0
    )

    return {
        "gamma": gamma,
        "theta_noisy": theta_noisy,
        "theta_clean": theta_clean,
        "non_buyer_hold_pct": round(nb_acc * 100.0, 2),
        "buyer_top1_sniper_pct": round(b_top1 * 100.0, 2),
        "overall_top1_pct": round(overall_top1 * 100.0, 2),
        "gpu_bypass_sample_pct": round(gpu_saved / n * 100.0, 2),
        "gpu_bypass_reweighted_pct": round(reweighted_bypass * 100.0, 2),
        "alert_fired_pct": round(float((top1_preds > 0).mean()) * 100.0, 2),
        "all_held_holds": all_held_holds,
        "conditional_alert_map7": round(cond_map7, 4),
        "conditional_hit_rate7_pct": round(cond_hit7, 2),
        "unconditional_cached_map7": round(uncond_map7, 4),
        "coverage_weighted_map7": round(cov_map7, 4),
        "sample_nb_rate": round(sample_nb_rate, 4),
        "sample_b_rate": round(sample_b_rate, 4),
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    X_ctx, _ = load_context_data()
    cohort = load_may2016_eval_cohort(context_X=X_ctx)
    print(f"[Cohort] May 2016 loaded: {len(cohort.y)} queries, 0 overlap vs context.pt")

    gk = joblib.load(LGBM_GATEKEEPER_PATH)
    p_buy = gk.predict_proba(cohort.X[:, :81])[:, 1]
    auc = float(roc_auc_score((cohort.y > 0).astype(int), p_buy))
    print(f"[Gatekeeper] Saved 81-feat ROC-AUC on May 2016: {auc:.4f}")

    settings = dict(MODEL_CONFIG["settings"])
    if device == "cpu":
        settings["use_flash"] = False
    model = TabDPTModel(**settings)
    model.load_state_dict(torch.load(str(MODEL_ARTIFACT), map_location=device))
    model.to(device=device, dtype=dtype).eval()
    kv_cache, n_ctx, stats = torch.load(str(KV_CACHE), map_location=device)
    print(
        f"[Model] Loaded model.pt ({dtype}) + kv_cache (n_ctx={n_ctx}, "
        f"stats_dtypes={sorted({str(v.dtype) for v in stats.values()})})"
    )

    t0 = time.perf_counter()
    probs_chunks = []
    with torch.no_grad():
        for start in range(0, len(cohort.X), 64):
            xq = torch.as_tensor(
                cohort.X[start : start + 64], device=device, dtype=torch.float32
            ).unsqueeze(0)
            logits = model.predict_with_cache(xq, kv_cache, n_ctx, stats)
            p = F.softmax(logits.squeeze(1)[..., :16].float(), dim=-1).cpu().numpy()
            probs_chunks.append(p)
    probs = np.concatenate(probs_chunks, axis=0)
    elapsed = time.perf_counter() - t0
    print(f"[Infer] 5,000 KV-cached queries finished in {elapsed:.2f}s")

    held_sets = [set(h) for h in cohort.held_products]
    grid = [
        (0.15, 6.0, 1.8),
        (0.20, 5.0, 1.5),
        (0.20, 6.0, 1.8),
        (0.20, 7.0, 2.0),
        (0.25, 6.0, 1.8),
        (0.30, 5.0, 1.2),
        (0.30, 6.0, 1.8),
        (0.30, 7.0, 2.0),
        (0.40, 6.0, 1.8),
    ]
    rows = [
        _eval_operating_point(
            p_buy=p_buy,
            probs=probs,
            held_sets=held_sets,
            actual_products=cohort.actual_products,
            y=cohort.y,
            gamma=g,
            theta_noisy=tn,
            theta_clean=tc,
        )
        for g, tn, tc in grid
    ]

    # Raw argmax (unheld candidate vs class 0, no gate)
    raw_preds = np.zeros(len(cohort.y), dtype=np.int64)
    for i in range(len(cohort.y)):
        ranked = _rank_unheld(probs[i], held_sets[i])
        if ranked and ranked[0][2] > probs[i, 0]:
            raw_preds[i] = ranked[0][0]
    raw_nb = round(float((raw_preds[cohort.y == 0] == 0).mean()) * 100.0, 2)
    raw_b = round(
        float((raw_preds[cohort.y > 0] == cohort.y[cohort.y > 0]).mean()) * 100.0, 2
    )
    raw_ov = round(float((raw_preds == cohort.y).mean()) * 100.0, 2)

    payload = {
        "cohort": "May 28, 2016 Holdout (5,000 queries, 0 overlap with context.pt)",
        "context_size": n_ctx,
        "kv_cache_stats_dtypes": sorted({str(v.dtype) for v in stats.values()}),
        "gatekeeper_auc_may2016": round(auc, 4),
        "infer_5000_sec": round(elapsed, 2),
        "gate_semantics": "unheld_candidate_p_cand_over_p0_raw",
        "noisy_sinks": sorted(NOISY_SINKS),
        "target_count": len(SELECTED_15_TARGETS),
        "raw_unheld_argmax": {
            "non_buyer_hold_pct": raw_nb,
            "buyer_top1_sniper_pct": raw_b,
            "overall_top1_pct": raw_ov,
        },
        "results": rows,
    }
    out_json = DATA_DIR / "benchmark_output" / "kv_cache_cascade_calibration.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"\n{'gamma':>5} {'tn':>4} {'tc':>4} | {'Hold%':>6} {'Sniper%':>7} {'All%':>6} | "
        f"{'Byp(S)':>6} {'Byp(R)':>6} | {'CondMAP':>7} {'UncMAP':>6} {'Alert%':>6}"
    )
    print("-" * 92)
    for r in rows:
        print(
            f"{r['gamma']:5.2f} {r['theta_noisy']:4.1f} {r['theta_clean']:4.1f} | "
            f"{r['non_buyer_hold_pct']:6.2f} {r['buyer_top1_sniper_pct']:7.2f} {r['overall_top1_pct']:6.2f} | "
            f"{r['gpu_bypass_sample_pct']:6.2f} {r['gpu_bypass_reweighted_pct']:6.2f} | "
            f"{r['conditional_alert_map7']:7.4f} {r['unconditional_cached_map7']:6.4f} {r['alert_fired_pct']:6.2f}"
        )
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
