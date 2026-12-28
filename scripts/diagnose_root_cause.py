"""Surgical root-cause verification for TabDPT KV-cache exact-copy divergence & held-out parity.

Tests:
1. Why Layer 0 q_qry differs by ~0.01562 even when enc_qry_diff == 0.0 (LayerNorm vs q_proj vs q_norm).
2. Why Phase 1 native model(x_full) gave held_out max_dp=0.2113 at 73,968 while _run_full_custom gave 0.0098.
3. Self-match attention score (q_qry . k_ctx[i]) and attention mass w[qry, i] across layers 0..31
   for exact copies (eps=0) vs perturbed copies (eps in {1e-4, 1e-3, 1e-2, 1e-1}).
4. Pure FP32 MATH/EFFICIENT exact-copy parity at n_ctx=4096 (and EFFICIENT at n_ctx=16384).
5. Full 2,000-row Vanilla vs KV-Cached benchmark comparison on BOTH:
   - leaked data_loader.py 2,000 rows (verbatim inside context.pt)
   - disjoint May 2016 2,000 rows (0 exact overlap with context.pt)
   across candidate fix configs (bf16 baseline, bf16+fp32stats, fp32w+ac+fp32stats, fp32w+ac+fp32stats+bf16kv).
6. torch.compile(predict_with_cache) vs eager on M=1 and M=8.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

REPO_ROOT = Path(__file__).resolve().parent.parent
TABDPT_SRC = REPO_ROOT / "src" / "TabDPT-inference" / "src"
for p in (REPO_ROOT, TABDPT_SRC):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from diagnose_kv_cache import (
    _apply_stats,
    _build_model,
    _clear_cuda,
    _compute_metrics,
    _encode_custom,
    _kv_bytes,
    _model_bytes,
    _preprocess_fp32_stats,
    _query_batched,
    _query_custom,
    _reproduce_data_loader_eval_indices,
    _row_hash_set,
    _run_full_custom,
    _select_indices,
    _stats_summary,
    _time_single_query,
)
from tabdpt.model import TabDPTModel


@torch.no_grad()
def _probe_layer0_op_diffs(
    model: TabDPTModel, x_ctx: torch.Tensor, y_ctx: torch.Tensor, sel_in: list[int]
) -> dict[str, Any]:
    """Identify the exact op where full(74040) and query(8) first diverge."""
    n_ctx = y_ctx.shape[1]
    n_think = model.n_thinking_rows
    eval_pos = n_ctx + n_think
    w_dtype = model.encoder.weight.dtype

    xc_pp, stats = _preprocess_fp32_stats(x_ctx.transpose(0, 1), model.clip_sigma)
    xq_pp = _apply_stats(x_ctx[:, sel_in, :].transpose(0, 1), stats, torch.float32)
    x_full_pp = torch.cat([xc_pp, xq_pp], dim=0).to(dtype=w_dtype)
    xq_pp = xq_pp.to(dtype=w_dtype)

    src_full = model.enc_norm(model.encoder(x_full_pp))
    src_qry = model.enc_norm(model.encoder(xq_pp))
    enc_diff = float((src_full[n_ctx:].float() - src_qry.float()).abs().max().item())

    if n_think > 0:
        src_full = torch.cat(
            [model.thinking_embed.unsqueeze(1).expand(n_think, 1, -1), src_full], dim=0
        )

    l0 = model.transformer_encoder[0]
    xf = src_full.transpose(0, 1)  # (1, 74040, D)
    xq = src_qry.transpose(0, 1)  # (1, 8, D)
    B, _Lf, _ = xf.shape
    _, Lq, _ = xq.shape

    hf = l0.attn_norm(xf)
    hq = l0.attn_norm(xq)
    ln_diff = float((hf[:, eval_pos:].float() - hq.float()).abs().max().item())

    # Compare q_proj on identical hq vs hf[:, eval_pos:]
    qf = l0.q_proj(hf)
    qq = l0.q_proj(hq)
    q_proj_diff = float((qf[:, eval_pos:].float() - qq.float()).abs().max().item())
    qq_same_h = l0.q_proj(hf[:, eval_pos:])
    q_proj_gemm_only_diff = float(
        (qf[:, eval_pos:].float() - qq_same_h.float()).abs().max().item()
    )

    # Also test fp32 LayerNorm & q_proj
    qf_fp32 = F.linear(hf.float(), l0.q_proj.weight.float())
    qq_fp32 = F.linear(hf[:, eval_pos:].float(), l0.q_proj.weight.float())
    q_proj_fp32_diff = float((qf_fp32[:, eval_pos:] - qq_fp32).abs().max().item())

    qf_h = qf[:, eval_pos:].view(B, Lq, l0.num_heads, l0.head_dim).transpose(1, 2)
    qq_h = qq.view(B, Lq, l0.num_heads, l0.head_dim).transpose(1, 2)
    qn_f = l0.q_norm(qf_h)
    qn_q = l0.q_norm(qq_h)
    q_norm_diff = float((qn_f.float() - qn_q.float()).abs().max().item())

    # Check exact-copy alignment: q_full[qry] vs q_full[matching ctx row]!
    ctx_rows = [i + n_think for i in sel_in]
    q_full_ctx = (
        qf[:, ctx_rows, :].view(B, Lq, l0.num_heads, l0.head_dim).transpose(1, 2)
    )
    qn_ctx = l0.q_norm(q_full_ctx)
    exact_q_full_vs_ctx_diff = float((qn_f.float() - qn_ctx.float()).abs().max().item())
    exact_q_qry_vs_ctx_diff = float((qn_q.float() - qn_ctx.float()).abs().max().item())

    # Compute k_ctx at exact copy indices
    k_ctx = (
        l0.k_proj(hf[:, :eval_pos])
        .view(B, eval_pos, l0.num_heads, l0.head_dim)
        .transpose(1, 2)
    )
    k_ctx = l0.k_norm(k_ctx)
    k_match = k_ctx[:, :, ctx_rows, :].float()
    dot_full = (qn_f.float() * k_match).sum(dim=-1).mean().item()
    dot_qry = (qn_q.float() * k_match).sum(dim=-1).mean().item()

    return {
        "enc_diff": enc_diff,
        "layernorm_diff": ln_diff,
        "q_proj_diff": q_proj_diff,
        "q_proj_gemm_only_diff": q_proj_gemm_only_diff,
        "q_proj_fp32_diff": q_proj_fp32_diff,
        "q_norm_diff": q_norm_diff,
        "exact_q_full_vs_ctx_diff": exact_q_full_vs_ctx_diff,
        "exact_q_qry_vs_ctx_diff": exact_q_qry_vs_ctx_diff,
        "mean_dot_qfull_kmatch": dot_full,
        "mean_dot_qqry_kmatch": dot_qry,
    }


@torch.no_grad()
def _probe_self_copy_layers(
    model: TabDPTModel,
    x_ctx: torch.Tensor,
    y_ctx: torch.Tensor,
    sel_in: list[int],
    *,
    stats_dtype: str,
    use_autocast: bool,
    scale_mode: str = "fp32_compute_float",
) -> list[dict[str, Any]]:
    """Trace exact-copy query vs its matching context row's residual, Q, and attention dot across layers."""
    n_ctx = y_ctx.shape[1]
    n_think = model.n_thinking_rows
    eval_pos = n_ctx + n_think
    w_dtype = model.encoder.weight.dtype
    match_pos = [i + n_think for i in sel_in]

    if stats_dtype == "fp32":
        xc_pp, stats = _preprocess_fp32_stats(x_ctx.transpose(0, 1), model.clip_sigma)
        xq_pp = _apply_stats(x_ctx[:, sel_in, :].transpose(0, 1), stats, torch.float32)
        x_full_pp = torch.cat([xc_pp, xq_pp], dim=0).to(dtype=w_dtype)
    else:
        raise ValueError("Use fp32 for clean isolation")

    src_f = model.enc_norm(model.encoder(x_full_pp))
    src_c_ctx = src_f[:n_ctx].clone()
    src_c_qry = src_f[n_ctx:].clone()
    if n_think > 0:
        te = model.thinking_embed.unsqueeze(1).expand(n_think, 1, -1)
        src_f = torch.cat([te, src_f], dim=0)
        src_c_ctx = torch.cat([te, src_c_ctx], dim=0)

    out_rows = []
    y_t = y_ctx.transpose(0, 1)
    import contextlib

    ctx_mgr = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if use_autocast
        else contextlib.nullcontext()
    )
    with (
        ctx_mgr,
        sdpa_kernel(
            [
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.MATH,
            ]
        ),
    ):
        for l_idx, layer in enumerate(model.transformer_encoder):
            y_cls = y_t.long().clamp(min=0, max=model.n_out - 1)
            y_emb = model.cls_y_encoders[l_idx](y_cls)
            if n_think > 0:
                y_emb = torch.cat(
                    [y_emb.new_zeros(n_think, 1, y_emb.shape[-1]), y_emb], dim=0
                )
            beta = layer.get_scale_param(
                eval_pos, device=src_f.device, dtype=torch.float32
            )
            sc = (
                float((beta / math.sqrt(layer.head_dim)).item())
                if scale_mode == "fp32_compute_float"
                else None
            )

            # Full step
            xf = src_f.transpose(0, 1)
            yt = y_emb.transpose(0, 1)
            B, Lf, _ = xf.shape
            hf = layer.attn_norm(xf)
            qf = layer.q_proj(hf)
            gf = torch.sigmoid(layer.q_gate(qf))
            kf = layer.k_proj(hf[:, :eval_pos])
            vf = layer.v_proj(torch.cat([hf[:, :eval_pos], yt], dim=-1))
            qf_h = layer.q_norm(
                qf.view(B, Lf, layer.num_heads, layer.head_dim).transpose(1, 2)
            )
            kf_h = layer.k_norm(
                kf.view(B, eval_pos, layer.num_heads, layer.head_dim).transpose(1, 2)
            )
            vf_h = vf.view(B, eval_pos, layer.num_heads, layer.head_dim).transpose(1, 2)
            af = F.scaled_dot_product_attention(qf_h, kf_h, vf_h, scale=sc).transpose(
                1, 2
            )
            af = layer.out_proj((af * gf.unsqueeze(-1)).reshape(B, Lf, -1))
            src_f = (xf + af + layer.ff(layer.ff_norm(xf + af))).transpose(0, 1)

            # Cached step (ctx + qry)
            xc = src_c_ctx.transpose(0, 1)
            hc = layer.attn_norm(xc)
            qc = layer.q_proj(hc)
            gc_ = torch.sigmoid(layer.q_gate(qc))
            kc = layer.k_proj(hc)
            vc = layer.v_proj(torch.cat([hc, yt], dim=-1))
            qc_h = layer.q_norm(
                qc.view(B, eval_pos, layer.num_heads, layer.head_dim).transpose(1, 2)
            )
            kc_h = layer.k_norm(
                kc.view(B, eval_pos, layer.num_heads, layer.head_dim).transpose(1, 2)
            )
            vc_h = vc.view(B, eval_pos, layer.num_heads, layer.head_dim).transpose(1, 2)
            ac = F.scaled_dot_product_attention(qc_h, kc_h, vc_h, scale=sc).transpose(
                1, 2
            )
            ac = layer.out_proj((ac * gc_.unsqueeze(-1)).reshape(B, eval_pos, -1))
            src_c_ctx = (xc + ac + layer.ff(layer.ff_norm(xc + ac))).transpose(0, 1)

            xq = src_c_qry.transpose(0, 1)
            Lq = xq.shape[1]
            hq = layer.attn_norm(xq)
            qq = layer.q_proj(hq)
            gq = torch.sigmoid(layer.q_gate(qq))
            qq_h = layer.q_norm(
                qq.view(B, Lq, layer.num_heads, layer.head_dim).transpose(1, 2)
            )
            aq = F.scaled_dot_product_attention(qq_h, kc_h, vc_h, scale=sc).transpose(
                1, 2
            )
            aq = layer.out_proj((aq * gq.unsqueeze(-1)).reshape(B, Lq, -1))
            src_c_qry = (xq + aq + layer.ff(layer.ff_norm(xq + aq))).transpose(0, 1)

            # Check exact copy query vs its own matching context row's Q & max attn dot!
            if l_idx in (0, 1, 5, 10, 15, 20, 25, 28, 29, 30, 31):
                q_full_j = qf_h[:, :, eval_pos:, :].float()
                q_cache_j = qq_h.float()
                q_ctx_i = kf_h[:, :, match_pos, :].float()
                # Also compute softmax self-attention weight on match_pos[0] explicitly
                sc_eff = sc if sc is not None else (1.0 / math.sqrt(layer.head_dim))
                logits_f = (
                    torch.matmul(q_full_j[:, :, :1, :], kf_h.float().transpose(-2, -1))
                    * sc_eff
                )
                logits_c = (
                    torch.matmul(q_cache_j[:, :, :1, :], kc_h.float().transpose(-2, -1))
                    * sc_eff
                )
                wf = F.softmax(logits_f, dim=-1)[:, :, 0, match_pos[0]]
                wc = F.softmax(logits_c, dim=-1)[:, :, 0, match_pos[0]]
                out_rows.append(
                    {
                        "layer": l_idx,
                        "q_diff_max": float((q_full_j - q_cache_j).abs().max().item()),
                        "dot_f_row0_mean_heads": float(
                            (q_full_j[:, :, 0, :] * q_ctx_i[:, :, 0, :])
                            .sum(-1)
                            .mean()
                            .item()
                        ),
                        "dot_c_row0_mean_heads": float(
                            (q_cache_j[:, :, 0, :] * q_ctx_i[:, :, 0, :])
                            .sum(-1)
                            .mean()
                            .item()
                        ),
                        "self_attn_w_full_mean": float(wf.mean().item()),
                        "self_attn_w_full_max": float(wf.max().item()),
                        "self_attn_w_cache_mean": float(wc.mean().item()),
                        "self_attn_w_cache_max": float(wc.max().item()),
                        "src_q_diff": float(
                            (src_f[eval_pos:].float() - src_c_qry.float())
                            .abs()
                            .max()
                            .item()
                        ),
                        "ctx_drift": float(
                            (src_f[:eval_pos].float() - src_c_ctx.float())
                            .abs()
                            .max()
                            .item()
                        ),
                    }
                )
    return out_rows


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("tabdpt1_3.safetensors"))
    parser.add_argument(
        "--context", type=Path, default=REPO_ROOT / "data/tensors/context.pt"
    )
    parser.add_argument("--y", type=Path, default=REPO_ROOT / "data/tensors/y.pt")
    parser.add_argument(
        "--may2016",
        type=Path,
        default=REPO_ROOT / "data/processed/may2016_eval_cohort.npz",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "data/benchmark_output/kv_cache_root_cause.json",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_ctx_gpu = (
        torch.load(args.context, map_location="cpu").float().to(device).unsqueeze(0)
    )
    y_ctx_gpu = torch.load(args.y, map_location="cpu").long().to(device).unsqueeze(0)
    y_ctx_np = y_ctx_gpu.squeeze(0).cpu().numpy()

    may = np.load(args.may2016, allow_pickle=True)
    x_may_np = may["X"].astype(np.float32)
    y_may_np = may["y"].astype(np.int64)
    ctx_hashes = _row_hash_set(x_ctx_gpu.squeeze(0).cpu().numpy())
    may_overlap = np.array(
        [
            np.ascontiguousarray(x_may_np[i]).tobytes() in ctx_hashes
            for i in range(len(x_may_np))
        ]
    )
    may_heldout_idxs = np.where(~may_overlap)[0]
    x_may_gpu = torch.from_numpy(x_may_np).to(device)

    in_ctx_sel = _select_indices(y_ctx_np, 4, 4)
    heldout_rel = _select_indices(y_may_np[may_heldout_idxs], 4, 4)
    heldout_sel = may_heldout_idxs[heldout_rel].tolist()
    dl_2000_idxs = _reproduce_data_loader_eval_indices(y_ctx_np, 2000, seed=42)
    may_2000_idxs = may_heldout_idxs[:2000]

    default_be = [
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.MATH,
    ]
    model_bf16 = _build_model(args.weights, device, torch.bfloat16)
    out: dict[str, Any] = {}

    # 1. Layer 0 exact op diff
    print("=== 1. Layer 0 exact op diffs (73,968) ===", flush=True)
    out["layer0_op_diffs_bf16"] = _probe_layer0_op_diffs(
        model_bf16, x_ctx_gpu, y_ctx_gpu, in_ctx_sel
    )
    print(json.dumps(out["layer0_op_diffs_bf16"], indent=2), flush=True)

    # 2. Check why Phase 1 native held_out gave 0.2113 vs 0.0098
    print("=== 2. Investigate Phase 1 native held_out max_dp=0.2113 ===", flush=True)
    q_out = x_may_gpu[heldout_sel].unsqueeze(0)
    kv_nat, n_nat, st_nat = model_bf16.encode_context(
        x_ctx_gpu.to(torch.bfloat16), y_ctx_gpu, is_cls=True
    )
    lf_nat = model_bf16(
        torch.cat([x_ctx_gpu.to(torch.bfloat16), q_out.to(torch.bfloat16)], dim=1),
        y_ctx_gpu,
        is_cls=True,
    )
    lc_nat = model_bf16.predict_with_cache(
        q_out.to(torch.bfloat16), kv_nat, n_nat, st_nat
    )
    lf_cus, _ = _run_full_custom(
        model_bf16,
        x_ctx_gpu,
        y_ctx_gpu,
        q_out,
        backends=default_be,
        use_autocast=True,
        stats_dtype="bf16",
        scale_mode="tensor_bf16",
    )
    lc_cus, _ = _query_custom(
        model_bf16,
        q_out,
        kv_nat,
        n_nat,
        st_nat,
        backends=default_be,
        use_autocast=True,
        stats_dtype="bf16",
        scale_mode="tensor_bf16",
    )
    out["heldout_native_vs_custom"] = {
        "nat_full_vs_cache": _stats_summary(lf_nat, lc_nat),
        "cus_full_vs_cache": _stats_summary(lf_cus, lc_cus),
        "nat_full_vs_cus_full": _stats_summary(lf_nat, lf_cus),
        "nat_cache_vs_cus_cache": _stats_summary(lc_nat, lc_cus),
        "heldout_sel": heldout_sel,
        "heldout_y": y_may_np[heldout_sel].tolist(),
    }
    print(json.dumps(out["heldout_native_vs_custom"], indent=2), flush=True)

    # Also test native model_bf16 with float64/float32-computed preprocessing vs bf16 on 2000 held-out!
    # Check torch.compile(predict_with_cache) eager vs compiled
    print("=== 3. Eager vs torch.compile(predict_with_cache) ===", flush=True)
    q_m1 = x_ctx_gpu[:, in_ctx_sel[:1], :].to(torch.bfloat16)
    q_m8 = x_ctx_gpu[:, in_ctx_sel, :].to(torch.bfloat16)
    out_m1_e = model_bf16.predict_with_cache(q_m1, kv_nat, n_nat, st_nat)
    out_m8_e = model_bf16.predict_with_cache(q_m8, kv_nat, n_nat, st_nat)
    compiled_fn = torch.compile(model_bf16.predict_with_cache)
    out_m1_c = compiled_fn(q_m1, kv_nat, n_nat, st_nat)
    out_m8_c = compiled_fn(q_m8, kv_nat, n_nat, st_nat)
    out["compile_check"] = {
        "eager_vs_compiled_m1": _stats_summary(out_m1_e, out_m1_c),
        "eager_vs_compiled_m8": _stats_summary(out_m8_e, out_m8_c),
        "m1_vs_m8_row0_eager": _stats_summary(out_m1_e, out_m8_e[:1]),
    }
    print(json.dumps(out["compile_check"], indent=2), flush=True)
    del kv_nat, st_nat
    _clear_cuda()

    # 4. Self-copy attention trace across layers (bf16 weights + fp32 stats)
    print("=== 4. Self-copy attention trace ===", flush=True)
    out["self_copy_trace_bf16"] = _probe_self_copy_layers(
        model_bf16,
        x_ctx_gpu,
        y_ctx_gpu,
        in_ctx_sel,
        stats_dtype="fp32",
        use_autocast=True,
    )
    for r in out["self_copy_trace_bf16"]:
        print(
            f"  L{r['layer']:02d}: q_d={r['q_diff_max']:.4f} dot_f={r['dot_f_row0_mean_heads']:.3f} "
            f"dot_c={r['dot_c_row0_mean_heads']:.3f} wf={r['self_attn_w_full_mean']:.4f} "
            f"wc={r['self_attn_w_cache_mean']:.4f} src_d={r['src_q_diff']:.4f} ctx_d={r['ctx_drift']:.4f}",
            flush=True,
        )

    # 5. Perturbation sweep: eps = 0, 1e-4, 1e-3, 1e-2, 1e-1 on exact duplicates!
    print("=== 5. Perturbation sweep (exact copy + eps) ===", flush=True)
    kv_p, n_p, st_p, _ = _encode_custom(
        model_bf16,
        x_ctx_gpu,
        y_ctx_gpu,
        backends=default_be,
        use_autocast=True,
        stats_dtype="fp32",
        scale_mode="fp32_compute_float",
    )
    eps_res = {}
    torch.manual_seed(123)
    noise = torch.randn_like(x_ctx_gpu[:, in_ctx_sel, :])
    for eps in [0.0, 1e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1]:
        qp = x_ctx_gpu[:, in_ctx_sel, :] + eps * noise
        lf, _ = _run_full_custom(
            model_bf16,
            x_ctx_gpu,
            y_ctx_gpu,
            qp,
            backends=default_be,
            use_autocast=True,
            stats_dtype="fp32",
            scale_mode="fp32_compute_float",
        )
        lc, _ = _query_custom(
            model_bf16,
            qp,
            kv_p,
            n_p,
            st_p,
            backends=default_be,
            use_autocast=True,
            stats_dtype="fp32",
            scale_mode="fp32_compute_float",
        )
        s = _stats_summary(lf, lc)
        eps_res[str(eps)] = s
        print(
            f"  eps={eps:g}: max_dp={s['max_dp']:.4f} mean_dp={s['mean_dp']:.4f} "
            f"argmatch={s['argmax_match_rate']:.2f} max_p_f={s['mean_max_p_full']:.4f} max_p_c={s['mean_max_p_cache']:.4f}",
            flush=True,
        )
    out["eps_sweep_bf16_fp32s"] = eps_res
    del kv_p, st_p
    _clear_cuda()

    # 6. Pure FP32 exact-copy parity at n_ctx=4096 (MATH) and n_ctx=16384 (EFFICIENT)
    print("=== 6. Pure FP32 exact-copy parity ===", flush=True)
    model_fp32 = _build_model(args.weights, device, torch.float32)
    p6 = {}
    for n_ctx, bend in [
        (4096, SDPBackend.MATH),
        (16384, SDPBackend.EFFICIENT_ATTENTION),
    ]:
        xc = x_ctx_gpu[:, :n_ctx, :]
        yc = y_ctx_gpu[:, :n_ctx]
        sel = _select_indices(y_ctx_np[:n_ctx], 4, 4)
        qi = x_ctx_gpu[:, sel, :]
        qo = x_may_gpu[heldout_sel].unsqueeze(0)
        kv, nr, st, _ = _encode_custom(
            model_fp32,
            xc,
            yc,
            backends=[bend],
            use_autocast=False,
            stats_dtype="fp32",
            scale_mode="fp32_compute_float",
        )
        lf_i, _ = _run_full_custom(
            model_fp32,
            xc,
            yc,
            qi,
            backends=[bend],
            use_autocast=False,
            stats_dtype="fp32",
            scale_mode="fp32_compute_float",
        )
        lc_i, _ = _query_custom(
            model_fp32,
            qi,
            kv,
            nr,
            st,
            backends=[bend],
            use_autocast=False,
            stats_dtype="fp32",
            scale_mode="fp32_compute_float",
        )
        lf_o, _ = _run_full_custom(
            model_fp32,
            xc,
            yc,
            qo,
            backends=[bend],
            use_autocast=False,
            stats_dtype="fp32",
            scale_mode="fp32_compute_float",
        )
        lc_o, _ = _query_custom(
            model_fp32,
            qo,
            kv,
            nr,
            st,
            backends=[bend],
            use_autocast=False,
            stats_dtype="fp32",
            scale_mode="fp32_compute_float",
        )
        p6[f"fp32_n{n_ctx}_{bend.name}"] = {
            "in_context": _stats_summary(lf_i, lc_i),
            "held_out": _stats_summary(lf_o, lc_o),
        }
        print(
            f"  [fp32 n={n_ctx} {bend.name}] in_max_dp={p6[f'fp32_n{n_ctx}_{bend.name}']['in_context']['max_dp']:.6f} "
            f"out_max_dp={p6[f'fp32_n{n_ctx}_{bend.name}']['held_out']['max_dp']:.6f}",
            flush=True,
        )
        del kv, st
        _clear_cuda()
    out["pure_fp32_exact_copy"] = p6

    # 7. Exact 2,000-row Vanilla vs KV-Cached on BOTH leaked (dl_2000) & disjoint (may_2000)!
    print(
        "=== 7. 2,000-row Vanilla vs KV-Cached (leaked dl_2000 vs held-out may_2000) ===",
        flush=True,
    )
    x_dl = x_ctx_gpu[:, dl_2000_idxs, :]
    y_dl = y_ctx_np[dl_2000_idxs]
    x_my = x_may_gpu[may_2000_idxs].unsqueeze(0)
    y_my = y_may_np[may_2000_idxs]

    bench_configs = [
        ("bf16w_bf16s_default", model_bf16, True, "bf16", "fp32_compute_float", False),
        ("bf16w_fp32s_default", model_bf16, True, "fp32", "fp32_compute_float", False),
        (
            "fp32w_ac_fp32s_bf16kv_default",
            model_fp32,
            True,
            "fp32",
            "fp32_compute_float",
            True,
        ),
    ]
    p7 = {}
    for cname, mdl, use_ac, s_dt, smode, cast_kv_bf16 in bench_configs:
        _clear_cuda()
        torch.cuda.reset_peak_memory_stats()
        kv, nr, st, _ = _encode_custom(
            mdl,
            x_ctx_gpu,
            y_ctx_gpu,
            backends=default_be,
            use_autocast=use_ac,
            stats_dtype=s_dt,
            scale_mode=smode,
        )
        if cast_kv_bf16:
            kv = [(k.to(torch.bfloat16), v.to(torch.bfloat16)) for k, v in kv]
        kv_gb = _kv_bytes(kv) / 1e9
        mdl_mb = _model_bytes(mdl) / 1e6

        # Cached 2000 (chunked batch=64)
        pc_dl = _query_batched(
            mdl,
            x_dl.squeeze(0),
            kv,
            nr,
            st,
            backends=default_be,
            use_autocast=use_ac,
            stats_dtype=s_dt,
            scale_mode=smode,
            batch_size=64,
        )
        pc_my = _query_batched(
            mdl,
            x_my.squeeze(0),
            kv,
            nr,
            st,
            backends=default_be,
            use_autocast=use_ac,
            stats_dtype=s_dt,
            scale_mode=smode,
            batch_size=64,
        )

        # Single-query latency
        lat_m1 = _time_single_query(
            mdl,
            x_dl[:, :1, :],
            kv,
            nr,
            st,
            backends=default_be,
            use_autocast=use_ac,
            stats_dtype=s_dt,
            scale_mode=smode,
        )

        # Vanilla full forward on 2000 queries (chunked batch=100 to stay safely inside 24 GB VRAM)
        def _vanilla_batched(
            xq_all: torch.Tensor,
            _mdl=mdl,
            _use_ac=use_ac,
            _s_dt=s_dt,
            _smode=smode,
        ) -> np.ndarray:
            probs = []
            for start in range(0, xq_all.shape[1], 100):
                ch = xq_all[:, start : start + 100, :]
                lf, _ = _run_full_custom(
                    _mdl,
                    x_ctx_gpu,
                    y_ctx_gpu,
                    ch,
                    backends=default_be,
                    use_autocast=_use_ac,
                    stats_dtype=_s_dt,
                    scale_mode=_smode,
                )
                probs.append(
                    F.softmax(lf.squeeze(1)[..., :16].float(), dim=-1).cpu().numpy()
                )
            return np.concatenate(probs, axis=0)

        t0 = time.perf_counter()
        pv_dl = _vanilla_batched(x_dl)
        t_van_sec = time.perf_counter() - t0
        pv_my = _vanilla_batched(x_my)

        # Also compare cached batch=1 vs vanilla batch=100? Record pointwise prob diffs!
        dp_dl = np.abs(pv_dl - pc_dl)
        dp_my = np.abs(pv_my - pc_my)
        am_dl = float((pv_dl.argmax(1) == pc_dl.argmax(1)).mean())
        am_my = float((pv_my.argmax(1) == pc_my.argmax(1)).mean())

        p7[cname] = {
            "kv_gb": kv_gb,
            "model_mb": mdl_mb,
            "lat_m1": lat_m1,
            "vanilla_2000_sec": t_van_sec,
            "dl_2000_vanilla": _compute_metrics(pv_dl, y_dl),
            "dl_2000_cache": _compute_metrics(pc_dl, y_dl),
            "dl_2000_max_dp": float(dp_dl.max()),
            "dl_2000_mean_dp": float(dp_dl.mean()),
            "dl_2000_p95_dp": float(np.percentile(dp_dl.max(axis=1), 95)),
            "dl_2000_argmax_agree": am_dl,
            "may_2000_vanilla": _compute_metrics(pv_my, y_my),
            "may_2000_cache": _compute_metrics(pc_my, y_my),
            "may_2000_max_dp": float(dp_my.max()),
            "may_2000_mean_dp": float(dp_my.mean()),
            "may_2000_p95_dp": float(np.percentile(dp_my.max(axis=1), 95)),
            "may_2000_argmax_agree": am_my,
        }
        print(
            f"  [{cname}] kv={kv_gb:.2f}GB lat={lat_m1['p50_ms']:.1f}ms | "
            f"DL van={p7[cname]['dl_2000_vanilla']['map7_raw16']:.4f}/ece={p7[cname]['dl_2000_vanilla']['ece']:.4f} "
            f"cac={p7[cname]['dl_2000_cache']['map7_raw16']:.4f}/ece={p7[cname]['dl_2000_cache']['ece']:.4f} "
            f"max_dp={p7[cname]['dl_2000_max_dp']:.4f} am={am_dl:.3f} | "
            f"MAY van={p7[cname]['may_2000_vanilla']['map7_raw16']:.4f}/ece={p7[cname]['may_2000_vanilla']['ece']:.4f} "
            f"cac={p7[cname]['may_2000_cache']['map7_raw16']:.4f}/ece={p7[cname]['may_2000_cache']['ece']:.4f} "
            f"max_dp={p7[cname]['may_2000_max_dp']:.4f} p95_dp={p7[cname]['may_2000_p95_dp']:.4f} am={am_my:.4f}",
            flush=True,
        )
        del kv, st
        _clear_cuda()
    out["bench_2000_parity"] = p7

    # 8. Also check single-query (M=1) on 200 held-out rows vs M=64 for fp32w_ac_fp32s_bf16kv & bf16w_fp32s
    print("=== 8. M=1 vs M=64 on 100 held-out rows ===", flush=True)
    p8 = {}
    for cname, mdl, s_dt, cast_kv in [
        ("bf16w_fp32s_default", model_bf16, "fp32", False),
        ("fp32w_ac_fp32s_bf16kv_default", model_fp32, "fp32", True),
    ]:
        kv, nr, st, _ = _encode_custom(
            mdl,
            x_ctx_gpu,
            y_ctx_gpu,
            backends=default_be,
            use_autocast=True,
            stats_dtype=s_dt,
            scale_mode="fp32_compute_float",
        )
        if cast_kv:
            kv = [(k.to(torch.bfloat16), v.to(torch.bfloat16)) for k, v in kv]
        p_b64 = _query_batched(
            mdl,
            x_may_gpu[may_2000_idxs[:64]],
            kv,
            nr,
            st,
            backends=default_be,
            use_autocast=True,
            stats_dtype=s_dt,
            scale_mode="fp32_compute_float",
            batch_size=64,
        )
        p_b1 = np.concatenate(
            [
                F.softmax(
                    _query_custom(
                        mdl,
                        x_may_gpu[may_2000_idxs[i : i + 1]].unsqueeze(0),
                        kv,
                        nr,
                        st,
                        backends=default_be,
                        use_autocast=True,
                        stats_dtype=s_dt,
                        scale_mode="fp32_compute_float",
                    )[0]
                    .squeeze(1)[..., :16]
                    .float(),
                    dim=-1,
                )
                .cpu()
                .numpy()
                for i in range(64)
            ],
            axis=0,
        )
        dp = np.abs(p_b64 - p_b1)
        p8[cname] = {
            "max_dp": float(dp.max()),
            "mean_dp": float(dp.mean()),
            "argmax_agree": float((p_b64.argmax(1) == p_b1.argmax(1)).mean()),
        }
        print(
            f"  [{cname}] m1 vs m64: max_dp={p8[cname]['max_dp']:.5f} argagree={p8[cname]['argmax_agree']:.4f}",
            flush=True,
        )
        del kv, st
        _clear_cuda()
    out["m1_vs_m64_heldout"] = p8

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote root-cause report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
