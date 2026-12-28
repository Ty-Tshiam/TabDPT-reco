"""Standalone GPU/CPU diagnostic script for TabDPT KV-cache parity (P0.7).

Read-only against model and serving code. Writes a structured JSON report and
prints a concise summary covering:
- Phase 0: hardware/CUDA/SDPA environment, may2016 overlap check, determinism
- Phase 1: n_ctx sweep (512, 4096, 16384, 73968) on exact-copy vs held-out queries
- Phase 2: layer-by-layer (0..31) diff + SDPA backend support probes
- Phase 3: single-variable ablations (SDPA backend, scale type/precision, query
  batch size M, bf16 vs fp32 stats & weights+autocast, torch.compile) plus
  latency/VRAM and 2,000-row accuracy/ECE checks on in-context and held-out sets.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.nn.attention import SDPBackend, sdpa_kernel

REPO_ROOT = Path(__file__).resolve().parent.parent
TABDPT_SRC = REPO_ROOT / "src" / "TabDPT-inference" / "src"
for p in (REPO_ROOT, TABDPT_SRC):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from tabdpt.model import TabDPTModel
from tabdpt.utils import clip_outliers, maskmean, maskstd, normalize_data

from src.config import MODEL_CONFIG


def _available_backends() -> dict[str, SDPBackend]:
    names = ["FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH", "CUDNN_ATTENTION"]
    out: dict[str, SDPBackend] = {}
    for name in names:
        if hasattr(SDPBackend, name):
            out[name] = getattr(SDPBackend, name)
    return out


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _stats_summary(
    logits_full: torch.Tensor, logits_cache: torch.Tensor
) -> dict[str, Any]:
    lf = logits_full.detach().float().reshape(-1, logits_full.shape[-1])[..., :16]
    lc = logits_cache.detach().float().reshape(-1, logits_cache.shape[-1])[..., :16]
    pf = F.softmax(lf, dim=-1)
    pc = F.softmax(lc, dim=-1)
    d_log = (lf - lc).abs()
    d_p = (pf - pc).abs()
    ent_f = -(pf * (pf.clamp_min(1e-12)).log()).sum(dim=-1)
    ent_c = -(pc * (pc.clamp_min(1e-12)).log()).sum(dim=-1)
    arg_f = pf.argmax(dim=-1)
    arg_c = pc.argmax(dim=-1)
    return {
        "max_dlogit": float(d_log.max().item()),
        "mean_dlogit": float(d_log.mean().item()),
        "max_dp": float(d_p.max().item()),
        "mean_dp": float(d_p.mean().item()),
        "argmax_match_rate": float((arg_f == arg_c).float().mean().item()),
        "n_rows": int(pf.shape[0]),
        "mean_max_p_full": float(pf.max(dim=-1).values.mean().item()),
        "mean_max_p_cache": float(pc.max(dim=-1).values.mean().item()),
        "mean_entropy_full": float(ent_f.mean().item()),
        "mean_entropy_cache": float(ent_c.mean().item()),
        "per_row_max_dp": [round(float(x), 6) for x in d_p.max(dim=-1).values.tolist()],
        "per_row_max_p_full": [
            round(float(x), 6) for x in pf.max(dim=-1).values.tolist()
        ],
        "per_row_max_p_cache": [
            round(float(x), 6) for x in pc.max(dim=-1).values.tolist()
        ],
        "argmax_full": arg_f.tolist(),
        "argmax_cache": arg_c.tolist(),
    }


def _compute_metrics(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Compact accuracy/MAP@7/HitRate@7/ECE metrics matching benchmark conventions."""
    probs = probs.astype(np.float64)
    y = y.astype(np.int64)
    n = len(y)
    preds_top1 = probs.argmax(axis=1)
    overall_top1 = float((preds_top1 == y).mean())
    non_buyer_mask = y == 0
    buyer_mask = y > 0
    non_buyer_acc = (
        float((preds_top1[non_buyer_mask] == 0).mean()) if non_buyer_mask.any() else 0.0
    )
    buyer_top1 = (
        float((preds_top1[buyer_mask] == y[buyer_mask]).mean())
        if buyer_mask.any()
        else 0.0
    )

    # Unmasked raw 16-class MAP@7 and HitRate@7 over classes 0..15
    top7 = np.argsort(-probs, axis=1)[:, :7]
    hits = []
    aps = []
    for i in range(n):
        row_top7 = top7[i]
        matches = np.where(row_top7 == y[i])[0]
        if len(matches) > 0:
            hits.append(1.0)
            aps.append(1.0 / float(matches[0] + 1))
        else:
            hits.append(0.0)
            aps.append(0.0)
    # 15-bin ECE
    conf = probs.max(axis=1)
    correct = (preds_top1 == y).astype(np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 16)
    for b in range(15):
        lo, hi = bins[b], bins[b + 1]
        in_bin = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if in_bin.any():
            ece += float(in_bin.mean()) * abs(
                float(correct[in_bin].mean()) - float(conf[in_bin].mean())
            )
    ent = float(-(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1).mean())
    return {
        "n": n,
        "map7_raw16": float(np.mean(aps)),
        "hit_rate7_raw16": float(np.mean(hits)),
        "overall_top1": overall_top1,
        "non_buyer_acc": non_buyer_acc,
        "buyer_top1_acc": buyer_top1,
        "mean_max_p": float(conf.mean()),
        "mean_entropy": ent,
        "ece": ece,
    }


def _row_hash_set(arr: np.ndarray) -> set[bytes]:
    a = np.ascontiguousarray(arr.astype(np.float32))
    return {a[i].tobytes() for i in range(a.shape[0])}


def _select_indices(y: np.ndarray, k_zero: int = 4, k_buy: int = 4) -> list[int]:
    zeros = np.where(y == 0)[0]
    buys = np.where(y > 0)[0]
    # Spread deterministically across the array
    z_sel = zeros[np.linspace(0, len(zeros) - 1, min(k_zero, len(zeros)), dtype=int)]
    b_sel = buys[np.linspace(0, len(buys) - 1, min(k_buy, len(buys)), dtype=int)]
    return sorted(set(z_sel.tolist() + b_sel.tolist()))


def _preprocess_fp32_stats(
    x_ctx: torch.Tensor, clip_sigma: float = 8.0
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute TabDPT clipping/normalization statistics strictly in float32."""
    xc = x_ctx.float()
    mask1 = ~torch.isnan(xc)
    mean1 = maskmean(xc, mask1, dim=0)
    std1 = maskstd(xc, mask1, dim=0)
    cutoff1 = clip_sigma * std1
    mask1 &= cutoff1 >= torch.abs(xc - mean1)
    cutoff1 = clip_sigma * maskstd(xc, mask1, dim=0)
    c1_min = mean1 - cutoff1
    c1_max = mean1 + cutoff1
    xc = torch.clip(xc, c1_min, c1_max)

    mask2 = ~torch.isnan(xc)
    mean2 = maskmean(xc, mask2, dim=0)
    std2 = maskstd(xc, mask2, dim=0) + 1e-6
    xc = (xc - mean2) / std2

    mask3 = ~torch.isnan(xc)
    mean3 = maskmean(xc, mask3, dim=0)
    cutoff3 = clip_sigma * maskstd(xc, mask3, dim=0)
    mask3 &= cutoff3 >= torch.abs(xc - mean3)
    cutoff3 = clip_sigma * maskstd(xc, mask3, dim=0)
    c3_min = mean3 - cutoff3
    c3_max = mean3 + cutoff3
    xc = torch.clip(xc, c3_min, c3_max)
    xc = torch.nan_to_num(xc, nan=0.0, posinf=0.0, neginf=0.0)
    stats = {
        "c1_min": c1_min,
        "c1_max": c1_max,
        "norm_mean": mean2,
        "norm_std": std2,
        "c3_min": c3_min,
        "c3_max": c3_max,
    }
    return xc, stats


def _apply_stats(
    x: torch.Tensor, stats: dict[str, torch.Tensor], compute_dtype: torch.dtype
) -> torch.Tensor:
    xt = x.to(dtype=compute_dtype)
    c1_min = stats["c1_min"].to(device=xt.device, dtype=compute_dtype)
    c1_max = stats["c1_max"].to(device=xt.device, dtype=compute_dtype)
    norm_mean = stats["norm_mean"].to(device=xt.device, dtype=compute_dtype)
    norm_std = stats["norm_std"].to(device=xt.device, dtype=compute_dtype)
    c3_min = stats["c3_min"].to(device=xt.device, dtype=compute_dtype)
    c3_max = stats["c3_max"].to(device=xt.device, dtype=compute_dtype)
    xt = torch.clip(xt, c1_min, c1_max)
    xt = (xt - norm_mean) / norm_std
    xt = torch.clip(xt, c3_min, c3_max)
    return torch.nan_to_num(xt, nan=0.0, posinf=0.0, neginf=0.0)


def _get_scale_value(
    layer,
    eval_pos: int,
    *,
    device: torch.device,
    q_dtype: torch.dtype,
    scale_mode: str,
) -> float | torch.Tensor | None:
    if scale_mode == "none_default":
        return None
    default_scale = 1.0 / math.sqrt(layer.head_dim)
    if scale_mode == "tensor_bf16":
        beta = layer.get_scale_param(eval_pos, device=device, dtype=q_dtype)
        return default_scale * beta
    if scale_mode == "python_float":
        beta = layer.get_scale_param(eval_pos, device=device, dtype=q_dtype)
        return float((default_scale * beta).item())
    if scale_mode == "fp32_compute_float":
        beta = layer.get_scale_param(eval_pos, device=device, dtype=torch.float32)
        return float((default_scale * beta).item())
    raise ValueError(f"Unknown scale_mode: {scale_mode}")


def _layer_step_full(
    layer,
    x: torch.Tensor,
    y_emb: torch.Tensor,
    eval_pos: int,
    scale_mode: str,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Mirror TransformerEncoderLayer.forward and expose intermediates."""
    x_t = x.transpose(0, 1)
    y_t = y_emb.transpose(0, 1)
    B, L, _ = x_t.size()

    h = layer.attn_norm(x_t)
    q = layer.q_proj(h)
    gate = torch.sigmoid(layer.q_gate(q))
    k = layer.k_proj(h[:, :eval_pos])
    v = layer.v_proj(torch.cat([h[:, :eval_pos], y_t], dim=-1))

    q = q.view(B, L, layer.num_heads, layer.head_dim).transpose(1, 2)
    k = k.view(B, eval_pos, layer.num_heads, layer.head_dim).transpose(1, 2)
    v = v.view(B, eval_pos, layer.num_heads, layer.head_dim).transpose(1, 2)
    q, k = layer.q_norm(q), layer.k_norm(k)

    scale = _get_scale_value(
        layer, eval_pos, device=q.device, q_dtype=q.dtype, scale_mode=scale_mode
    )
    attn_raw = F.scaled_dot_product_attention(q, k, v, scale=scale).transpose(1, 2)
    attn = attn_raw * gate.unsqueeze(-1)
    attn_out = layer.out_proj(attn.reshape(B, L, layer.num_heads * layer.head_dim))
    residual = attn_out + layer.ff(layer.ff_norm(x_t + attn_out))
    next_x = (x_t + residual).transpose(0, 1)
    return next_x, {
        "q": q,
        "k": k,
        "v": v,
        "attn_raw": attn_raw,
        "next_x": next_x,
    }


def _layer_step_encode(
    layer,
    x: torch.Tensor,
    y_emb: torch.Tensor,
    eval_pos: int,
    scale_mode: str,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], dict[str, torch.Tensor]]:
    x_t = x.transpose(0, 1)
    y_t = y_emb.transpose(0, 1)
    B, L, _ = x_t.size()

    h = layer.attn_norm(x_t)
    q = layer.q_proj(h)
    gate = torch.sigmoid(layer.q_gate(q))
    k = layer.k_proj(h[:, :eval_pos])
    v = layer.v_proj(torch.cat([h[:, :eval_pos], y_t], dim=-1))

    q = q.view(B, L, layer.num_heads, layer.head_dim).transpose(1, 2)
    k = k.view(B, eval_pos, layer.num_heads, layer.head_dim).transpose(1, 2)
    v = v.view(B, eval_pos, layer.num_heads, layer.head_dim).transpose(1, 2)
    q, k = layer.q_norm(q), layer.k_norm(k)

    scale = _get_scale_value(
        layer, eval_pos, device=q.device, q_dtype=q.dtype, scale_mode=scale_mode
    )
    attn_raw = F.scaled_dot_product_attention(q, k, v, scale=scale).transpose(1, 2)
    attn = attn_raw * gate.unsqueeze(-1)
    attn_out = layer.out_proj(attn.reshape(B, L, layer.num_heads * layer.head_dim))
    residual = attn_out + layer.ff(layer.ff_norm(x_t + attn_out))
    next_x = (x_t + residual).transpose(0, 1)
    return next_x, (k, v), {"q": q, "k": k, "v": v, "attn_raw": attn_raw}


def _layer_step_query(
    layer,
    x_qry: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eval_pos: int,
    scale_mode: str,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    x_t = x_qry.transpose(0, 1)
    B, L, _ = x_t.size()
    if k.shape[0] != B:
        k = k.expand(B, -1, -1, -1)
        v = v.expand(B, -1, -1, -1)
    h = layer.attn_norm(x_t)
    q = layer.q_proj(h)
    gate = torch.sigmoid(layer.q_gate(q))
    q = q.view(B, L, layer.num_heads, layer.head_dim).transpose(1, 2)
    q = layer.q_norm(q)

    scale = _get_scale_value(
        layer, eval_pos, device=q.device, q_dtype=q.dtype, scale_mode=scale_mode
    )
    attn_raw = F.scaled_dot_product_attention(q, k, v, scale=scale).transpose(1, 2)
    attn = attn_raw * gate.unsqueeze(-1)
    attn_out = layer.out_proj(attn.reshape(B, L, layer.num_heads * layer.head_dim))
    residual = attn_out + layer.ff(layer.ff_norm(x_t + attn_out))
    next_x = (x_t + residual).transpose(0, 1)
    return next_x, {"q": q, "attn_raw": attn_raw, "next_x": next_x}


@torch.no_grad()
def _run_full_custom(
    model: TabDPTModel,
    x_ctx: torch.Tensor,
    y_ctx: torch.Tensor,
    x_qry: torch.Tensor,
    *,
    backends: list[SDPBackend],
    use_autocast: bool,
    stats_dtype: str,
    scale_mode: str,
    record_layers: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run full sequence forward pass with explicit backend/precision/scale controls."""
    n_ctx = y_ctx.shape[1]
    n_think = model.n_thinking_rows
    eval_pos = n_ctx + n_think
    w_dtype = model.encoder.weight.dtype

    x_full = torch.cat([x_ctx, x_qry], dim=1).transpose(0, 1)  # (L, 1, F)
    y_t = y_ctx.transpose(0, 1)  # (n_ctx, 1)

    if stats_dtype == "fp32":
        xc_pp, stats = _preprocess_fp32_stats(x_ctx.transpose(0, 1), model.clip_sigma)
        xq_pp = _apply_stats(x_qry.transpose(0, 1), stats, torch.float32)
        x_pp = torch.cat([xc_pp, xq_pp], dim=0).to(dtype=w_dtype)
    else:
        x_in = x_full.to(dtype=w_dtype)
        x_pp = clip_outliers(x_in, eval_pos=n_ctx, n_sigma=model.clip_sigma)
        x_pp = normalize_data(x_pp, eval_pos=n_ctx)
        x_pp = clip_outliers(x_pp, eval_pos=n_ctx, n_sigma=model.clip_sigma)
        x_pp = torch.nan_to_num(x_pp, nan=0.0, posinf=0.0, neginf=0.0)
        stats = {}

    info: dict[str, Any] = {}
    if record_layers:
        info["x_ctx_pp"] = x_pp[:n_ctx].detach().cpu()
        info["x_qry_pp"] = x_pp[n_ctx:].detach().cpu()
        info["stats"] = {k: v.detach().cpu() for k, v in stats.items()}

    ctx_mgr = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_autocast
        else contextlib.nullcontext()
    )
    with ctx_mgr, sdpa_kernel(backends):
        src = model.enc_norm(model.encoder(x_pp))
        if record_layers:
            info["enc_ctx"] = src[:n_ctx].detach().cpu()
            info["enc_qry"] = src[n_ctx:].detach().cpu()
        if n_think > 0:
            src = torch.cat(
                [model.thinking_embed.unsqueeze(1).expand(n_think, 1, -1), src], dim=0
            )
        layer_snaps = []
        for l_idx, layer in enumerate(model.transformer_encoder):
            y_cls = y_t.long().clamp(min=0, max=model.n_out - 1)
            y_emb = model.cls_y_encoders[l_idx](y_cls)
            if n_think > 0:
                y_emb = torch.cat(
                    [y_emb.new_zeros(n_think, 1, y_emb.shape[-1]), y_emb], dim=0
                )
            src, snap = _layer_step_full(layer, src, y_emb, eval_pos, scale_mode)
            if record_layers:
                # Keep compact query slice + tiny context sample on CPU to stay well under RAM
                ctx_sample_idx = torch.tensor([0, 64, 1000, n_ctx + n_think - 1])
                layer_snaps.append(
                    {
                        "k_sample": snap["k"][:, :, ctx_sample_idx, :].detach().cpu(),
                        "v_sample": snap["v"][:, :, ctx_sample_idx, :].detach().cpu(),
                        "q_qry": snap["q"][:, :, eval_pos:, :].detach().cpu(),
                        "attn_qry": snap["attn_raw"][:, eval_pos:, :, :].detach().cpu(),
                        "src_qry": snap["next_x"][eval_pos:].detach().cpu(),
                        "src_ctx_sample": snap["next_x"][ctx_sample_idx].detach().cpu(),
                    }
                )
        if record_layers:
            info["layers"] = layer_snaps
        logits = model.head(src[eval_pos:].float())
    return logits, info


@torch.no_grad()
def _encode_custom(
    model: TabDPTModel,
    x_ctx: torch.Tensor,
    y_ctx: torch.Tensor,
    *,
    backends: list[SDPBackend],
    use_autocast: bool,
    stats_dtype: str,
    scale_mode: str,
    record_layers: bool = False,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], int, dict[str, torch.Tensor], dict]:
    n_ctx = y_ctx.shape[1]
    n_think = model.n_thinking_rows
    eval_pos = n_ctx + n_think
    w_dtype = model.encoder.weight.dtype

    xc_t = x_ctx.transpose(0, 1)
    y_t = y_ctx.transpose(0, 1)

    if stats_dtype == "fp32":
        xc_pp, stats = _preprocess_fp32_stats(xc_t, model.clip_sigma)
        xc_pp = xc_pp.to(dtype=w_dtype)
    else:
        xc_in = xc_t.to(dtype=w_dtype)
        mask1 = ~torch.isnan(xc_in)
        mean1 = maskmean(xc_in, mask1, dim=0)
        std1 = maskstd(xc_in, mask1, dim=0)
        cutoff1 = model.clip_sigma * std1
        mask1 &= cutoff1 >= torch.abs(xc_in - mean1)
        cutoff1 = model.clip_sigma * maskstd(xc_in, mask1, dim=0)
        c1_min, c1_max = mean1 - cutoff1, mean1 + cutoff1
        xc_in = torch.clip(xc_in, c1_min, c1_max)

        mask2 = ~torch.isnan(xc_in)
        mean2 = maskmean(xc_in, mask2, dim=0)
        std2 = maskstd(xc_in, mask2, dim=0) + 1e-6
        xc_in = (xc_in - mean2) / std2

        mask3 = ~torch.isnan(xc_in)
        mean3 = maskmean(xc_in, mask3, dim=0)
        cutoff3 = model.clip_sigma * maskstd(xc_in, mask3, dim=0)
        mask3 &= cutoff3 >= torch.abs(xc_in - mean3)
        cutoff3 = model.clip_sigma * maskstd(xc_in, mask3, dim=0)
        c3_min, c3_max = mean3 - cutoff3, mean3 + cutoff3
        xc_pp = torch.nan_to_num(
            torch.clip(xc_in, c3_min, c3_max), nan=0.0, posinf=0.0, neginf=0.0
        )
        stats = {
            "c1_min": c1_min,
            "c1_max": c1_max,
            "norm_mean": mean2,
            "norm_std": std2,
            "c3_min": c3_min,
            "c3_max": c3_max,
        }

    info: dict[str, Any] = {}
    if record_layers:
        info["x_ctx_pp"] = xc_pp.detach().cpu()
        info["stats"] = {k: v.detach().cpu() for k, v in stats.items()}

    kv_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
    ctx_mgr = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_autocast
        else contextlib.nullcontext()
    )
    with ctx_mgr, sdpa_kernel(backends):
        src = model.enc_norm(model.encoder(xc_pp))
        if record_layers:
            info["enc_ctx"] = src.detach().cpu()
        if n_think > 0:
            src = torch.cat(
                [model.thinking_embed.unsqueeze(1).expand(n_think, 1, -1), src], dim=0
            )
        layer_snaps = []
        for l_idx, layer in enumerate(model.transformer_encoder):
            y_cls = y_t.long().clamp(min=0, max=model.n_out - 1)
            y_emb = model.cls_y_encoders[l_idx](y_cls)
            if n_think > 0:
                y_emb = torch.cat(
                    [y_emb.new_zeros(n_think, 1, y_emb.shape[-1]), y_emb], dim=0
                )
            src, (k, v), _ = _layer_step_encode(layer, src, y_emb, eval_pos, scale_mode)
            kv_cache.append((k, v))
            if record_layers:
                ctx_sample_idx = torch.tensor([0, 64, 1000, n_ctx + n_think - 1])
                layer_snaps.append(
                    {
                        "k_sample": k[:, :, ctx_sample_idx, :].detach().cpu(),
                        "v_sample": v[:, :, ctx_sample_idx, :].detach().cpu(),
                        "src_ctx_sample": src[ctx_sample_idx].detach().cpu(),
                    }
                )
        if record_layers:
            info["layers"] = layer_snaps
    return kv_cache, n_ctx, stats, info


@torch.no_grad()
def _query_custom(
    model: TabDPTModel,
    x_qry: torch.Tensor,
    kv_cache: list[tuple[torch.Tensor, torch.Tensor]],
    n_ctx: int,
    stats: dict[str, torch.Tensor],
    *,
    backends: list[SDPBackend],
    use_autocast: bool,
    stats_dtype: str,
    scale_mode: str,
    record_layers: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    eval_pos = n_ctx + model.n_thinking_rows
    w_dtype = model.encoder.weight.dtype
    xq_t = x_qry.transpose(0, 1)  # (M, 1, F)
    apply_dt = torch.float32 if stats_dtype == "fp32" else w_dtype
    xq_pp = _apply_stats(xq_t, stats, apply_dt).to(dtype=w_dtype)

    info: dict[str, Any] = {}
    if record_layers:
        info["x_qry_pp"] = xq_pp.detach().cpu()

    ctx_mgr = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_autocast
        else contextlib.nullcontext()
    )
    with ctx_mgr, sdpa_kernel(backends):
        src_qry = model.enc_norm(model.encoder(xq_pp))
        if record_layers:
            info["enc_qry"] = src_qry.detach().cpu()
        layer_snaps = []
        for l_idx, layer in enumerate(model.transformer_encoder):
            k, v = kv_cache[l_idx]
            src_qry, snap = _layer_step_query(
                layer,
                src_qry,
                k.to(dtype=w_dtype),
                v.to(dtype=w_dtype),
                eval_pos,
                scale_mode,
            )
            if record_layers:
                layer_snaps.append(
                    {
                        "q_qry": snap["q"].detach().cpu(),
                        "attn_qry": snap["attn_raw"].detach().cpu(),
                        "src_qry": snap["next_x"].detach().cpu(),
                    }
                )
        if record_layers:
            info["layers"] = layer_snaps
        logits = model.head(src_qry.float())
    return logits, info


@torch.no_grad()
def _query_batched(
    model: TabDPTModel,
    x_all: torch.Tensor,
    kv_cache: list[tuple[torch.Tensor, torch.Tensor]],
    n_ctx: int,
    stats: dict[str, torch.Tensor],
    *,
    backends: list[SDPBackend],
    use_autocast: bool,
    stats_dtype: str,
    scale_mode: str,
    batch_size: int = 64,
) -> np.ndarray:
    """Predict probabilities for (N, F) queries using kv_cache in chunks."""
    probs_out = []
    n = x_all.shape[0]
    for start in range(0, n, batch_size):
        chunk = x_all[start : start + batch_size].unsqueeze(0)
        logits, _ = _query_custom(
            model,
            chunk,
            kv_cache,
            n_ctx,
            stats,
            backends=backends,
            use_autocast=use_autocast,
            stats_dtype=stats_dtype,
            scale_mode=scale_mode,
        )
        p = F.softmax(logits.squeeze(1)[..., :16].float(), dim=-1).cpu().numpy()
        probs_out.append(p)
    return np.concatenate(probs_out, axis=0)


@torch.no_grad()
def _time_single_query(
    model: TabDPTModel,
    x_one: torch.Tensor,
    kv_cache: list[tuple[torch.Tensor, torch.Tensor]],
    n_ctx: int,
    stats: dict[str, torch.Tensor],
    *,
    backends: list[SDPBackend],
    use_autocast: bool,
    stats_dtype: str,
    scale_mode: str,
    warmup: int = 5,
    iters: int = 30,
) -> dict[str, float]:
    for _ in range(warmup):
        _query_custom(
            model,
            x_one,
            kv_cache,
            n_ctx,
            stats,
            backends=backends,
            use_autocast=use_autocast,
            stats_dtype=stats_dtype,
            scale_mode=scale_mode,
        )
    _sync()
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _query_custom(
            model,
            x_one,
            kv_cache,
            n_ctx,
            stats,
            backends=backends,
            use_autocast=use_autocast,
            stats_dtype=stats_dtype,
            scale_mode=scale_mode,
        )
        _sync()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms)
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
    }


def _kv_bytes(kv_cache: list[tuple[torch.Tensor, torch.Tensor]]) -> int:
    return sum(
        (k.numel() * k.element_size() + v.numel() * v.element_size())
        for k, v in kv_cache
    )


def _model_bytes(model: TabDPTModel) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters())


def _diff_layers(full_info: dict, enc_info: dict, qry_info: dict) -> dict[str, Any]:
    def _mx(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a.float() - b.float()).abs().max().item())

    out: dict[str, Any] = {
        "x_ctx_pp_max_diff": _mx(full_info["x_ctx_pp"], enc_info["x_ctx_pp"]),
        "x_qry_pp_max_diff": _mx(full_info["x_qry_pp"], qry_info["x_qry_pp"]),
        "enc_ctx_max_diff": _mx(full_info["enc_ctx"], enc_info["enc_ctx"]),
        "enc_qry_max_diff": _mx(full_info["enc_qry"], qry_info["enc_qry"]),
        "layers": [],
    }
    for l_idx in range(len(full_info["layers"])):
        fl = full_info["layers"][l_idx]
        el = enc_info["layers"][l_idx]
        ql = qry_info["layers"][l_idx]
        out["layers"].append(
            {
                "layer": l_idx,
                "k_sample_diff": _mx(fl["k_sample"], el["k_sample"]),
                "v_sample_diff": _mx(fl["v_sample"], el["v_sample"]),
                "src_ctx_sample_diff": _mx(fl["src_ctx_sample"], el["src_ctx_sample"]),
                "q_qry_diff": _mx(fl["q_qry"], ql["q_qry"]),
                "attn_qry_diff": _mx(fl["attn_qry"], ql["attn_qry"]),
                "src_qry_diff": _mx(fl["src_qry"], ql["src_qry"]),
            }
        )
    return out


def _direct_sdpa_scale_probe(device: torch.device) -> dict[str, Any]:
    """Directly test F.scaled_dot_product_attention with 0-d Tensor vs float scale."""
    backends = _available_backends()
    results: dict[str, Any] = {}
    torch.manual_seed(0)
    for q_len, kv_len in [(1, 74032), (8, 74032), (74032, 74032)]:
        q = torch.randn(1, 8, q_len, 64, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 8, kv_len, 64, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 8, kv_len, 64, device=device, dtype=torch.bfloat16)
        scale_t = torch.tensor(0.76171875, device=device, dtype=torch.bfloat16)
        scale_f = float(scale_t.item())
        for bname, bend in backends.items():
            if bname == "MATH" and q_len * kv_len > 8 * 1024 * 1024:
                results[f"q{q_len}_kv{kv_len}_{bname}"] = {"skipped": "oom_guard"}
                continue
            entry: dict[str, Any] = {}
            try:
                with sdpa_kernel([bend]):
                    out_t = F.scaled_dot_product_attention(q, k, v, scale=scale_t)
                    out_f = F.scaled_dot_product_attention(q, k, v, scale=scale_f)
                    out_n = F.scaled_dot_product_attention(q, k, v, scale=None)
                entry["tensor_vs_float_max_diff"] = float(
                    (out_t.float() - out_f.float()).abs().max().item()
                )
                entry["tensor_vs_none_max_diff"] = float(
                    (out_t.float() - out_n.float()).abs().max().item()
                )
                entry["float_vs_none_max_diff"] = float(
                    (out_f.float() - out_n.float()).abs().max().item()
                )
                entry["out_std_float"] = float(out_f.float().std().item())
                entry["out_std_tensor"] = float(out_t.float().std().item())
                entry["out_std_none"] = float(out_n.float().std().item())
            except RuntimeError as e:
                entry["error"] = f"{type(e).__name__}: {e}"
            results[f"q{q_len}_kv{kv_len}_{bname}"] = entry
        del q, k, v
        _clear_cuda()
    return results


def _build_model(
    weights_path: Path, device: torch.device, dtype: torch.dtype
) -> TabDPTModel:
    settings = dict(MODEL_CONFIG["settings"])
    settings["use_flash"] = device.type == "cuda"
    model = TabDPTModel(**settings)
    state_dict = load_file(str(weights_path))
    model.load_state_dict(state_dict)
    model.to(device=device, dtype=dtype).eval()
    return model


def _reproduce_data_loader_eval_indices(
    y_full: np.ndarray, eval_n: int = 2000, seed: int = 42
) -> np.ndarray:
    """Mirror prepare_benchmark_datasets(train_ratio=0.8, eval_sample_size=2000, seed=42)."""
    rng = np.random.default_rng(seed)
    test_indices = []
    for c in range(16):
        c_idxs = np.where(y_full == c)[0]
        rng.shuffle(c_idxs)
        split_point = int(len(c_idxs) * 0.8)
        test_indices.extend(c_idxs[split_point:])
    test_indices = np.array(test_indices)
    rng.shuffle(test_indices)
    sub_test = []
    for c in np.unique(y_full[test_indices]):
        c_test_idxs = test_indices[y_full[test_indices] == c]
        quota = max(1, round(eval_n * (len(c_test_idxs) / len(test_indices))))
        sub_test.extend(c_test_idxs[:quota])
    sub_test = list(dict.fromkeys(sub_test))
    if len(sub_test) < eval_n:
        remaining = [idx for idx in test_indices if idx not in set(sub_test)]
        sub_test.extend(remaining[: eval_n - len(sub_test)])
    return np.array(sub_test[:eval_n])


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
        default=REPO_ROOT / "data/benchmark_output/kv_cache_diag.json",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backends = _available_backends()
    default_backends = [
        b
        for k, b in backends.items()
        if k in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH")
    ]

    report: dict[str, Any] = {"phase0": {}, "phase1": {}, "phase2": {}, "phase3": {}}

    # ---- Load data ----
    x_ctx_cpu = torch.load(args.context, map_location="cpu").float()
    y_ctx_cpu = torch.load(args.y, map_location="cpu").long()
    may = np.load(args.may2016, allow_pickle=True)
    x_may_np = may["X"].astype(np.float32)
    y_may_np = may["y"].astype(np.int64)

    ctx_hashes = _row_hash_set(x_ctx_cpu.numpy())
    may_overlap = np.array(
        [
            np.ascontiguousarray(x_may_np[i]).tobytes() in ctx_hashes
            for i in range(len(x_may_np))
        ]
    )
    may_heldout_idxs = np.where(~may_overlap)[0]

    # Pick deterministic 8-row evaluation slices
    y_ctx_np = y_ctx_cpu.numpy()
    in_ctx_sel_512 = _select_indices(y_ctx_np[:512], 4, 4)
    in_ctx_sel_full = _select_indices(y_ctx_np, 4, 4)
    heldout_pool_y = y_may_np[may_heldout_idxs]
    heldout_rel = _select_indices(heldout_pool_y, 4, 4)
    heldout_sel = may_heldout_idxs[heldout_rel].tolist()

    # 2,000-row eval indices (reproducing data_loader.py & disjoint may2016)
    dl_2000_idxs = _reproduce_data_loader_eval_indices(y_ctx_np, 2000, seed=42)
    may_2000_idxs = may_heldout_idxs[:2000]

    # ---- Phase 0 ----
    p0: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "available_sdp_backends": list(backends.keys()),
        "context_shape": list(x_ctx_cpu.shape),
        "may2016_shape": list(x_may_np.shape),
        "may2016_exact_overlap_with_context": int(may_overlap.sum()),
        "in_ctx_sel_full": in_ctx_sel_full,
        "heldout_sel": heldout_sel,
        "dl_2000_overlap_with_context": len(dl_2000_idxs),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        p0.update(
            {
                "gpu_name": props.name,
                "compute_capability": [props.major, props.minor],
                "vram_bytes": props.total_memory,
                "flash_sdp_enabled": torch.backends.cuda.flash_sdp_enabled(),
                "mem_efficient_sdp_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
                "math_sdp_enabled": torch.backends.cuda.math_sdp_enabled(),
                "cudnn_sdp_enabled": getattr(
                    torch.backends.cuda, "cudnn_sdp_enabled", lambda: None
                )(),
            }
        )
    print("=== PHASE 0: Direct SDPA scale probe ===", flush=True)
    p0["direct_sdpa_scale_probe"] = _direct_sdpa_scale_probe(device)
    print(json.dumps(p0["direct_sdpa_scale_probe"], indent=2), flush=True)

    # Scale value comparison at eval_pos=74032 and 4160
    model_bf16 = _build_model(args.weights, device, torch.bfloat16)
    layer0 = model_bf16.transformer_encoder[0]
    p0["scale_values"] = {}
    for ep in [576, 4160, 16448, 74032]:
        b_bf16 = float(
            layer0.get_scale_param(ep, device=device, dtype=torch.bfloat16).item()
        )
        b_fp32 = float(
            layer0.get_scale_param(ep, device=device, dtype=torch.float32).item()
        )
        p0["scale_values"][str(ep)] = {
            "eval_pos_as_bf16": float(torch.as_tensor(ep, dtype=torch.bfloat16).item()),
            "beta_bf16": b_bf16,
            "beta_fp32": b_fp32,
            "scale_bf16": float(
                (torch.tensor(1.0 / 8.0, dtype=torch.bfloat16) * b_bf16).item()
            ),
            "scale_fp32": (1.0 / 8.0) * b_fp32,
            "kappa_bf16": float(layer0.kappa.item()),
        }
    print("Scale values:", json.dumps(p0["scale_values"], indent=2), flush=True)

    # Eager determinism check
    x_ctx_gpu = x_ctx_cpu.to(device=device).unsqueeze(0)
    y_ctx_gpu = y_ctx_cpu.to(device=device).unsqueeze(0)
    with torch.no_grad():
        kv1, _n1, s1 = model_bf16.encode_context(
            x_ctx_gpu.to(torch.bfloat16), y_ctx_gpu, is_cls=True
        )
        kv2, _n2, s2 = model_bf16.encode_context(
            x_ctx_gpu.to(torch.bfloat16), y_ctx_gpu, is_cls=True
        )
        det_k = max(
            float((kv1[i][0] - kv2[i][0]).abs().max().item()) for i in range(len(kv1))
        )
        det_v = max(
            float((kv1[i][1] - kv2[i][1]).abs().max().item()) for i in range(len(kv1))
        )
        det_s = max(float((s1[k] - s2[k]).abs().max().item()) for k in s1)
    p0["eager_determinism"] = {"max_dk": det_k, "max_dv": det_v, "max_ds": det_s}
    del kv1, kv2, s1, s2
    _clear_cuda()
    report["phase0"] = p0
    print(f"Determinism: dk={det_k}, dv={det_v}, ds={det_s}", flush=True)

    # ---- Phase 1: n_ctx sweep ----
    print("=== PHASE 1: n_ctx & query-type sweep ===", flush=True)
    x_may_gpu = torch.from_numpy(x_may_np).to(device=device)
    for wmode in ["bf16_weights", "fp32_weights_autocast"]:
        if wmode == "bf16_weights":
            m = model_bf16
            stats_dt = "bf16"
        else:
            m = _build_model(args.weights, device, torch.float32)
            stats_dt = "fp32"
        report["phase1"][wmode] = {}
        for n_ctx in [512, 4096, 16384, 73968]:
            xc = x_ctx_gpu[:, :n_ctx, :]
            yc = y_ctx_gpu[:, :n_ctx]
            sel_in = (
                in_ctx_sel_512
                if n_ctx == 512
                else _select_indices(y_ctx_np[:n_ctx], 4, 4)
            )
            q_in = x_ctx_gpu[:, sel_in, :]
            q_out = x_may_gpu[heldout_sel].unsqueeze(0)
            kv, n_ret, st, _ = _encode_custom(
                m,
                xc,
                yc,
                backends=default_backends,
                use_autocast=True,
                stats_dtype=stats_dt,
                scale_mode="tensor_bf16",
            )
            entry = {}
            for qname, q_t in [("in_context", q_in), ("held_out", q_out)]:
                if wmode == "bf16_weights":
                    with torch.no_grad():
                        lf_native = m(
                            torch.cat(
                                [xc.to(torch.bfloat16), q_t.to(torch.bfloat16)], dim=1
                            ),
                            yc,
                            is_cls=True,
                        )
                        lc_native = m.predict_with_cache(
                            q_t.to(torch.bfloat16), kv, n_ret, st
                        )
                else:
                    lf_native, _ = _run_full_custom(
                        m,
                        xc,
                        yc,
                        q_t,
                        backends=default_backends,
                        use_autocast=True,
                        stats_dtype=stats_dt,
                        scale_mode="tensor_bf16",
                    )
                    lc_native, _ = _query_custom(
                        m,
                        q_t,
                        kv,
                        n_ret,
                        st,
                        backends=default_backends,
                        use_autocast=True,
                        stats_dtype=stats_dt,
                        scale_mode="tensor_bf16",
                    )
                entry[qname] = _stats_summary(lf_native, lc_native)
                print(
                    f"[{wmode} n_ctx={n_ctx} {qname}] max_dp={entry[qname]['max_dp']:.4f} "
                    f"argmatch={entry[qname]['argmax_match_rate']:.2f} "
                    f"max_p_full={entry[qname]['mean_max_p_full']:.4f} "
                    f"max_p_cache={entry[qname]['mean_max_p_cache']:.4f}",
                    flush=True,
                )
            report["phase1"][wmode][str(n_ctx)] = entry
            del kv, st
            _clear_cuda()
        if wmode != "bf16_weights":
            del m
            _clear_cuda()

    # ---- Phase 2: Layer-by-layer diff (73968 & 4096) ----
    print("=== PHASE 2: Layer-by-layer diff ===", flush=True)
    for tag, n_ctx, stats_dt in [
        ("bf16_n4096", 4096, "bf16"),
        ("bf16_n73968", 73968, "bf16"),
    ]:
        xc = x_ctx_gpu[:, :n_ctx, :]
        yc = y_ctx_gpu[:, :n_ctx]
        sel_in = _select_indices(y_ctx_np[:n_ctx], 4, 4)
        q_in = x_ctx_gpu[:, sel_in, :]
        lf, f_info = _run_full_custom(
            model_bf16,
            xc,
            yc,
            q_in,
            backends=default_backends,
            use_autocast=True,
            stats_dtype=stats_dt,
            scale_mode="tensor_bf16",
            record_layers=True,
        )
        kv, n_ret, st, e_info = _encode_custom(
            model_bf16,
            xc,
            yc,
            backends=default_backends,
            use_autocast=True,
            stats_dtype=stats_dt,
            scale_mode="tensor_bf16",
            record_layers=True,
        )
        lc, q_info = _query_custom(
            model_bf16,
            q_in,
            kv,
            n_ret,
            st,
            backends=default_backends,
            use_autocast=True,
            stats_dtype=stats_dt,
            scale_mode="tensor_bf16",
            record_layers=True,
        )
        ldiff = _diff_layers(f_info, e_info, q_info)
        ldiff["logits_probs"] = _stats_summary(lf, lc)
        report["phase2"][tag] = ldiff
        print(
            f"[{tag}] x_ctx_diff={ldiff['x_ctx_pp_max_diff']:.5f} enc_qry_diff={ldiff['enc_qry_max_diff']:.5f} "
            f"max_dp={ldiff['logits_probs']['max_dp']:.4f}",
            flush=True,
        )
        for row in ldiff["layers"][:6] + ldiff["layers"][-3:]:
            print(
                f"  L{row['layer']:02d}: k={row['k_sample_diff']:.5f} v={row['v_sample_diff']:.5f} "
                f"q={row['q_qry_diff']:.5f} attn={row['attn_qry_diff']:.5f} src_q={row['src_qry_diff']:.5f}",
                flush=True,
            )
        del kv, st, f_info, e_info, q_info
        _clear_cuda()

    # Preprocessing bf16 vs fp32 stats diff at 73968
    xc_fp32_pp, st_fp32 = _preprocess_fp32_stats(x_ctx_gpu.transpose(0, 1), 8.0)
    _, _, st_bf16, _ = _encode_custom(
        model_bf16,
        x_ctx_gpu,
        y_ctx_gpu,
        backends=default_backends,
        use_autocast=True,
        stats_dtype="bf16",
        scale_mode="tensor_bf16",
    )
    report["phase2"]["stats_bf16_vs_fp32"] = {
        k: float((st_bf16[k].float() - st_fp32[k].float()).abs().max().item())
        for k in st_fp32
    }
    del st_bf16, st_fp32, xc_fp32_pp
    _clear_cuda()

    # ---- Phase 3A: SDPA backend & scale_mode matrix at n_ctx=4096 vs fp32+MATH ----
    print(
        "=== PHASE 3A: n_ctx=4096 backend x scale matrix vs fp32+MATH ===", flush=True
    )
    xc4 = x_ctx_gpu[:, :4096, :]
    yc4 = y_ctx_gpu[:, :4096]
    sel4 = _select_indices(y_ctx_np[:4096], 4, 4)
    q4_in = x_ctx_gpu[:, sel4, :]
    q4_out = x_may_gpu[heldout_sel].unsqueeze(0)

    model_fp32 = _build_model(args.weights, device, torch.float32)
    ref_full_in, _ = _run_full_custom(
        model_fp32,
        xc4,
        yc4,
        q4_in,
        backends=[SDPBackend.MATH],
        use_autocast=False,
        stats_dtype="fp32",
        scale_mode="fp32_compute_float",
    )
    ref_full_out, _ = _run_full_custom(
        model_fp32,
        xc4,
        yc4,
        q4_out,
        backends=[SDPBackend.MATH],
        use_autocast=False,
        stats_dtype="fp32",
        scale_mode="fp32_compute_float",
    )
    p3a: dict[str, Any] = {}
    for bname, bend in backends.items():
        for smode in [
            "tensor_bf16",
            "python_float",
            "fp32_compute_float",
            "none_default",
        ]:
            key = f"{bname}__{smode}"
            try:
                lf, _ = _run_full_custom(
                    model_bf16,
                    xc4,
                    yc4,
                    q4_in,
                    backends=[bend],
                    use_autocast=True,
                    stats_dtype="bf16",
                    scale_mode=smode,
                )
                kv, n_ret, st, _ = _encode_custom(
                    model_bf16,
                    xc4,
                    yc4,
                    backends=[bend],
                    use_autocast=True,
                    stats_dtype="bf16",
                    scale_mode=smode,
                )
                lc, _ = _query_custom(
                    model_bf16,
                    q4_in,
                    kv,
                    n_ret,
                    st,
                    backends=[bend],
                    use_autocast=True,
                    stats_dtype="bf16",
                    scale_mode=smode,
                )
                lc_out, _ = _query_custom(
                    model_bf16,
                    q4_out,
                    kv,
                    n_ret,
                    st,
                    backends=[bend],
                    use_autocast=True,
                    stats_dtype="bf16",
                    scale_mode=smode,
                )
                p3a[key] = {
                    "full_vs_cache_in": _stats_summary(lf, lc),
                    "full_vs_ref_in": _stats_summary(ref_full_in, lf),
                    "cache_vs_ref_in": _stats_summary(ref_full_in, lc),
                    "cache_vs_ref_out": _stats_summary(ref_full_out, lc_out),
                }
                print(
                    f"[4k {key}] f_vs_c={p3a[key]['full_vs_cache_in']['max_dp']:.4f} "
                    f"c_vs_ref={p3a[key]['cache_vs_ref_in']['max_dp']:.4f}",
                    flush=True,
                )
                del kv, st
            except RuntimeError as e:
                p3a[key] = {"error": f"{type(e).__name__}: {e}"}
                print(f"[4k {key}] ERROR: {e}", flush=True)
            _clear_cuda()
    report["phase3"]["n4096_backend_x_scale"] = p3a
    del ref_full_in, ref_full_out

    # ---- Phase 3B: n_ctx=73968 backend x scale x precision matrix ----
    print("=== PHASE 3B: n_ctx=73968 ablations ===", flush=True)
    q_in = x_ctx_gpu[:, in_ctx_sel_full, :]
    q_out = x_may_gpu[heldout_sel].unsqueeze(0)
    p3b: dict[str, Any] = {}

    configs_73k = [
        (
            "cur_bf16w_bf16s_tscale_default",
            model_bf16,
            default_backends,
            default_backends,
            default_backends,
            True,
            "bf16",
            "tensor_bf16",
        ),
        (
            "bf16w_bf16s_fscale_default",
            model_bf16,
            default_backends,
            default_backends,
            default_backends,
            True,
            "bf16",
            "python_float",
        ),
        (
            "bf16w_bf16s_noscale_default",
            model_bf16,
            default_backends,
            default_backends,
            default_backends,
            True,
            "bf16",
            "none_default",
        ),
        (
            "bf16w_fp32s_fscale_default",
            model_bf16,
            default_backends,
            default_backends,
            default_backends,
            True,
            "fp32",
            "fp32_compute_float",
        ),
        (
            "fp32w_ac_fp32s_tscale_default",
            model_fp32,
            default_backends,
            default_backends,
            default_backends,
            True,
            "fp32",
            "tensor_bf16",
        ),
        (
            "fp32w_ac_fp32s_fscale_default",
            model_fp32,
            default_backends,
            default_backends,
            default_backends,
            True,
            "fp32",
            "fp32_compute_float",
        ),
        (
            "bf16w_bf16s_fscale_all_flash",
            model_bf16,
            [backends["FLASH_ATTENTION"]],
            [backends["FLASH_ATTENTION"]],
            [backends["FLASH_ATTENTION"]],
            True,
            "bf16",
            "python_float",
        ),
        (
            "bf16w_bf16s_fscale_all_eff",
            model_bf16,
            [backends["EFFICIENT_ATTENTION"]],
            [backends["EFFICIENT_ATTENTION"]],
            [backends["EFFICIENT_ATTENTION"]],
            True,
            "bf16",
            "python_float",
        ),
        (
            "bf16w_bf16s_fscale_encF_qM",
            model_bf16,
            [backends["FLASH_ATTENTION"]],
            [backends["FLASH_ATTENTION"]],
            [backends["MATH"]],
            True,
            "bf16",
            "python_float",
        ),
        (
            "bf16w_bf16s_fscale_encE_qM",
            model_bf16,
            [backends["EFFICIENT_ATTENTION"]],
            [backends["EFFICIENT_ATTENTION"]],
            [backends["MATH"]],
            True,
            "bf16",
            "python_float",
        ),
        (
            "bf16w_fp32s_fscale_all_eff",
            model_bf16,
            [backends["EFFICIENT_ATTENTION"]],
            [backends["EFFICIENT_ATTENTION"]],
            [backends["EFFICIENT_ATTENTION"]],
            True,
            "fp32",
            "fp32_compute_float",
        ),
        (
            "fp32w_ac_fp32s_fscale_all_eff",
            model_fp32,
            [backends["EFFICIENT_ATTENTION"]],
            [backends["EFFICIENT_ATTENTION"]],
            [backends["EFFICIENT_ATTENTION"]],
            True,
            "fp32",
            "fp32_compute_float",
        ),
        (
            "fp32w_ac_fp32s_fscale_all_flash",
            model_fp32,
            [backends["FLASH_ATTENTION"]],
            [backends["FLASH_ATTENTION"]],
            [backends["FLASH_ATTENTION"]],
            True,
            "fp32",
            "fp32_compute_float",
        ),
    ]
    if "CUDNN_ATTENTION" in backends:
        cb = [backends["CUDNN_ATTENTION"]]
        configs_73k.append(
            (
                "bf16w_bf16s_fscale_all_cudnn",
                model_bf16,
                cb,
                cb,
                cb,
                True,
                "bf16",
                "python_float",
            )
        )

    # Also try pure fp32 with EFFICIENT_ATTENTION (no autocast) if VRAM permits
    configs_73k.append(
        (
            "pure_fp32_eff",
            model_fp32,
            [backends["EFFICIENT_ATTENTION"]],
            [backends["EFFICIENT_ATTENTION"]],
            [backends["EFFICIENT_ATTENTION"]],
            False,
            "fp32",
            "fp32_compute_float",
        )
    )

    x_dl_2000_gpu = x_ctx_gpu[0, dl_2000_idxs, :]
    y_dl_2000_np = y_ctx_np[dl_2000_idxs]
    x_may_2000_gpu = x_may_gpu[may_2000_idxs]
    y_may_2000_np = y_may_np[may_2000_idxs]

    # Store full_logits reference of pure_fp32_eff or fp32w_ac_fp32s_fscale_all_eff for cross-comparison
    ref_73k_in = None

    for name, mdl, f_be, e_be, q_be, use_ac, s_dt, smode in configs_73k:
        _clear_cuda()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        entry: dict[str, Any] = {}
        try:
            t_enc0 = time.perf_counter()
            kv, n_ret, st, _ = _encode_custom(
                mdl,
                x_ctx_gpu,
                y_ctx_gpu,
                backends=e_be,
                use_autocast=use_ac,
                stats_dtype=s_dt,
                scale_mode=smode,
            )
            _sync()
            entry["encode_sec"] = float(time.perf_counter() - t_enc0)
            entry["kv_bytes"] = _kv_bytes(kv)
            entry["model_bytes"] = _model_bytes(mdl)
            if torch.cuda.is_available():
                entry["peak_vram_encode_mb"] = float(
                    torch.cuda.max_memory_allocated() / 1e6
                )

            lc_in, _ = _query_custom(
                mdl,
                q_in,
                kv,
                n_ret,
                st,
                backends=q_be,
                use_autocast=use_ac,
                stats_dtype=s_dt,
                scale_mode=smode,
            )
            lc_out, _ = _query_custom(
                mdl,
                q_out,
                kv,
                n_ret,
                st,
                backends=q_be,
                use_autocast=use_ac,
                stats_dtype=s_dt,
                scale_mode=smode,
            )
            lf_in, _ = _run_full_custom(
                mdl,
                x_ctx_gpu,
                y_ctx_gpu,
                q_in,
                backends=f_be,
                use_autocast=use_ac,
                stats_dtype=s_dt,
                scale_mode=smode,
            )
            lf_out, _ = _run_full_custom(
                mdl,
                x_ctx_gpu,
                y_ctx_gpu,
                q_out,
                backends=f_be,
                use_autocast=use_ac,
                stats_dtype=s_dt,
                scale_mode=smode,
            )
            entry["full_vs_cache_in"] = _stats_summary(lf_in, lc_in)
            entry["full_vs_cache_out"] = _stats_summary(lf_out, lc_out)

            # Latency M=1
            entry["latency_m1"] = _time_single_query(
                mdl,
                q_in[:, :1, :],
                kv,
                n_ret,
                st,
                backends=q_be,
                use_autocast=use_ac,
                stats_dtype=s_dt,
                scale_mode=smode,
            )

            # 2,000-row cached metrics (in-context + held-out)
            if name in (
                "cur_bf16w_bf16s_tscale_default",
                "bf16w_bf16s_fscale_default",
                "bf16w_fp32s_fscale_default",
                "fp32w_ac_fp32s_tscale_default",
                "fp32w_ac_fp32s_fscale_default",
                "bf16w_bf16s_fscale_all_flash",
                "bf16w_bf16s_fscale_all_eff",
                "bf16w_fp32s_fscale_all_eff",
                "fp32w_ac_fp32s_fscale_all_eff",
                "fp32w_ac_fp32s_fscale_all_flash",
                "pure_fp32_eff",
            ):
                p_dl = _query_batched(
                    mdl,
                    x_dl_2000_gpu,
                    kv,
                    n_ret,
                    st,
                    backends=q_be,
                    use_autocast=use_ac,
                    stats_dtype=s_dt,
                    scale_mode=smode,
                    batch_size=64,
                )
                p_may = _query_batched(
                    mdl,
                    x_may_2000_gpu,
                    kv,
                    n_ret,
                    st,
                    backends=q_be,
                    use_autocast=use_ac,
                    stats_dtype=s_dt,
                    scale_mode=smode,
                    batch_size=64,
                )
                entry["metrics_2000_in_context"] = _compute_metrics(p_dl, y_dl_2000_np)
                entry["metrics_2000_held_out"] = _compute_metrics(p_may, y_may_2000_np)

            if name == "pure_fp32_eff":
                ref_73k_in = lf_in.detach().cpu()

            print(
                f"[73k {name}] f_vs_c_in={entry['full_vs_cache_in']['max_dp']:.4f} "
                f"f_vs_c_out={entry['full_vs_cache_out']['max_dp']:.4f} "
                f"lat_p50={entry['latency_m1']['p50_ms']:.2f}ms "
                f"kv={entry['kv_bytes'] / 1e9:.2f}GB"
                + (
                    f" | dl_map7={entry['metrics_2000_in_context']['map7_raw16']:.4f} "
                    f"dl_ece={entry['metrics_2000_in_context']['ece']:.4f} "
                    f"may_map7={entry['metrics_2000_held_out']['map7_raw16']:.4f}"
                    if "metrics_2000_in_context" in entry
                    else ""
                ),
                flush=True,
            )
            del kv, st, lf_in, lf_out, lc_in, lc_out
        except RuntimeError as e:
            entry["error"] = f"{type(e).__name__}: {e}"
            print(f"[73k {name}] ERROR: {e}", flush=True)
        p3b[name] = entry
        _clear_cuda()

    # ---- Phase 3C: M (query batch size) & torch.compile ablations ----
    print("=== PHASE 3C: M & torch.compile ablations ===", flush=True)
    p3c: dict[str, Any] = {}
    kv_c, n_c, st_c = model_bf16.encode_context(
        x_ctx_gpu.to(torch.bfloat16), y_ctx_gpu, is_cls=True
    )
    q_m1 = x_ctx_gpu[:, in_ctx_sel_full[:1], :].to(torch.bfloat16)
    q_m8 = x_ctx_gpu[:, in_ctx_sel_full, :].to(torch.bfloat16)
    q_m64 = x_ctx_gpu[:, dl_2000_idxs[:64], :].to(torch.bfloat16)
    with torch.no_grad():
        out_m1 = model_bf16.predict_with_cache(q_m1, kv_c, n_c, st_c)
        out_m8 = model_bf16.predict_with_cache(q_m8, kv_c, n_c, st_c)
        out_m64 = model_bf16.predict_with_cache(q_m64, kv_c, n_c, st_c)
        p3c["m1_vs_m8_row0"] = _stats_summary(out_m1, out_m8[:1])
        p3c["m1_vs_m64_in_ctx"] = _stats_summary(
            model_bf16.predict_with_cache(
                x_ctx_gpu[:, dl_2000_idxs[:1], :].to(torch.bfloat16), kv_c, n_c, st_c
            ),
            out_m64[:1],
        )
        compiled_fn = torch.compile(model_bf16.predict_with_cache)
        out_m8_comp = compiled_fn(q_m8, kv_c, n_c, st_c)
        p3c["eager_vs_compiled_m8"] = _stats_summary(out_m8, out_m8_comp)
    del kv_c, st_c
    _clear_cuda()
    report["phase3"]["n73968_ablations"] = p3b
    report["phase3"]["m_and_compile"] = p3c
    print("Phase 3C:", json.dumps(p3c, indent=2), flush=True)

    # ---- Cross-compare ref_73k if available ----
    if ref_73k_in is not None:
        report["phase3"]["pure_fp32_eff_captured"] = True

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote diagnostic report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
