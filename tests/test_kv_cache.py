"""Unit tests for TabDPT KV Caching implementation.

Validates:
1. Exact mathematical equivalence between full-sequence forward pass and KV-cached inference for classification.
2. Exact mathematical equivalence for regression mode.
3. Input dimension flexibility (2D and 3D tensor shapes).
4. Multi-query batching with single context cache.
5. Disk serialization and deserialization integrity of (kv_cache, n_ctx, stats).
"""

import sys
from pathlib import Path

import pytest
import torch

tabdpt_src = Path(__file__).resolve().parent.parent / "src" / "TabDPT-inference" / "src"
if str(tabdpt_src) not in sys.path:
    sys.path.insert(0, str(tabdpt_src))

from tabdpt.model import TabDPTModel


@pytest.fixture
def tiny_tabdpt_model():
    torch.manual_seed(42)
    model = TabDPTModel(
        dropout=0.0,
        enc_cell_dim=-1,
        n_out=16,
        regression_bin_count=10,
        regression_bin_min=-10,
        regression_bin_max=10,
        nhead=4,
        nhid=64,
        ninp=64,
        nlayers=3,
        num_features=12,
        base_len=16,
        max_len=1024,
        y_encoder_dim=32,
        num_col_attn_layers=1,
        n_thinking_rows=8,
        use_flash=False,
        clip_sigma=8.0,
    ).eval()
    return model


class TestKVCacheEquivalence:
    def test_classification_equivalence(self, tiny_tabdpt_model):
        model = tiny_tabdpt_model
        torch.manual_seed(101)
        B, n_ctx, n_qry, F = 1, 40, 5, 12

        x_ctx = torch.randn(B, n_ctx, F)
        y_ctx = torch.randint(0, 16, (B, n_ctx))
        x_qry = torch.randn(B, n_qry, F)
        x_full = torch.cat([x_ctx, x_qry], dim=1)

        with torch.no_grad():
            full_out = model(x_full, y_ctx, is_cls=True)
            kv_cache, n_ctx_ret, stats = model.encode_context(x_ctx, y_ctx, is_cls=True)
            cache_out = model.predict_with_cache(x_qry, kv_cache, n_ctx_ret, stats)

        assert full_out.shape == cache_out.shape
        max_diff = torch.max(torch.abs(full_out - cache_out)).item()
        assert max_diff < 1e-5, f"Discrepancy detected: {max_diff}"

    def test_regression_equivalence(self, tiny_tabdpt_model):
        model = tiny_tabdpt_model
        torch.manual_seed(202)
        B, n_ctx, n_qry, F = 1, 30, 4, 12

        x_ctx = torch.randn(B, n_ctx, F)
        y_ctx = torch.randn(B, n_ctx)
        x_qry = torch.randn(B, n_qry, F)
        x_full = torch.cat([x_ctx, x_qry], dim=1)

        with torch.no_grad():
            full_out = model(x_full, y_ctx, is_cls=False)
            kv_cache, n_ctx_ret, stats = model.encode_context(
                x_ctx, y_ctx, is_cls=False
            )
            cache_out = model.predict_with_cache(x_qry, kv_cache, n_ctx_ret, stats)

        assert full_out.shape == cache_out.shape
        max_diff = torch.max(torch.abs(full_out - cache_out)).item()
        assert max_diff < 1e-5, f"Discrepancy detected: {max_diff}"

    def test_2d_and_3d_query_input(self, tiny_tabdpt_model):
        model = tiny_tabdpt_model
        torch.manual_seed(303)
        n_ctx, n_qry, F = 35, 3, 12

        x_ctx = torch.randn(n_ctx, F)
        y_ctx = torch.randint(0, 16, (n_ctx,))
        x_qry_2d = torch.randn(n_qry, F)
        x_qry_3d = x_qry_2d.unsqueeze(0)

        with torch.no_grad():
            kv_cache, n_ctx_ret, stats = model.encode_context(x_ctx, y_ctx, is_cls=True)
            out_2d = model.predict_with_cache(x_qry_2d, kv_cache, n_ctx_ret, stats)
            out_3d = model.predict_with_cache(x_qry_3d, kv_cache, n_ctx_ret, stats)

        assert torch.allclose(out_2d, out_3d, atol=1e-6)

    def test_packed_tuple_cache_argument(self, tiny_tabdpt_model):
        model = tiny_tabdpt_model
        torch.manual_seed(404)
        x_ctx = torch.randn(1, 25, 12)
        y_ctx = torch.randint(0, 16, (1, 25))
        x_qry = torch.randn(1, 2, 12)

        with torch.no_grad():
            cached_pack = model.encode_context(x_ctx, y_ctx, is_cls=True)
            out_unpacked = model.predict_with_cache(
                x_qry, cached_pack[0], cached_pack[1], cached_pack[2]
            )
            out_packed = model.predict_with_cache(x_qry, cached_pack)

        assert torch.allclose(out_unpacked, out_packed, atol=1e-6)

    def test_serialization_roundtrip(self, tmp_path, tiny_tabdpt_model):
        model = tiny_tabdpt_model
        torch.manual_seed(505)
        x_ctx = torch.randn(1, 30, 12)
        y_ctx = torch.randint(0, 16, (1, 30))
        x_qry = torch.randn(1, 1, 12)

        cache_file = tmp_path / "test_kv_cache.pt"
        with torch.no_grad():
            cached_pack = model.encode_context(x_ctx, y_ctx, is_cls=True)
            out_before = model.predict_with_cache(x_qry, cached_pack)

        torch.save(cached_pack, cache_file)
        loaded_pack = torch.load(cache_file)

        with torch.no_grad():
            out_after = model.predict_with_cache(x_qry, loaded_pack)

        assert torch.allclose(out_before, out_after, atol=1e-6)

    def test_stats_formats(self, tiny_tabdpt_model):
        model = tiny_tabdpt_model
        torch.manual_seed(606)
        x_ctx = torch.randn(1, 20, 12)
        y_ctx = torch.randint(0, 16, (1, 20))
        x_qry = torch.randn(1, 2, 12)

        with torch.no_grad():
            kv_cache, n_ctx, stats_dict = model.encode_context(
                x_ctx, y_ctx, is_cls=True
            )
            out_dict = model.predict_with_cache(x_qry, kv_cache, n_ctx, stats_dict)

            # Test 6-tuple stats
            stats_tuple_6 = (
                stats_dict["c1_min"],
                stats_dict["c1_max"],
                stats_dict["norm_mean"],
                stats_dict["norm_std"],
                stats_dict["c3_min"],
                stats_dict["c3_max"],
            )
            out_tuple_6 = model.predict_with_cache(
                x_qry, kv_cache, n_ctx, stats_tuple_6
            )
            assert torch.allclose(out_dict, out_tuple_6, atol=1e-6)

            # Test 2-tuple stats (mean, std)
            stats_tuple_2 = (stats_dict["norm_mean"], stats_dict["norm_std"])
            out_tuple_2 = model.predict_with_cache(
                x_qry, kv_cache, n_ctx, stats_tuple_2
            )
            assert out_tuple_2.shape == out_dict.shape

            # Test stats=None
            out_none = model.predict_with_cache(x_qry, kv_cache, n_ctx, None)
            assert out_none.shape == out_dict.shape

    def test_fp32_stats_prevent_bf16_collapse(self, tiny_tabdpt_model):
        """bfloat16 models must compute/store preprocessing stats in float32."""
        model = tiny_tabdpt_model.to(dtype=torch.bfloat16)
        # Construct an ill-conditioned column mimicking employee_index / small
        # offsets where bf16 sum/variance over many rows collapses c3_min==c3_max.
        n_ctx = 1024
        x_ctx = torch.randn(1, n_ctx, 12, dtype=torch.float32)
        col0 = torch.tensor([-0.196, -0.140, -0.083, -0.027], dtype=torch.float32)
        x_ctx[0, :, 0] = col0.repeat(n_ctx // 4)
        y_ctx = torch.randint(0, 16, (1, n_ctx))
        x_qry = x_ctx[:, :2, :].clone()

        with torch.no_grad():
            kv_cache, n_ret, stats = model.encode_context(x_ctx, y_ctx, is_cls=True)
            out_cache = model.predict_with_cache(x_qry, kv_cache, n_ret, stats)
            out_full = model(torch.cat([x_ctx, x_qry], dim=1), y_ctx, is_cls=True)

        assert all(v.dtype == torch.float32 for v in stats.values())
        assert float(stats["c3_min"][0, 0, 0]) < float(stats["c3_max"][0, 0, 0])
        assert out_cache.shape == out_full.shape
        assert torch.isfinite(out_cache).all()
        assert torch.isfinite(out_full).all()

    def test_custom_scale_passed_as_python_float(self, tiny_tabdpt_model, monkeypatch):
        """SDPA scale must be passed as a Python float computed in float32."""
        seen_scales = []
        orig_sdpa = torch.nn.functional.scaled_dot_product_attention

        def spy_sdpa(*args, **kwargs):
            seen_scales.append(kwargs.get("scale"))
            return orig_sdpa(*args, **kwargs)

        monkeypatch.setattr(
            torch.nn.functional, "scaled_dot_product_attention", spy_sdpa
        )
        model = tiny_tabdpt_model.to(dtype=torch.bfloat16)
        x_ctx = torch.randn(1, 20, 12, dtype=torch.float32)
        y_ctx = torch.randint(0, 16, (1, 20))
        x_qry = torch.randn(1, 2, 12, dtype=torch.float32)

        with torch.no_grad():
            kv_cache, n_ret, stats = model.encode_context(x_ctx, y_ctx, is_cls=True)
            model.predict_with_cache(x_qry, kv_cache, n_ret, stats)
            model(torch.cat([x_ctx, x_qry], dim=1), y_ctx, is_cls=True)

        assert seen_scales
        assert all(isinstance(s, float) for s in seen_scales)
