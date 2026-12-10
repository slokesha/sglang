"""Xe3 (CRI) paged one-token decode over an fp8 KV cache (page 64, head_dim 128, GQA <= 8) with bf16 q.

The route keeps q in bf16 (no fp8 quantization); the output is checked against an fp32 reference on the
dequantized cache.
"""

import pytest
import torch
from sgl_kernel.flash_attn import bf16q_fp8kv_decode_supported, flash_attn_with_kvcache


def is_xpu_available() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def is_cri_device() -> bool:
    if not is_xpu_available():
        return False
    try:
        from sgl_kernel import is_xe3_arch

        return is_xe3_arch()
    except ImportError:
        return False


PAGE, HEAD_DIM = 64, 128


def _reference(q, k_cache, v_cache, page_table, lengths, heads_kv):
    out = []
    for b, length in enumerate(lengths):
        pages = page_table[b, : (length + PAGE - 1) // PAGE].long().cpu()
        k = k_cache.cpu()[pages].reshape(-1, heads_kv, HEAD_DIM)[:length].float()
        v = v_cache.cpu()[pages].reshape(-1, heads_kv, HEAD_DIM)[:length].float()
        qb = q[b].float().cpu().view(heads_kv, -1, HEAD_DIM)
        p = (torch.einsum("hgd,lhd->hgl", qb, k) * HEAD_DIM**-0.5).softmax(-1)
        out.append(torch.einsum("hgl,lhd->hgd", p, v).reshape(-1, HEAD_DIM))
    return torch.stack(out)


@pytest.mark.skipif(not is_xpu_available(), reason="Intel XPU not available")
@pytest.mark.skipif(not is_cri_device(), reason="Requires a CRI (Xe3P) device")
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("heads_q,heads_kv", [(64, 8), (32, 4), (8, 8)])
@pytest.mark.parametrize(
    "lengths",
    [[1024], [8192], [65, 1024, 4097, 100], [1024] * 8, [977] + [1024] * 31],
    ids=["b1-1k", "b1-8k", "b4-ragged", "b8-1k", "b32-1k"],
)
def test_bf16q_fp8kv_paged_decode(kv_dtype, heads_q, heads_kv, lengths):
    torch.manual_seed(0)
    dev = "xpu"
    batch = len(lengths)
    pages_per_seq = (max(lengths) + PAGE - 1) // PAGE
    num_pages = batch * pages_per_seq + 4
    k_cache = torch.randn(num_pages, PAGE, heads_kv, HEAD_DIM).to(kv_dtype).to(dev)
    v_cache = torch.randn(num_pages, PAGE, heads_kv, HEAD_DIM).to(kv_dtype).to(dev)
    page_table = (
        torch.randperm(num_pages)[: batch * pages_per_seq]
        .view(batch, pages_per_seq)
        .int()
        .to(dev)
    )
    cache_seqlens = torch.tensor(lengths, dtype=torch.int32, device=dev)
    q = torch.randn(batch, heads_q, HEAD_DIM).to(torch.bfloat16).to(dev)
    cu_seqlens_q = torch.arange(0, batch + 1, dtype=torch.int32, device=dev)
    one = torch.ones(1, dtype=torch.float32, device=dev)

    assert bf16q_fp8kv_decode_supported(
        q, None, k_cache, page_table, 1, cu_seqlens_q, (-1, -1), None
    )
    out = (
        flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            cache_seqlens=cache_seqlens,
            page_table=page_table,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=1,
            causal=True,
            k_descale=one,
            v_descale=one,
        )
        .float()
        .cpu()
    )
    ref = _reference(q, k_cache, v_cache, page_table, lengths, heads_kv)
    rel = ((out - ref).norm() / ref.norm()).item()
    assert torch.isfinite(out).all()
    assert rel < 1e-2, rel  # fp8-quantized q would give ~3.6e-2


def test_route_rejects_non_decode():
    k_cache = torch.empty(4, PAGE, 8, HEAD_DIM, dtype=torch.float8_e4m3fn)
    page_table = torch.zeros(1, 4, dtype=torch.int32)
    q = torch.empty(2, 64, HEAD_DIM, dtype=torch.bfloat16)
    cu = torch.tensor([0, 2], dtype=torch.int32)
    assert not bf16q_fp8kv_decode_supported(
        q, None, k_cache, page_table, 2, cu, (-1, -1), None
    )  # prefill
    assert not bf16q_fp8kv_decode_supported(
        q[:1], None, k_cache, page_table, 1, cu[:2] // 2, (63, 0), None
    )  # window
