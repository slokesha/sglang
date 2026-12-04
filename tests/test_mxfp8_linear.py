"""mxfp8_linear: MXFP8 dense linear on deepklox moe_gemm run as one expert. Both
inputs (bf16, quantized here; prequantized e4m3 + row-major e8m0 tuple) build the
one-expert A-scale surface in the installed deepklox's layout, so row counts that
are and are not multiples of its row alignment (4, or 64 before deepklox #847)
must all match the reference."""

import pytest
import torch

if not torch.xpu.is_available():
    pytest.skip("deepklox moe_gemm runs on XPU", allow_module_level=True)

from sgl_kernel import mxfp8_linear, mxfp8_linear_supported, prepack_mxfp8_linear_weight
from sgl_kernel.mxfp8_act_quant import mxfp8_quantize

if not mxfp8_linear_supported():
    pytest.skip("deepklox is not installed", allow_module_level=True)

DEVICE = "xpu"
# Per-rank (K, N) of DeepSeek-V4.1 dense MXFP8 linears that take this path.
SHAPES = [(4096, 1024), (1536, 512)]
# Multiples and non-multiples of both row alignments; >= 2048 is what sglang
# routes here.
M_VALUES = [1, 3, 4, 5, 63, 64, 65, 333, 2048, 2051]


def _dequant(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    m, k = q.shape
    groups = q.float().view(m, k // 32, 32) * s.float().view(m, k // 32, 1)
    return groups.view(m, k)


def _weight(n: int, k: int, seed: int):
    """Packed weight, [K / 32, N] scale and the dequantized [N, K] weight."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    w = torch.randn(n, k, generator=g, device=DEVICE, dtype=torch.bfloat16) * 0.05
    wq, ws = mxfp8_quantize(w)
    return prepack_mxfp8_linear_weight(wq), ws.t().contiguous(), _dequant(wq, ws)


def _check(out: torch.Tensor, ref: torch.Tensor):
    # The reference uses the same quantized operands in fp32, so the error is
    # the kernel's own: fp32 accumulation order plus the bf16 output rounding
    # (up to 2^-8 of |out|). A wrong A scale (one exponent) is a 2x error.
    assert out.dtype == torch.bfloat16
    error = (out.float() - ref).abs()
    assert error.mean() <= ref.abs().mean() * 1e-2
    assert error.max() <= ref.abs().max() * 2e-2


@pytest.mark.parametrize("k,n", SHAPES)
@pytest.mark.parametrize("m", M_VALUES)
def test_bf16_and_prequantized_inputs(m, k, n):
    packed, weight_scale, w_ref = _weight(n, k, seed=k + n)
    g = torch.Generator(device=DEVICE).manual_seed(m)
    x = torch.randn(m, k, generator=g, device=DEVICE, dtype=torch.bfloat16)
    xq, xs = mxfp8_quantize(x)
    ref = _dequant(xq, xs) @ w_ref.t()

    out_bf16 = mxfp8_linear(x, packed, weight_scale)
    out_tuple = mxfp8_linear((xq, xs), packed, weight_scale)

    assert out_bf16.shape == out_tuple.shape == (m, n)
    # Both paths feed moe_gemm the same e4m3 values and scales.
    assert torch.equal(out_bf16, out_tuple)
    _check(out_bf16, ref)


def test_leading_dims_and_empty():
    k, n = 1536, 512
    packed, weight_scale, _ = _weight(n, k, seed=0)
    x = torch.randn(2, 33, k, device=DEVICE, dtype=torch.bfloat16)
    out = mxfp8_linear(x, packed, weight_scale)
    assert out.shape == (2, 33, n)
    assert torch.equal(
        out.view(-1, n), mxfp8_linear(x.view(-1, k), packed, weight_scale)
    )
    empty = mxfp8_linear(x[:0, :0], packed, weight_scale)
    assert empty.shape == (0, 0, n)


def test_rejects_transposed_weight_scale():
    k, n = 1536, 512
    packed, weight_scale, _ = _weight(n, k, seed=0)
    x = torch.randn(4, k, device=DEVICE, dtype=torch.bfloat16)
    # mxfp8_quantize(weight)'s own [N, K / 32] grid: same numel, wrong layout.
    with pytest.raises(AssertionError):
        mxfp8_linear(x, packed, weight_scale.t().contiguous())


def test_supported_shapes():
    assert mxfp8_linear_supported(1024, 4096)
    assert not mxfp8_linear_supported(1000, 4096)  # N % 64: no B-scale surface
    assert not mxfp8_linear_supported(1024, 4100)  # K % 32
