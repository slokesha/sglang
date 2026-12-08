import itertools
import math
import sys
from typing import Optional, Tuple

import pytest
import torch
import utils
from sgl_kernel import sgl_per_tensor_quant_fp8

device = utils.get_device()
ref_device = utils.get_reference_device()


def sglang_scaled_fp8_quant(
    input: torch.Tensor,
    fp8_dtype: torch.dtype,
    scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    output = torch.empty_like(input, device=input.device, dtype=fp8_dtype)
    is_static = True
    if scale is None:
        scale = torch.zeros(1, device=input.device, dtype=torch.float32)
        is_static = False
    sgl_per_tensor_quant_fp8(input, output, scale, is_static)

    return output, scale


def torch_scaled_fp8_quant(tensor, scale, fp8_dtype, is_static):
    # The reference implementation that fully aligns to
    # the kernel being tested.
    finfo = torch.finfo(fp8_dtype)
    # Mirrors the kernel: 1 / scale for a static scale; the dynamic path adds
    # eps (e5m2's tiny dynamic scale makes it change rounding).
    inv_scale = 1.0 / (scale if is_static else scale + 1e-8)
    qweight = (tensor.to(torch.float32) * inv_scale).clamp(min=finfo.min, max=finfo.max)
    qweight = qweight.to(fp8_dtype)
    return qweight


# The kernel rounds fp32 to fp8 exactly once (nearest even), like torch's cast,
# on every target (fcvt on Xe35, c10 elsewhere), so the tests compare bits.
def assert_fp8_bits_equal(actual: torch.Tensor, expected: torch.Tensor):
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    torch.testing.assert_close(
        actual.cpu().view(torch.uint8), expected.cpu().view(torch.uint8), rtol=0, atol=0
    )


def reference(x: torch.Tensor, scale: torch.Tensor, fp8_dtype, is_static: bool):
    return torch_scaled_fp8_quant(
        x.to(ref_device), scale.to(ref_device), fp8_dtype, is_static
    )


def make_scale(is_static: bool) -> torch.Tensor:
    # A dynamic scale starts stale: the op overwrites it rather than raising it.
    value = 0.37 if is_static else 1e6
    return torch.tensor([value], dtype=torch.float32, device=device)


def assert_dynamic_scale(x: torch.Tensor, scale: torch.Tensor, fp8_dtype):
    expected = x.float().abs().max().cpu() / torch.finfo(fp8_dtype).max
    torch.testing.assert_close(scale.cpu(), expected.reshape(1), rtol=0, atol=0)


@pytest.mark.parametrize(
    "num_tokens,hidden_dim",
    list(
        itertools.product(
            [1, 128, 256, 512, 1024],
            [512, 2048, 4096, 5120, 8192],
        )
    ),
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_per_tensor_quant_compare_implementations(
    num_tokens: int,
    hidden_dim: int,
    dtype: torch.dtype,
    fp8_dtype: torch.dtype,
):
    # Contiguous input, dynamic and static, at model shapes.
    torch.manual_seed(42)
    x = torch.rand((num_tokens, hidden_dim), dtype=dtype, device=ref_device)

    sglang_out, sglang_scale = sglang_scaled_fp8_quant(x.to(device), fp8_dtype)
    assert_dynamic_scale(x, sglang_scale, fp8_dtype)
    assert_fp8_bits_equal(
        sglang_out, reference(x, sglang_scale, fp8_dtype, is_static=False)
    )

    scale = torch.rand(1, dtype=torch.float32, device=device)
    sglang_out, _ = sglang_scaled_fp8_quant(x.to(device), fp8_dtype, scale)
    assert_fp8_bits_equal(sglang_out, reference(x, scale, fp8_dtype, is_static=True))


def all_16bit_values(dtype: torch.dtype) -> torch.Tensor:
    # Every 16-bit pattern, NaN included.
    return torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("scale_value", [1.0, 0.37, 0.0123, 30.0])
# offset 0 takes the widest vector (fcvt on Xe35); offset 1 misaligns the input
# to 2 bytes, which forces one element per lane and the c10 conversion.
@pytest.mark.parametrize("offset", [0, 1])
def test_per_tensor_quant_static_all_input_values(
    dtype, fp8_dtype, scale_value, offset
):
    x_ref = all_16bit_values(dtype)
    buf = torch.zeros(x_ref.numel() + offset, dtype=dtype, device=device)
    buf[offset:] = x_ref.to(device)
    x = buf[offset:]
    out = torch.empty(x.shape, dtype=fp8_dtype, device=device)
    scale = torch.tensor([scale_value], dtype=torch.float32, device=device)
    sgl_per_tensor_quant_fp8(x, out, scale, True)
    assert_fp8_bits_equal(out, reference(x_ref, scale, fp8_dtype, is_static=True))


@pytest.mark.parametrize("is_static", [True, False])
@pytest.mark.parametrize(
    "dtype,fp8_dtype",
    [(torch.bfloat16, torch.float8_e4m3fn), (torch.float16, torch.float8_e5m2)],
)
@pytest.mark.parametrize(
    "rows_shape,row_shape,row_stride",
    [
        # q and k of a fused qkv projection (row stride = qkv width), viewed as
        # [tokens, q_size], [tokens, kv_heads, head_dim] and
        # [batch, tokens, q_heads, head_dim].
        ((68,), (4096,), 5120),
        ((7,), (2, 128), 2560),
        ((1, 7), (16, 128), 2560),
        # head_dim 72: the row stride only allows 8-wide vectors.
        ((5,), (3, 72), 360),
        ((9,), (512,), 640),
        # Rows wider than a work-group, with a chunk count per row that is not a
        # power of two: 1 element per lane and 5 chunks, 16 per lane and 3 chunks.
        ((9,), (1100,), 1101),
        ((3,), (3 * 4096 - 16,), 3 * 4096 + 512),
        # A broadcast row (row stride 0): overlapping input rows are only read.
        ((5,), (256,), 0),
    ],
)
def test_per_tensor_quant_row_strided(
    is_static, dtype, fp8_dtype, rows_shape, row_shape, row_stride
):
    # Row-strided input is read in place, into a contiguous output and into
    # the matching columns of a wider fp8 buffer.
    torch.manual_seed(0)
    rows, cols = math.prod(rows_shape), math.prod(row_shape)
    buf = torch.randn((rows - 1) * row_stride + cols, dtype=dtype, device=device) * 4
    x = buf.as_strided((rows, cols), (row_stride, 1)).view(*rows_shape, *row_shape)
    scale = make_scale(is_static)
    out_buf = torch.full(
        (rows, cols + 16), 0x55, dtype=torch.uint8, device=device
    ).view(fp8_dtype)
    for out in (
        torch.empty(x.shape, dtype=fp8_dtype, device=device),
        out_buf[:, :cols].view(x.shape),
    ):
        sgl_per_tensor_quant_fp8(x, out, scale, is_static)
        if not is_static:
            assert_dynamic_scale(x, scale, fp8_dtype)
        assert_fp8_bits_equal(out, reference(x, scale, fp8_dtype, is_static))
    assert bool((out_buf[:, cols:].view(torch.uint8) == 0x55).all()), "wrote past rows"


@pytest.mark.parametrize("is_static", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
# Element offsets 2, 4 and 8 leave 2-, 4- and 8-wide vectors.
@pytest.mark.parametrize("offset", [2, 4, 8])
@pytest.mark.parametrize("numel", [15, 4099])
def test_per_tensor_quant_unaligned(is_static, dtype, offset, numel):
    # Misaligned input and output pick narrower vectors; sizes leave a tail.
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    x_buf = torch.randn(numel + offset, dtype=dtype, device=device) * 4
    out_buf = torch.empty(numel + offset, dtype=fp8_dtype, device=device)
    x, out = x_buf[offset:], out_buf[offset:]
    scale = make_scale(is_static)
    sgl_per_tensor_quant_fp8(x, out, scale, is_static)
    if not is_static:
        assert_dynamic_scale(x, scale, fp8_dtype)
    assert_fp8_bits_equal(out, reference(x, scale, fp8_dtype, is_static))


@pytest.mark.parametrize("is_static", [True, False])
@pytest.mark.parametrize("rows", [1, 5, 16])
def test_per_tensor_quant_padded_output(is_static, rows):
    # scaled_fp8_quant(num_token_padding=17) hands over an output with more rows
    # than the input; only the input's rows are written.
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    cols, padded_rows = 256, 17
    x = torch.randn(rows, cols, dtype=torch.bfloat16, device=device) * 4
    out = torch.full((padded_rows, cols), 0x55, dtype=torch.uint8, device=device).view(
        fp8_dtype
    )
    scale = make_scale(is_static)
    sgl_per_tensor_quant_fp8(x, out, scale, is_static)
    if not is_static:
        assert_dynamic_scale(x, scale, fp8_dtype)
    assert_fp8_bits_equal(out[:rows], reference(x, scale, fp8_dtype, is_static))
    assert bool((out[rows:].view(torch.uint8) == 0x55).all()), "wrote padding"


@pytest.mark.parametrize("is_static", [True, False])
def test_per_tensor_quant_unsupported_layout(is_static):
    # Rows not contiguous (a transpose): the op copies the input first.
    torch.manual_seed(0)
    fp8_dtype = torch.float8_e4m3fn
    x = (torch.randn(64, 48, dtype=torch.bfloat16, device=device) * 4).t()
    out = torch.empty(x.shape, dtype=fp8_dtype, device=device)
    scale = make_scale(is_static)
    sgl_per_tensor_quant_fp8(x, out, scale, is_static)
    if not is_static:
        assert_dynamic_scale(x, scale, fp8_dtype)
    assert_fp8_bits_equal(out, reference(x, scale, fp8_dtype, is_static))


def test_per_tensor_quant_rejects_invalid_output():
    # Too few elements, and rows that share bytes (row stride 0 or below the row
    # size), which separate work-groups would race on.
    fp8_dtype = torch.float8_e4m3fn
    x = torch.randn(2, 16, dtype=torch.bfloat16, device=device)
    scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    row = torch.empty(1, 16, dtype=fp8_dtype, device=device)
    buf = torch.empty(8 + 16, dtype=fp8_dtype, device=device)
    for out, message in (
        (row, "at least as many elements"),
        (row.expand(2, 16), "must not overlap"),
        (buf.as_strided((2, 16), (8, 1)), "must not overlap"),
    ):
        with pytest.raises(RuntimeError, match=message):
            sgl_per_tensor_quant_fp8(x, out, scale, True)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
