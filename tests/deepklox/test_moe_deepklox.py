"""Tests for the MoE entry points on the deepklox grouped GEMM (USE_DEEPKLOX=1,
Xe3P): fused_experts (bf16, per-tensor FP8) and cutlass_fused_experts_*
(MXFP8, 128x128-block FP8, MXFP4), which fused_experts forwards to.

The packing and dispatch tests run anywhere sgl_kernel imports: they check the
scale packing against deepklox's own packer, the eligibility rules, that the
entry points take weights and scales prepacked at load time, and the
forwarding. The end-to-end tests need an Xe3P XPU (and deepklox for its
backend) and compare with a dequantized torch reference.
"""

import os
import sys

import pytest
import sgl_kernel.deepklox_scale_layout as layout_mod
import sgl_kernel.moe as moe_mod
import torch
import torch.nn.functional as F

SCALE_ALIGN = 64  # B-scale N padding (deepklox::moe::kScaleAlign)
# (row_align, base_align_bytes) of the A-scale surface: deepklox #847 and later,
# and the 64-row layout before it.
A_LAYOUTS = {"current": (4, 64), "legacy": (64, 1)}


@pytest.fixture(params=sorted(A_LAYOUTS))
def a_layout(request):
    layout = (
        layout_mod.CURRENT_LAYOUT
        if request.param == "current"
        else layout_mod.LEGACY_LAYOUT
    )
    assert (layout.row_align, layout.base_align_bytes) == A_LAYOUTS[request.param]
    layout_mod.set_deepklox_a_scale_layout(layout)
    yield A_LAYOUTS[request.param]
    layout_mod.set_deepklox_a_scale_layout(None)


def _round_up(value, align):
    return (value + align - 1) // align * align


def _reference_pack_a(a_scale: torch.Tensor, counts, a_layout) -> torch.Tensor:
    """A surface of deepklox.moe_scales.pack_moe_scales_xe3 (block path): per expert
    round_up(count, row_align) rows, K-major, the block padded to base_align_bytes."""
    row_align, base_align_bytes = a_layout
    align_elems = max(1, base_align_bytes // a_scale.element_size())
    scale_k = a_scale.shape[1]
    blocks, offset = [], 0
    for count in counts:
        padded = _round_up(count, row_align)
        block = torch.zeros(
            _round_up(scale_k * padded, align_elems), dtype=a_scale.dtype
        )
        block[: scale_k * padded].view(scale_k, padded)[:, :count] = a_scale[
            offset : offset + count
        ].transpose(0, 1)
        blocks.append(block)
        offset += count
    return torch.cat(blocks)


def _reference_max_elems(rows, num_experts, scale_k, element_size, a_layout):
    """moe_gemm's upper bound on the A surface (ScaleABlock::max_elems)."""
    row_align, base_align_bytes = a_layout
    if row_align == 64:  # legacy: whole 64-row multiples, rows + 63 E at most
        return (rows + 63 * num_experts) // 64 * 64 * scale_k
    align = base_align_bytes // element_size
    n = (rows + (row_align - 1) * num_experts) * scale_k
    return (n + (align - 1) * num_experts) // align * align


def _reference_pack_a_tensor(a_scale: torch.Tensor, counts, a_layout) -> torch.Tensor:
    """A surface of pack_moe_scales_xe3's tensor path: each row's scale twice."""
    return _reference_pack_a(a_scale.unsqueeze(1).expand(-1, 2), counts, a_layout)


def _reference_pack_b(b_scale: torch.Tensor) -> torch.Tensor:
    """B surface of deepklox.moe_scales.pack_moe_scales_xe3 (block path)."""
    num_experts, scale_n, scale_k = b_scale.shape
    padded_n = (scale_n + SCALE_ALIGN - 1) // SCALE_ALIGN * SCALE_ALIGN
    blocks = []
    for expert in range(num_experts):
        block = torch.zeros(scale_k, padded_n, dtype=b_scale.dtype)
        block[:, :scale_n] = b_scale[expert].transpose(0, 1)
        blocks.append(block.reshape(-1))
    return torch.cat(blocks)


@pytest.mark.parametrize(
    "counts", [[0, 5, 64, 1], [130], [0, 0, 0], [63, 64, 65, 0, 1], [7] * 16, [1, 2, 3]]
)
@pytest.mark.parametrize("scale_k", [1, 4, 40, 64, 160])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float8_e8m0fnu])
def test_pack_a_scales_matches_deepklox_layout(counts, scale_k, dtype, a_layout):
    rows = sum(counts)
    a_scale = torch.rand(rows, scale_k).add_(0.5)
    a_scale = a_scale.to(dtype) if dtype != torch.float32 else a_scale
    m_counts = torch.tensor(counts, dtype=torch.int32)

    packed = moe_mod._deepklox_pack_a_scales(a_scale, m_counts)

    store = a_scale.view(torch.uint8) if dtype != torch.float32 else a_scale
    expected = _reference_pack_a(store, counts, a_layout)
    got = packed.reshape(-1)
    got = got.view(torch.uint8) if dtype != torch.float32 else got
    assert packed.dim() == 2 and packed.shape[0] == 1
    # moe_gemm sizes the surface by its worst case, whatever the counts.
    max_elems = _reference_max_elems(
        rows, len(counts), scale_k, store.element_size(), a_layout
    )
    assert got.numel() == max_elems >= expected.numel()
    assert torch.equal(got[: expected.numel()], expected)
    assert not got[expected.numel() :].any()


@pytest.mark.parametrize("counts", [[0, 5, 64, 1], [130], [0, 0, 0], [1, 2, 3]])
def test_pack_a_scales_per_tensor(counts, a_layout):
    rows = sum(counts)
    a_scale = torch.rand(rows).add_(0.5).to(torch.float8_e8m0fnu)
    m_counts = torch.tensor(counts, dtype=torch.int32)

    packed = moe_mod._deepklox_pack_a_scales(a_scale, m_counts)

    # 1-D is the per-tensor tag moe_gemm reads.
    assert packed.dim() == 1 and packed.dtype == torch.float8_e8m0fnu
    expected = _reference_pack_a_tensor(a_scale.view(torch.uint8), counts, a_layout)
    got = packed.view(torch.uint8)
    assert got.numel() == _reference_max_elems(rows, len(counts), 2, 1, a_layout)
    assert torch.equal(got[: expected.numel()], expected)
    assert not got[expected.numel() :].any()


@pytest.mark.parametrize("elem_bytes", [1, 4])
@pytest.mark.parametrize("scale_k", [1, 2, 7, 56])
def test_a_surface_fits_any_counts(elem_bytes, scale_k, a_layout):
    # The surface is sized before the counts exist, so every split of the rows
    # over the experts must fit, the worst ones included.
    torch.manual_seed(0)
    for rows, E in [(0, 1), (1, 1), (1, 128), (63, 8), (300, 16), (2048, 288)]:
        size = layout_mod.scale_a_max_elems(rows, E, scale_k, elem_bytes)
        splits = [[rows] + [0] * (E - 1), [1] * min(rows, E) + [0] * (E - min(rows, E))]
        if rows:
            splits += [
                torch.multinomial(torch.ones(E), rows, True)
                .bincount(minlength=E)
                .tolist()
                for _ in range(20)
            ]
        for counts in splits:
            used = sum(
                layout_mod.scale_a_block_elems(c, scale_k, elem_bytes) for c in counts
            )
            assert used <= size, (rows, E, counts)


@pytest.mark.parametrize("m", [1, 3, 4, 5, 63, 64, 65, 2049])
@pytest.mark.parametrize("scale_k", [1, 7, 64, 160])
def test_pack_single_expert_a_scales(m, scale_k, a_layout):
    """The dense (one-expert, uniform_m) surface: exactly one expert's block."""
    a_scale = torch.randint(1, 255, (m, scale_k), dtype=torch.uint8)
    got = layout_mod.pack_single_expert_a_scales(a_scale.view(torch.float8_e8m0fnu))
    assert got.dim() == 2 and got.shape[0] == 1
    assert torch.equal(
        got.view(torch.uint8)[0], _reference_pack_a(a_scale, [m], a_layout)
    )


def test_layout_detected_from_installed_deepklox():
    moe_scales = pytest.importorskip("deepklox.moe_scales")
    layout_mod._detect_layout.cache_clear()
    layout = layout_mod.deepklox_a_scale_layout()
    if hasattr(moe_scales, "XE3_SCALE_ALIGN_A"):
        assert not layout.legacy
        assert layout.row_align == moe_scales.XE3_SCALE_ALIGN_A
        assert layout.base_align_bytes == moe_scales.XE3_SCALE_BASE_ALIGN_BYTES
    else:
        assert layout == layout_mod.LEGACY_LAYOUT


def test_geometry_matches_installed_deepklox():
    """Block and surface sizes agree with deepklox's own (#847 and later), so a
    later deepklox that changes the formulas, not just the constants, fails here."""
    moe_scales = pytest.importorskip("deepklox.moe_scales")
    if not hasattr(moe_scales, "scale_a_max_elems"):
        pytest.skip("deepklox predates #847")
    layout_mod._detect_layout.cache_clear()
    for elem_size in (1, 4):
        for m in (0, 1, 3, 4, 5, 63, 64, 65, 2049):
            for scale_k in (1, 2, 7, 64, 160):
                assert layout_mod.scale_a_block_elems(
                    m, scale_k, elem_size
                ) == moe_scales.scale_a_block_elems(m, scale_k, elem_size)
        for rows, experts in ((0, 1), (1, 1), (7, 3), (120, 32), (6600, 384)):
            for scale_k in (1, 2, 64, 160):
                assert layout_mod.scale_a_max_elems(
                    rows, experts, scale_k, elem_size
                ) == moe_scales.scale_a_max_elems(rows, experts, scale_k, elem_size)


def test_pack_b_scales_per_tensor():
    scale = torch.tensor([3, 7], dtype=torch.uint8).view(torch.float8_e8m0fnu)
    packed = moe_mod.prepack_moe_weight_scales_xe3(scale).view(torch.uint8)
    assert packed.shape == (2 * 2 * 64,)
    assert torch.equal(packed, torch.tensor([3, 7]).repeat_interleave(128).byte())


@pytest.mark.parametrize("shape", [(1, 1, 1), (4, 24, 32), (3, 100, 7)])
def test_pack_b_scales_matches_deepklox_layout(shape):
    b_scale = torch.rand(shape)
    assert torch.equal(
        moe_mod.prepack_moe_weight_scales_xe3(b_scale), _reference_pack_b(b_scale)
    )


def test_pack_matches_installed_deepklox():
    moe_scales = pytest.importorskip("deepklox.moe_scales")
    counts = [3, 0, 70, 64]
    rows, n, k = sum(counts), 256, 512
    a_scale = torch.rand(rows, k // 128)
    b_scale = torch.rand(len(counts), n // 128, k // 128)
    m_counts = torch.tensor(counts, dtype=torch.int32)
    expected_a, expected_b = moe_scales.pack_moe_scales_xe3(
        a_scale, b_scale, m_counts, n, k, len(counts), False, 128, 128
    )
    got_a = moe_mod._deepklox_pack_a_scales(a_scale, m_counts).reshape(-1)
    assert torch.equal(got_a[: expected_a.numel()], expected_a.reshape(-1))
    assert not got_a[expected_a.numel() :].any()
    assert torch.equal(moe_mod.prepack_moe_weight_scales_xe3(b_scale), expected_b)

    # MXFP8: E8M0 group-32 grids.
    u8 = lambda t: t.view(torch.uint8)  # noqa: E731
    a_mx = torch.randint(100, 140, (rows, k // 32), dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    b_mx = torch.randint(100, 140, (len(counts), n, k // 32), dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    expected_a, expected_b = moe_scales.pack_moe_scales_xe3(
        a_mx, b_mx, m_counts, n, k, len(counts), False
    )
    got_a = u8(moe_mod._deepklox_pack_a_scales(a_mx, m_counts)).reshape(-1)
    assert torch.equal(got_a[: expected_a.numel()], u8(expected_a).reshape(-1))
    assert not got_a[expected_a.numel() :].any()
    assert torch.equal(u8(moe_mod.prepack_moe_weight_scales_xe3(b_mx)), u8(expected_b))

    # Per-tensor: one E8M0 scale per row and per expert.
    a_t = a_mx[:, 0].contiguous()
    b_t = b_mx[:, 0, 0].contiguous()
    expected_a, expected_b = moe_scales.pack_moe_scales_xe3(
        a_t, b_t, m_counts, n, k, len(counts), True
    )
    got_a = u8(moe_mod._deepklox_pack_a_scales(a_t, m_counts))
    assert got_a.dim() == expected_a.dim() == 1
    assert torch.equal(got_a[: expected_a.numel()], u8(expected_a))
    assert torch.equal(u8(moe_mod.prepack_moe_weight_scales_xe3(b_t)), u8(expected_b))


def _fp8_weights(E=2, N=256, K=512):
    """Weights and packed scales, as the caller passes them after load."""
    w = torch.zeros(E, N, K, dtype=torch.float8_e4m3fn)
    return w, moe_mod.prepack_moe_weight_scales_xe3(torch.ones(E, N // 128, K // 128))


def _mxfp8_weights(E=2, N=256, K=512):
    w = torch.zeros(E, N, K, dtype=torch.float8_e4m3fn)
    grid = torch.full((E, N, K // 32), 127, dtype=torch.uint8)
    return w, moe_mod.prepack_moe_weight_scales_xe3(grid)


def _tensor_weights(E=2, N=256, K=512):
    w = torch.zeros(E, N, K, dtype=torch.float8_e4m3fn)
    return w, moe_mod.prepack_moe_weight_scales_xe3(
        torch.full((E,), 127, dtype=torch.uint8)
    )


def _mxfp4_weights(E=2, N=256, K=512):
    # E8M0 byte 127 is a scale of 1.0.
    w = torch.zeros(E, N, K // 2, dtype=torch.int8)
    grid = torch.full((E, N, K // 32), 127, dtype=torch.uint8)
    return w, moe_mod.prepack_moe_weight_scales_xe3(grid)


@pytest.fixture
def deepklox_on(monkeypatch):
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    monkeypatch.setattr(moe_mod, "is_xe3_arch", lambda: True)


_FP8_KINDS = ("fp8_block", "mxfp8", "fp8_tensor")


def _kind(w, s, kinds, s2=None):
    return moe_mod._deepklox_packed_kind(
        w, w, s, s if s2 is None else s2, kinds, "fused_experts"
    )


def test_quant_selection(deepklox_on):
    w, s = _fp8_weights()
    assert _kind(w, s, _FP8_KINDS) == "fp8_block"
    w, s = _mxfp8_weights()
    assert _kind(w, s, _FP8_KINDS) == "mxfp8"
    assert _kind(w, s.view(torch.float8_e8m0fnu), _FP8_KINDS) == "mxfp8"
    w, s = _tensor_weights()
    assert _kind(w, s, _FP8_KINDS) == "fp8_tensor"
    w, s = _mxfp4_weights()
    assert _kind(w, s, ("mxfp4",)) == "mxfp4"
    assert _kind(w, s.view(torch.float8_e8m0fnu), ("mxfp4",)) == "mxfp4"
    w = torch.zeros(2, 256, 512, dtype=torch.bfloat16)
    setattr(w, moe_mod._DEEPKLOX_PREPACKED_ATTR, True)
    assert _kind(w, None, ("bf16",)) == "bf16"


@pytest.mark.parametrize("k", [32, 64, 96, 128, 160, 320])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float8_e8m0fnu])
def test_mxfp8_quant_selection_accepts_k_multiple_of_32(deepklox_on, k, dtype):
    w = torch.zeros(2, 64, k, dtype=torch.float8_e4m3fn)
    scales = moe_mod.prepack_moe_weight_scales_xe3(
        torch.full((2, 64, k // 32), 127, dtype=torch.uint8).view(dtype)
    )
    assert _kind(w, scales, _FP8_KINDS) == "mxfp8"


@pytest.mark.parametrize("k1,k2", [(48, 128), (128, 48)])
def test_mxfp8_quant_selection_rejects_unaligned_k(deepklox_on, k1, k2):
    weights = [torch.zeros(2, 64, k, dtype=torch.float8_e4m3fn) for k in (k1, k2)]
    scales = [
        moe_mod.prepack_moe_weight_scales_xe3(
            torch.full((2, 64, k // 32), 127, dtype=torch.uint8)
        )
        for k in (k1, k2)
    ]
    kind = moe_mod._deepklox_packed_kind(*weights, *scales, _FP8_KINDS, "fused_experts")
    assert kind is None


@pytest.mark.parametrize("k", [64, 192, 320, 640])
def test_mxfp4_quant_selection_accepts_k_tails(deepklox_on, k):
    w, scales = _mxfp4_weights(K=k)
    assert _kind(w, scales, ("mxfp4",)) == "mxfp4"


def test_mxfp4_k_tail_dispatch_uses_generic_moe_gemm(monkeypatch):
    a = torch.zeros(3, 320, dtype=torch.bfloat16)
    weights, scales = _mxfp4_weights(E=2, N=64, K=320)
    counts = torch.tensor([1, 2], dtype=torch.int32)
    a_scale = torch.full((3, 10), 127, dtype=torch.uint8)
    a_quant = torch.zeros(3, 160, dtype=torch.uint8)
    out = torch.empty(3, 64, dtype=torch.bfloat16)
    captured = {}
    fake = type(sys)("deepklox")
    fake.moe_gemm = lambda *args, **kwargs: captured.update(args=args, **kwargs)
    monkeypatch.setattr(moe_mod, "import_deepklox", lambda: fake)
    monkeypatch.setattr(
        moe_mod, "sgl_per_token_group_quant_fp4", lambda *a, **k: (a_quant, a_scale)
    )

    moe_mod._deepklox_grouped_gemm(out, a, weights, scales, counts, "mxfp4")

    assert captured["out"] is out and captured["m_counts"] is counts
    assert captured["args"][0] is a_quant
    assert captured["args"][1].dtype == torch.uint8
    assert captured["b_scale"].dtype == torch.float8_e8m0fnu
    layout = layout_mod.deepklox_a_scale_layout()
    expected = _reference_pack_a(
        a_scale, counts.tolist(), (layout.row_align, layout.base_align_bytes)
    )
    actual = captured["a_scale"].view(torch.uint8).reshape(-1)
    assert torch.equal(actual[: expected.numel()], expected)


def test_quant_selection_falls_back(deepklox_on, monkeypatch):
    w, s = _mxfp4_weights()
    # Missing scales and shapes moe_gemm rejects stay on the native GEMM.
    assert _kind(w, None, ("mxfp4",)) is None
    w_k32, s_k32 = _mxfp4_weights(K=32)
    assert _kind(w_k32, s_k32, ("mxfp4",)) is None
    w8, s8 = _fp8_weights()
    assert _kind(w8, s8[:-1], _FP8_KINDS, s8) is None
    # float32 MXFP4 scales are not deepklox's format.
    s_f32 = moe_mod.prepack_moe_weight_scales_xe3(torch.ones(2, 256, 512 // 32))
    assert _kind(w, s_f32, ("mxfp4",)) is None
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: False)
    assert _kind(w, s, ("mxfp4",)) is None


def test_fp8_on_xe3_requires_deepklox(monkeypatch):
    # Xe3 has no native FP8 MoE; without deepklox the call must say so.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: False)
    monkeypatch.setattr(moe_mod, "is_xe3_arch", lambda: True)
    monkeypatch.setattr(moe_mod, "is_xe2_arch", lambda: False)
    w, s = _fp8_weights()
    x = torch.zeros(4, 512, dtype=torch.bfloat16)
    topk = torch.zeros(4, 1, dtype=torch.int32)
    with pytest.raises(AssertionError, match="USE_DEEPKLOX"):
        moe_mod.fused_experts(
            x,
            w,
            w[:, :, :128].contiguous(),
            topk.float(),
            topk,
            use_fp8_w8a8=True,
            w1_scale=s,
            w2_scale=s,
        )


@pytest.mark.parametrize(
    "w, grid, kinds",
    [
        (
            torch.zeros(2, 256, 512, dtype=torch.float8_e4m3fn),
            torch.ones(2, 2, 4),
            _FP8_KINDS,
        ),
        (
            torch.zeros(2, 256, 512, dtype=torch.float8_e4m3fn),
            torch.full((2, 256, 16), 127, dtype=torch.uint8),
            _FP8_KINDS,
        ),
        (
            torch.zeros(2, 256, 512, dtype=torch.float8_e4m3fn),
            torch.full((2,), 127, dtype=torch.uint8),
            _FP8_KINDS,
        ),
        (
            torch.zeros(2, 256, 256, dtype=torch.int8),
            torch.full((2, 256, 16), 127, dtype=torch.uint8),
            ("mxfp4",),
        ),
    ],
)
def test_unpacked_scales_rejected(deepklox_on, w, grid, kinds):
    # The entry points never pack: scale grids mean the caller skipped the
    # load-time prepack.
    with pytest.raises(ValueError, match="prepack_moe_weight_scales_xe3"):
        _kind(w, grid, kinds)


def test_unmarked_bf16_rejected(deepklox_on):
    # bf16 has no scales to tell packed from natural layout.
    w = torch.zeros(2, 256, 512, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="prepack_moe_weights_xe3"):
        _kind(w, None, ("bf16",))


@pytest.mark.parametrize("block_shape", [[128, 128]])
def test_mxfp8_rejects_foreign_block_shape(monkeypatch, block_shape):
    monkeypatch.setattr(moe_mod, "is_xe3_arch", lambda: False)
    monkeypatch.setattr(moe_mod, "is_xe2_arch", lambda: True)
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: False)
    h = torch.zeros(1, 256, dtype=torch.bfloat16)
    w = torch.zeros(2, 512, 256, dtype=torch.float8_e4m3fn)
    w2 = torch.zeros(2, 256, 256, dtype=torch.float8_e4m3fn)
    scale = torch.zeros(2, 512, 8, dtype=torch.uint8)
    with pytest.raises(AssertionError, match="MXFP8 scales require"):
        moe_mod.fused_experts(
            h,
            w,
            w2,
            torch.ones(1, 1),
            torch.zeros(1, 1, dtype=torch.int32),
            use_fp8_w8a8=True,
            w1_scale=scale,
            w2_scale=scale,
            block_shape=block_shape,
        )


@pytest.mark.parametrize(
    "make, kwargs, target, use_mxfp8",
    [
        (_fp8_weights, dict(use_fp8_w8a8=True), "cutlass_fused_experts_fp8", False),
        (_mxfp8_weights, dict(use_fp8_w8a8=True), "cutlass_fused_experts_fp8", True),
        (
            _mxfp4_weights,
            dict(use_mxfp4_w4a16=True),
            "cutlass_fused_experts_mxfp4",
            None,
        ),
    ],
)
def test_block_scaled_forwarded_to_cutlass(
    deepklox_on, monkeypatch, make, kwargs, target, use_mxfp8
):
    # fused_experts hands the block-scaled formats, with their activation
    # options, to cutlass_fused_experts_*, which own both backends.
    monkeypatch.setattr(moe_mod, "is_xe2_arch", lambda: False)
    calls = []
    monkeypatch.setattr(
        moe_mod, target, lambda *args, **kw: calls.append((args, kw)) or args[0]
    )
    w1, s1 = make(N=512)
    w2, s2 = make(N=512, K=256)
    x = torch.zeros(4, 512, dtype=torch.bfloat16)
    topk = torch.zeros(4, 1, dtype=torch.int32)

    moe_mod.fused_experts(
        x,
        w1,
        w2,
        topk.float(),
        topk,
        w1_scale=s1,
        w2_scale=s2,
        activation="gelu",
        routed_scaling_factor=2.5,
        **kwargs,
    )

    ((args, kw),) = calls
    assert args[1] is w1 and args[3] is s1
    assert kw["activation"] == "gelu" and kw["routed_scaling_factor"] == 2.5
    if use_mxfp8 is not None:
        assert kw["use_mxfp8"] is use_mxfp8


def test_cutlass_wrappers_check_packing(deepklox_on):
    # With the flag on, bf16 activations and grids: the load-time prepack was
    # skipped. Packed scales with the flag off can run nowhere.
    w1, _ = _mxfp4_weights(N=512)
    w2, _ = _mxfp4_weights(N=512, K=256)
    grid1 = torch.full((2, 512, 16), 127, dtype=torch.uint8)
    grid2 = torch.full((2, 512, 8), 127, dtype=torch.uint8)
    x = torch.zeros(4, 512, dtype=torch.bfloat16)
    topk = torch.zeros(4, 1, dtype=torch.int32)
    with pytest.raises(ValueError, match="prepack_moe_weight_scales_xe3"):
        moe_mod.cutlass_fused_experts_mxfp4(x, w1, w2, grid1, grid2, topk.float(), topk)


def test_cutlass_wrappers_reject_packed_without_deepklox(monkeypatch):
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: False)
    w1, s1 = _mxfp4_weights(N=512)
    w2, s2 = _mxfp4_weights(N=512, K=256)
    x = torch.zeros(4, 512, dtype=torch.bfloat16)
    topk = torch.zeros(4, 1, dtype=torch.int32)
    with pytest.raises(ValueError, match="run only on deepklox"):
        moe_mod.cutlass_fused_experts_mxfp4(x, w1, w2, s1, s2, topk.float(), topk)


@pytest.mark.parametrize("kind", ["fp8_block", "mxfp4"])
def test_cutlass_wrappers_reject_marked_weights_on_native(monkeypatch, kind):
    # Natural scales with prepacked weights would pass every shape check, and
    # the native GEMMs would read the register image as a natural layout.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: False)
    if kind == "mxfp4":
        hidden = 512
        w1, w2 = (
            torch.zeros(2, n, k, dtype=torch.uint8) for n, k in ((512, 256), (512, 128))
        )
        s1 = torch.full((2, 512, 16), 127, dtype=torch.uint8)
        s2 = torch.full((2, 512, 8), 127, dtype=torch.uint8)
    else:
        hidden = 256
        w1, w2 = (
            torch.zeros(2, n, k, dtype=torch.float8_e4m3fn)
            for n, k in ((256, 256), (256, 128))
        )
        s1, s2 = torch.ones(2, 2, 2), torch.ones(2, 2, 1)
    for w in (w1, w2):
        setattr(w, moe_mod._DEEPKLOX_PREPACKED_ATTR, True)
    x = torch.zeros(4, hidden, dtype=torch.bfloat16)
    topk = torch.zeros(4, 1, dtype=torch.int32)
    with pytest.raises(ValueError, match="prepacked for deepklox"):
        _call_cutlass(kind, x, w1, w2, s1, s2, topk.float(), topk)


def test_ambiguous_mxfp8_and_tensor_scales(deepklox_on):
    # (K/32) * round_up(N, 64) == 128 for both weights: an MXFP8 surface is as
    # long as a per-tensor one. Without block_shape that means per-tensor.
    w1 = torch.zeros(2, 128, 32, dtype=torch.float8_e4m3fn)
    w2 = torch.zeros(2, 32, 64, dtype=torch.float8_e4m3fn)
    s = moe_mod.prepack_moe_weight_scales_xe3(torch.full((2,), 127, dtype=torch.uint8))
    pick = lambda kinds: moe_mod._deepklox_packed_kind(  # noqa: E731
        w1, w2, s, s, kinds, "fused_experts"
    )
    assert pick(moe_mod._DEEPKLOX_FP8_KINDS_UNHINTED) == "fp8_tensor"
    assert pick(("mxfp8",)) == "mxfp8"


@pytest.mark.parametrize(
    "dtype, store",
    [(torch.int8, torch.uint8), (torch.float8_e4m3fn, None), (torch.bfloat16, None)],
)
def test_prepack_moe_weights_xe3_keeps_dtype(monkeypatch, dtype, store):
    seen = []

    def fake_prepack(b):
        seen.append(b.dtype)
        return b.clone()

    fake = type(sys)("deepklox")
    fake.prepack_moe_weights_xe3 = fake_prepack
    monkeypatch.setattr(moe_mod, "import_deepklox", lambda: fake)
    w = torch.zeros(2, 64, 128).to(dtype)

    packed = moe_mod.prepack_moe_weights_xe3(w)

    # MXFP4 int8 weights reach deepklox as uint8 and come back as int8.
    assert seen == [store or dtype]
    assert packed.dtype == dtype and packed.shape == w.shape
    assert getattr(packed, moe_mod._DEEPKLOX_PREPACKED_ATTR, False)


# ---------------------------------------------------------------------------
# End to end on an Xe3P XPU with deepklox installed.
# ---------------------------------------------------------------------------


def _xe3p_with_deepklox() -> bool:
    if not torch.xpu.is_available():
        return False
    try:
        import deepklox  # noqa: F401
    except ImportError:
        return False
    return moe_mod.is_xe3_arch()


requires_deepklox = pytest.mark.skipif(
    not _xe3p_with_deepklox(), reason="needs an Xe3P XPU with deepklox installed"
)


def _fp8_group_qdq(x: torch.Tensor, group: int = 128) -> torch.Tensor:
    g = x.float().unflatten(-1, (-1, group))
    scale = g.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0
    q = (g / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).flatten(-2)


def _fp8_block_quant(w: torch.Tensor, block: int = 128):
    E, N, K = w.shape
    b = w.float().reshape(E, N // block, block, K // block, block)
    scale = b.abs().amax((2, 4), keepdim=True).clamp_min(1e-10) / 448.0
    q = (b / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    dq = (q.float() * scale).reshape(E, N, K)
    return q.reshape(E, N, K), scale.reshape(E, N // block, K // block), dq


def _mxfp8_quant_dequant(x: torch.Tensor) -> torch.Tensor:
    groups = x.float().reshape(*x.shape[:-1], -1, 32)
    amax = groups.abs().amax(dim=-1, keepdim=True)
    scale_exp = torch.ceil(torch.log2((amax / 448.0).clamp_min(1e-10)))
    scale_exp = scale_exp.clamp(-127, 127)
    scale = torch.exp2(scale_exp)
    q = (groups / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).reshape(x.shape)


def _mxfp8_weight_quant(w: torch.Tensor):
    E, N, K = w.shape
    groups = w.float().reshape(E, N, K // 32, 32)
    amax = groups.abs().amax(dim=-1)
    scale_exp = torch.ceil(torch.log2((amax / 448.0).clamp_min(1e-10)))
    scale_exp = scale_exp.clamp(-127, 127)
    scale = torch.exp2(scale_exp).unsqueeze(-1)
    q = (groups / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    dq = (q.float() * scale).reshape(E, N, K)
    scale_u8 = (scale_exp + 127).to(torch.uint8).reshape(E, N, K // 32)
    return q.reshape(E, N, K), scale_u8, dq


def _mxfp4_qdq(x: torch.Tensor) -> torch.Tensor:
    from mxfp4_utils import dequantize_mxfp4_2d, quantize_mxfp4_2d

    flat = x.float().reshape(-1, x.shape[-1]).cpu()
    packed, scales = quantize_mxfp4_2d(flat, 32)
    return dequantize_mxfp4_2d(packed, scales, dtype=torch.float32).reshape(x.shape)


def _reference_moe(x, w1_dq, w2_dq, topk_ids, topk_w, act_qdq):
    out = torch.zeros(x.shape, dtype=torch.float32)
    x_q = act_qdq(x)
    for t in range(x.shape[0]):
        for k in range(topk_ids.shape[1]):
            e = int(topk_ids[t, k])
            h = x_q[t] @ w1_dq[e].T
            gate, up = h.chunk(2)
            y = act_qdq((F.silu(gate) * up).unsqueeze(0))[0] @ w2_dq[e].T
            out[t] += topk_w[t, k] * y
    return out


def _prepacked(*weights):
    """The weights as SGLang passes them: packed once at load time."""
    return [moe_mod.prepack_moe_weights_xe3(w.xpu()) for w in weights]


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0).item()


# Fused vs unfused SwiGLU + MXFP4 quant of the second GEMM's input. The two differ
# only in the sigmoid (a few fp32 ulps), which occasionally moves an intermediate
# value across an E2M1 rounding midpoint: that input moves by one E2M1 step, at most
# 2 of the group's max 6, i.e. 1/3 of its group's magnitude, and the flips are
# unbiased. So the outputs differ elementwise by a fraction of max|out| while their
# norms agree. Observed on CRI over the fused-quant sweeps: max|diff| <= 0.13
# max|out|, | |fused| / |unfused| - 1 | <= 4e-4. A scale off by one exponent
# (x2) on any expert's rows gives >= 0.43 max|out| and >= 0.10 in the norm ratio,
# and x2 everywhere a norm ratio of 2 (cosine alone does not see that).
_FUSED_ACT_MAX_ABS_FRAC = 0.25
_FUSED_ACT_NORM_RTOL = 0.01


def _assert_fused_act_close(fused: torch.Tensor, unfused: torch.Tensor) -> None:
    f, u = fused.cpu().float(), unfused.cpu().float()
    max_abs = (f - u).abs().max().item()
    scale = u.abs().max().item()
    assert max_abs <= _FUSED_ACT_MAX_ABS_FRAC * scale, (max_abs, scale)
    norm_ratio = (f.norm() / u.norm()).item()
    assert abs(norm_ratio - 1) <= _FUSED_ACT_NORM_RTOL, norm_ratio
    assert _cosine(f, u) > 0.999


@requires_deepklox
@pytest.mark.parametrize("num_tokens,topk,E", [(1, 1, 4), (37, 2, 8)])
def test_fused_experts_fp8_block(monkeypatch, num_tokens, topk, E):
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    torch.manual_seed(0)
    H, I = 512, 256
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16) * 0.5
    w1_q, w1_s, w1_dq = _fp8_block_quant(torch.randn(E, 2 * I, H) * 0.05)
    w2_q, w2_s, w2_dq = _fp8_block_quant(torch.randn(E, H, I) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(num_tokens, E), -1), topk)

    out = moe_mod.fused_experts(
        x.xpu(),
        *_prepacked(w1_q, w2_q),
        topk_w.xpu(),
        topk_ids.xpu(),
        use_fp8_w8a8=True,
        w1_scale=moe_mod.prepack_moe_weight_scales_xe3(w1_s.xpu()),
        w2_scale=moe_mod.prepack_moe_weight_scales_xe3(w2_s.xpu()),
    )
    ref = _reference_moe(x, w1_dq, w2_dq, topk_ids, topk_w, _fp8_group_qdq)
    assert _cosine(out.cpu(), ref) > 0.99


@requires_deepklox
@pytest.mark.parametrize("num_tokens", [1, 37, 300])
def test_fused_experts_fp8_block_drops_negative_ids(monkeypatch, num_tokens):
    # Expert parallelism marks experts owned by other ranks with -1.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    torch.manual_seed(0)
    E, topk, H, I = 8, 4, 512, 256
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16) * 0.5
    w1_q, w1_s, w1_dq = _fp8_block_quant(torch.randn(E, 2 * I, H) * 0.05)
    w2_q, w2_s, w2_dq = _fp8_block_quant(torch.randn(E, H, I) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(num_tokens, E), -1), topk)
    local = topk_ids < E // 2
    local[0] = False  # a token that has no local expert at all

    out = moe_mod.fused_experts(
        x.xpu(),
        *_prepacked(w1_q, w2_q),
        topk_w.xpu(),
        torch.where(local, topk_ids, -1).int().xpu(),
        use_fp8_w8a8=True,
        w1_scale=moe_mod.prepack_moe_weight_scales_xe3(w1_s.xpu()),
        w2_scale=moe_mod.prepack_moe_weight_scales_xe3(w2_s.xpu()),
    )
    ref = _reference_moe(x, w1_dq, w2_dq, topk_ids, topk_w * local, _fp8_group_qdq)
    assert torch.count_nonzero(out[0]) == 0
    if num_tokens > 1:
        assert _cosine(out.cpu(), ref) > 0.99


@requires_deepklox
def test_fused_experts_mxfp8(monkeypatch):
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    torch.manual_seed(0)
    num_tokens, topk, E = 37, 2, 8
    H, I = 512, 256
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16) * 0.5
    w1_q, w1_s, w1_dq = _mxfp8_weight_quant(torch.randn(E, 2 * I, H) * 0.05)
    w2_q, w2_s, w2_dq = _mxfp8_weight_quant(torch.randn(E, H, I) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(num_tokens, E), -1), topk)

    out = moe_mod.fused_experts(
        x.xpu(),
        *_prepacked(w1_q, w2_q),
        topk_w.xpu(),
        topk_ids.xpu(),
        use_fp8_w8a8=True,
        w1_scale=moe_mod.prepack_moe_weight_scales_xe3(w1_s.xpu()),
        w2_scale=moe_mod.prepack_moe_weight_scales_xe3(w2_s.xpu()),
        block_shape=[1, 32],
    )
    ref = _reference_moe(x, w1_dq, w2_dq, topk_ids, topk_w, _mxfp8_quant_dequant)
    assert _cosine(out.cpu(), ref) > 0.99


@requires_deepklox
@pytest.mark.parametrize("intermediate", [256, 320])
@pytest.mark.parametrize("num_tokens,topk,E", [(1, 1, 4), (37, 2, 8), (37, 8, 32)])
def test_fused_experts_mxfp4(monkeypatch, num_tokens, topk, E, intermediate):
    from mxfp4_utils import dequantize_mxfp4_2d, quantize_mxfp4_2d

    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    torch.manual_seed(0)
    H, I = 512, intermediate
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16) * 0.5

    def quant_weight(w):
        E_, N, K = w.shape
        packed, scales = quantize_mxfp4_2d(w.reshape(E_ * N, K), 32)
        dq = dequantize_mxfp4_2d(packed, scales, dtype=torch.float32)
        return (
            packed.reshape(E_, N, K // 2).view(torch.int8),
            scales.reshape(E_, N, K // 32),  # E8M0 bytes, as fused_experts takes
            dq.reshape(E_, N, K),
        )

    w1_q, w1_s, w1_dq = quant_weight(torch.randn(E, 2 * I, H) * 0.05)
    w2_q, w2_s, w2_dq = quant_weight(torch.randn(E, H, I) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(num_tokens, E), -1), topk)

    out = moe_mod.fused_experts(
        x.xpu(),
        *_prepacked(w1_q, w2_q),
        topk_w.xpu(),
        topk_ids.xpu(),
        use_mxfp4_w4a16=True,
        w1_scale=moe_mod.prepack_moe_weight_scales_xe3(w1_s.xpu()),
        w2_scale=moe_mod.prepack_moe_weight_scales_xe3(w2_s.xpu()),
    )
    ref = _reference_moe(x, w1_dq, w2_dq, topk_ids, topk_w, _mxfp4_qdq)
    assert _cosine(out.cpu(), ref) > 0.98


@requires_deepklox
@pytest.mark.parametrize(
    "num_tokens,topk,E", [(1, 4, 8), (37, 4, 8), (300, 4, 8), (37, 8, 32)]
)
def test_fused_experts_mxfp4_drops_negative_ids(monkeypatch, num_tokens, topk, E):
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    torch.manual_seed(0)
    H, I = 512, 256
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16) * 0.5
    w1_q, w1_s, w1_dq = _mxfp4_quant(torch.randn(E, 2 * I, H) * 0.05)
    w2_q, w2_s, w2_dq = _mxfp4_quant(torch.randn(E, H, I) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(num_tokens, E), -1), topk)
    local = topk_ids < E // 2
    local[0] = False

    out = moe_mod.fused_experts(
        x.xpu(),
        *_prepacked(w1_q, w2_q),
        topk_w.xpu(),
        torch.where(local, topk_ids, -1).int().xpu(),
        use_mxfp4_w4a16=True,
        w1_scale=moe_mod.prepack_moe_weight_scales_xe3(w1_s.xpu()),
        w2_scale=moe_mod.prepack_moe_weight_scales_xe3(w2_s.xpu()),
    )
    ref = _reference_moe(x, w1_dq, w2_dq, topk_ids, topk_w * local, _mxfp4_qdq)
    assert torch.count_nonzero(out[0]) == 0
    if num_tokens > 1:
        assert _cosine(out.cpu(), ref) > 0.98


@pytest.mark.parametrize("num_rows,expected", [(64, 64), (8192, 3000)])
def test_routed_rows_trims_large_calls_only(num_rows, expected):
    m_counts = torch.tensor([1000, 0, 2000], dtype=torch.int32)
    assert moe_mod._routed_rows(m_counts, num_rows) == expected


def test_deepklox_fused_moe_with_no_local_route_zeroes_output(monkeypatch):
    def no_gemm(*args, **kwargs):
        raise AssertionError("no row is routed here")

    monkeypatch.setattr(moe_mod, "_deepklox_grouped_gemm", no_gemm)
    rows = 2 * moe_mod._DEEPKLOX_TRIM_MIN_ROWS
    out = torch.ones(rows // 4, 64, dtype=torch.bfloat16)
    moe_mod._deepklox_fused_moe(
        torch.empty(rows, 64, dtype=torch.bfloat16),
        None,
        None,
        None,
        None,
        "mxfp4",
        torch.zeros(4, dtype=torch.int32),
        torch.full((rows,), -1, dtype=torch.int32),
        torch.ones(rows // 4, 4),
        out,
        "silu",
        None,
        None,
        None,
        None,
    )
    assert torch.count_nonzero(out) == 0


@requires_deepklox
def test_fused_experts_mxfp4_ep_trims_unrouted_rows(monkeypatch):
    # Expert parallelism: half the experts live on other ranks (-1 ids). The
    # trimmed call must match running every row bit for bit.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    torch.manual_seed(0)
    num_tokens, topk, E, intermediate = 2048, 4, 8, 256
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16).xpu() * 0.5
    w1_q, w1_s, _ = _mxfp4_quant(torch.randn(E, 2 * intermediate, H) * 0.05)
    w2_q, w2_s, _ = _mxfp4_quant(torch.randn(E, H, intermediate) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(num_tokens, E), -1), topk)
    local_ids = torch.where(topk_ids < E // 2, topk_ids, -1).int()
    assert num_tokens * topk >= moe_mod._DEEPKLOX_TRIM_MIN_ROWS

    def run():
        return moe_mod.fused_experts(
            x,
            *_prepacked(w1_q, w2_q),
            topk_w.xpu(),
            local_ids.xpu(),
            use_mxfp4_w4a16=True,
            w1_scale=moe_mod.prepack_moe_weight_scales_xe3(w1_s.xpu()),
            w2_scale=moe_mod.prepack_moe_weight_scales_xe3(w2_s.xpu()),
        )

    trimmed = run()
    monkeypatch.setattr(moe_mod, "_DEEPKLOX_TRIM_MIN_ROWS", 1 << 62)
    full = run()
    assert torch.equal(trimmed, full)


@requires_deepklox
@pytest.mark.parametrize("swiglu_limit", [None, 7.0])
@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("act,gather", [(True, False), (False, True), (True, True)])
# 2048 tokens x topk 4 = 8192 routes >= _DEEPKLOX_TRIM_MIN_ROWS: under EP the
# gather runs on the routed rows only.
@pytest.mark.parametrize("num_tokens", [300, 2048])
def test_fused_experts_mxfp4_fused_quant(
    monkeypatch, swiglu_limit, ep, act, gather, num_tokens
):
    """set_moe_fused_quant (fused gather / act quant): the first /
    second GEMM's A operands come from one gather (or SwiGLU) + MXFP4 +
    scale-surface launch. The gather is bit-exact; the SwiGLU differs from the
    unfused path only in the sigmoid, within the MXFP4 noise."""
    from sgl_kernel import deepklox_moe_act_quant

    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    # The unfused arm must be prepare_moe_input + unfused producers, not the
    # default SYCL route path.
    monkeypatch.setattr(moe_mod, "_deepklox_fusable", lambda *a: False)
    calls = _spy_triton_producers(monkeypatch)
    torch.manual_seed(0)
    topk, E, intermediate = 4, 8, 256
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16).xpu() * 0.5
    w1_q, w1_s, _ = _mxfp4_quant(torch.randn(E, 2 * intermediate, H) * 0.05)
    w2_q, w2_s, _ = _mxfp4_quant(torch.randn(E, H, intermediate) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(num_tokens, E), -1), topk)
    if ep:  # other ranks' experts are -1
        topk_ids = torch.where(topk_ids < E // 2, topk_ids, -1)

    def run(fused):
        monkeypatch.setattr(deepklox_moe_act_quant, "_fused_act_quant", fused and act)
        monkeypatch.setattr(
            deepklox_moe_act_quant, "_fused_gather_quant", fused and gather
        )
        return moe_mod.fused_experts(
            x,
            *_prepacked(w1_q, w2_q),
            topk_w.xpu(),
            topk_ids.int().xpu(),
            use_mxfp4_w4a16=True,
            w1_scale=moe_mod.prepack_moe_weight_scales_xe3(w1_s.xpu()),
            w2_scale=moe_mod.prepack_moe_weight_scales_xe3(w2_s.xpu()),
            swiglu_limit=swiglu_limit,
        )

    unfused = run(False)
    assert calls == {"gather": 0, "act": 0}
    fused = run(True)
    assert calls == {"gather": int(gather), "act": int(act)}
    if not act:
        assert torch.equal(fused, unfused)
    else:
        _assert_fused_act_close(fused, unfused)


def _decode_routing(num_tokens, topk, num_experts, ep, seed):
    """Softmax top-k routing; under EP this rank owns a quarter of the experts and
    the other ranks' ids are -1, so most experts get no rows."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(num_tokens, num_experts, generator=g)
    topk_w, topk_ids = torch.topk(torch.softmax(logits, -1), topk)
    if ep:
        topk_ids = torch.where(topk_ids < num_experts // 4, topk_ids, -1)
    return topk_w, topk_ids.int()


def _mxfp4_moe_weights(num_experts, intermediate, seed):
    torch.manual_seed(seed)
    w1_q, w1_s, _ = _mxfp4_quant(torch.randn(num_experts, 2 * intermediate, H) * 0.05)
    w2_q, w2_s, _ = _mxfp4_quant(torch.randn(num_experts, H, intermediate) * 0.05)
    return (
        *_prepacked(w1_q, w2_q),
        moe_mod.prepack_moe_weight_scales_xe3(w1_s.xpu()),
        moe_mod.prepack_moe_weight_scales_xe3(w2_s.xpu()),
    )


@requires_deepklox
@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("act", [False, True])
# Decode / speculative-verify sizes (1 and 4 requests, 20 requests x 6 tokens),
# which keep every row because they are small, and one call past
# _DEEPKLOX_TRIM_MIN_ROWS that keeps every row only under set_moe_no_host_sync.
@pytest.mark.parametrize(
    "num_tokens,no_host_sync", [(1, False), (4, False), (120, False), (1100, True)]
)
def test_fused_experts_mxfp4_keep_all_rows(
    monkeypatch, ep, act, num_tokens, no_host_sync
):
    """When every expert-grouped row is kept, the fused producers write the A-scale
    surfaces carved from _zeroed_moe_scratch, sized for all topk rows over every
    expert in the installed deepklox's layout (deepklox_surface_elems), with most
    experts empty under EP. moe_gemm reads them; the result equals the unfused
    path, which packs its own surfaces (bit for bit when only the gather is fused)."""
    from sgl_kernel import deepklox_moe_act_quant

    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    monkeypatch.setattr(moe_mod, "_deepklox_fusable", lambda *a: False)
    calls = _spy_triton_producers(monkeypatch)
    topk, num_experts, intermediate = 6, 32, 256
    w1, w2, s1, s2 = _mxfp4_moe_weights(num_experts, intermediate, seed=0)
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16).xpu() * 0.5
    topk_w, topk_ids = _decode_routing(num_tokens, topk, num_experts, ep, seed=1)
    assert no_host_sync == (num_tokens * topk >= moe_mod._DEEPKLOX_TRIM_MIN_ROWS)
    monkeypatch.setattr(deepklox_moe_act_quant, "_no_host_sync", no_host_sync)
    monkeypatch.setattr(
        deepklox_moe_act_quant,
        "_surface_programs",
        deepklox_moe_act_quant.DEFAULT_SURFACE_PROGRAMS if no_host_sync else 0,
    )

    def run(fused):
        monkeypatch.setattr(deepklox_moe_act_quant, "_fused_act_quant", fused and act)
        monkeypatch.setattr(deepklox_moe_act_quant, "_fused_gather_quant", fused)
        return moe_mod.fused_experts(
            x,
            w1,
            w2,
            topk_w.xpu(),
            topk_ids.xpu(),
            use_mxfp4_w4a16=True,
            w1_scale=s1,
            w2_scale=s2,
        )

    unfused = run(False)
    assert calls == {"gather": 0, "act": 0}
    fused = run(True)
    # Every row is kept, so the producers run even when no route is local.
    assert calls == {"gather": 1, "act": int(act)}
    if not act:
        assert torch.equal(fused, unfused)
    elif not unfused.any():  # EP with no local route: both paths leave zeros
        assert not fused.any()
    else:
        _assert_fused_act_close(fused, unfused)


@requires_deepklox
@pytest.mark.parametrize("ep", [False, True])
def test_fused_experts_mxfp4_fused_quant_graph_replay(monkeypatch, ep):
    """Decode under XPU graph capture (as DSpark runs it): the scratch, including
    the A-scale surfaces, is allocated once at capture from the static shapes and
    has to fit every routing replayed into it. Replays with new routings, one of
    them piling every row onto topk experts, equal eager calls bit for bit."""
    from sgl_kernel import deepklox_moe_act_quant

    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    monkeypatch.setattr(deepklox_moe_act_quant, "_fused_act_quant", True)
    monkeypatch.setattr(deepklox_moe_act_quant, "_fused_gather_quant", True)
    calls = _spy_triton_producers(monkeypatch)
    num_tokens, topk, num_experts, intermediate = 120, 6, 32, 256
    w1, w2, s1, s2 = _mxfp4_moe_weights(num_experts, intermediate, seed=0)

    inputs = []
    for seed in range(3):
        topk_w, topk_ids = _decode_routing(num_tokens, topk, num_experts, ep, seed)
        inputs.append((torch.randn(num_tokens, H) * 0.5, topk_w, topk_ids))
    skewed = torch.arange(topk, dtype=torch.int32).repeat(num_tokens, 1)
    inputs.append(
        (
            torch.randn(num_tokens, H) * 0.5,
            torch.full((num_tokens, topk), 1 / topk),
            skewed,
        )
    )

    x = torch.empty(num_tokens, H, dtype=torch.bfloat16, device="xpu")
    topk_w_buf = torch.empty(num_tokens, topk, dtype=torch.float32, device="xpu")
    topk_ids_buf = torch.empty(num_tokens, topk, dtype=torch.int32, device="xpu")

    def load(i):
        xi, wi, ids = inputs[i]
        x.copy_(xi.to(torch.bfloat16))
        topk_w_buf.copy_(wi)
        topk_ids_buf.copy_(ids)

    def run():
        return moe_mod.fused_experts(
            x,
            w1,
            w2,
            topk_w_buf,
            topk_ids_buf,
            use_mxfp4_w4a16=True,
            w1_scale=s1,
            w2_scale=s2,
        )

    eager = []
    for i in range(len(inputs)):
        load(i)
        eager.append(run().clone())
    torch.xpu.synchronize()
    # The Triton producers, not the default SYCL route path, are under test.
    assert calls == {"gather": len(inputs), "act": len(inputs)}

    load(0)
    for _ in range(3):
        run()
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        out = run()
    for i in range(len(inputs)):
        load(i)
        out.fill_(float("nan"))
        graph.replay()
        torch.xpu.synchronize()
        assert torch.equal(out, eager[i]), f"routing {i}"


@requires_deepklox
@pytest.mark.parametrize("ep", [False, True])
def test_fused_experts_mxfp4_triton_combine(monkeypatch, ep):
    """set_triton_combine: the weighted combine after the second GEMM
    runs as one Triton launch; it matches apply_shuffle_mul_sum, EP drops included."""
    from sgl_kernel import moe_combine_triton

    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    torch.manual_seed(0)
    num_tokens, topk, E, intermediate = 300, 4, 8, 256
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16).xpu() * 0.5
    w1_q, w1_s, _ = _mxfp4_quant(torch.randn(E, 2 * intermediate, H) * 0.05)
    w2_q, w2_s, _ = _mxfp4_quant(torch.randn(E, H, intermediate) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(num_tokens, E), -1), topk)
    if ep:  # other ranks' experts are -1
        topk_ids = torch.where(topk_ids < E // 2, topk_ids, -1)

    def run(triton_combine):
        monkeypatch.setattr(moe_combine_triton, "_triton_combine", triton_combine)
        return moe_mod.fused_experts(
            x,
            *_prepacked(w1_q, w2_q),
            topk_w.xpu(),
            topk_ids.int().xpu(),
            use_mxfp4_w4a16=True,
            w1_scale=moe_mod.prepack_moe_weight_scales_xe3(w1_s.xpu()),
            w2_scale=moe_mod.prepack_moe_weight_scales_xe3(w2_s.xpu()),
            routed_scaling_factor=1.5,
        )

    sycl, triton_out = run(False), run(True)
    torch.testing.assert_close(triton_out.float(), sycl.float(), rtol=2**-7, atol=1e-6)


# ---------------------------------------------------------------------------
# The kinds this file's first end-to-end tests do not cover, the cutlass
# wrappers called directly, and the activations between the GEMMs on both of
# the wrappers' backends.
# ---------------------------------------------------------------------------


def _xe3p() -> bool:
    return torch.xpu.is_available() and moe_mod.is_xe3_arch()


requires_xe3 = pytest.mark.skipif(not _xe3p(), reason="needs an Xe3P XPU")

H, I = 512, 256


def _e8m0_value(exp: torch.Tensor) -> torch.Tensor:
    return torch.pow(2.0, exp.float())


def _mxfp8_quant(w: torch.Tensor):
    """[E, N, K] -> (fp8, E8M0 grid [E, N, K/32] bytes, dequantized)."""
    E, N, K = w.shape
    g = w.float().reshape(E, N, K // 32, 32)
    exp = torch.ceil(torch.log2(g.abs().amax(-1).clamp_min(1e-12) / 448.0))
    q = (g / _e8m0_value(exp)[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    dq = (q.float() * _e8m0_value(exp)[..., None]).reshape(E, N, K)
    return q.reshape(E, N, K), (exp + 127).to(torch.uint8), dq


def _tensor_quant(w: torch.Tensor):
    """[E, N, K] -> (fp8, one E8M0 byte per expert, dequantized)."""
    exp = torch.ceil(torch.log2(w.float().abs().amax((1, 2)).clamp_min(1e-12) / 448.0))
    scale = _e8m0_value(exp)[:, None, None]
    q = (w.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, (exp + 127).to(torch.uint8), q.float() * scale


def _mxfp4_quant(w: torch.Tensor):
    from mxfp4_utils import dequantize_mxfp4_2d, quantize_mxfp4_2d

    E, N, K = w.shape
    packed, scales = quantize_mxfp4_2d(w.reshape(E * N, K), 32)
    dq = dequantize_mxfp4_2d(packed, scales, dtype=torch.float32)
    return (
        packed.reshape(E, N, K // 2).view(torch.int8),
        scales.reshape(E, N, K // 32),
        dq.reshape(E, N, K),
    )


def _mxfp8_qdq(x: torch.Tensor) -> torch.Tensor:
    g = x.float().unflatten(-1, (-1, 32))
    exp = torch.ceil(
        torch.log2(g.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 448.0)
    )
    q = (g / _e8m0_value(exp)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * _e8m0_value(exp)).flatten(-2)


def _tensor_qdq(x: torch.Tensor) -> torch.Tensor:
    exp = torch.ceil(
        torch.log2(x.float().abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0)
    )
    q = (x.float() / _e8m0_value(exp)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.float() * _e8m0_value(exp)


# kind -> (weight quantizer, activation qdq, scale dtype as the entry points take it)
_KINDS = {
    "fp8_block": (lambda w: _fp8_block_quant(w), _fp8_group_qdq),
    "mxfp8": (_mxfp8_quant, _mxfp8_qdq),
    "fp8_tensor": (_tensor_quant, _tensor_qdq),
    "mxfp4": (_mxfp4_quant, _mxfp4_qdq),
    "bf16": (
        lambda w: (w.to(torch.bfloat16), None, w.to(torch.bfloat16).float()),
        lambda x: x.float(),
    ),
}

_ACTIVATIONS = {
    "silu": {},
    "gelu": dict(activation="gelu"),
    "relu2": dict(activation="relu2"),
    "gpt_oss_swiglu": dict(gemm1_alpha=1.702, gemm1_limit=7.0),
    "dsv4_swiglu": dict(swiglu_limit=10.0),
    # GEMM1 outputs here are ~0.5, so only a limit this low actually clamps.
    "dsv4_swiglu_clamped": dict(swiglu_limit=0.25),
    # Kimi-K3 SiTU: gemm1_alpha is beta (None = the kernel's 4.0), gemm1_limit is
    # linear_beta (None = no up softcap). MXFP4 only (the FP8 wrappers reject situ).
    "situ_default": dict(activation="situ"),
    "situ_k3": dict(activation="situ", gemm1_alpha=4.0, gemm1_limit=25.0),
    # With GEMM1 outputs ~0.5, beta 4 and linear_beta 25 leave both tanh softcaps
    # in their linear range (situ ~ silu there); these small values make them bend.
    "situ_capped": dict(activation="situ", gemm1_alpha=0.25, gemm1_limit=0.2),
    "situ_capped_no_linear_beta": dict(activation="situ", gemm1_alpha=0.25),
}

_SITU_DEFAULT_BETA = 4.0  # cutlass_fused_experts_mxfp4's default when gemm1_alpha is None


def _reference_activation(
    h, activation="silu", gemm1_alpha=None, gemm1_limit=None, swiglu_limit=None
):
    if activation == "situ":
        # Pure-PyTorch SiTU, independent of the situ_and_mul kernel under test.
        beta = _SITU_DEFAULT_BETA if gemm1_alpha is None else gemm1_alpha
        gate, up = h.float().chunk(2, dim=-1)
        gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
        if gemm1_limit is not None:
            up = gemm1_limit * torch.tanh(up / gemm1_limit)
        return gate * up
    if gemm1_alpha is not None:
        # Device-only op, applied to bf16 GEMM1 output like the paths under test.
        out = torch.ops.sgl_kernel.swiglu_gpt_oss_sigmoid_alpha(
            h.to(torch.bfloat16).xpu(), gemm1_alpha, gemm1_limit
        )
        return out.float().cpu()
    if activation == "relu2":
        return F.relu(h) ** 2
    gate, up = h.chunk(2, dim=-1)
    if activation == "gelu":
        return F.gelu(gate, approximate="tanh") * up
    if swiglu_limit is not None:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(-swiglu_limit, swiglu_limit)
    return F.silu(gate) * up


def _reference_moe_act(x, w1_dq, w2_dq, topk_ids, topk_w, act_qdq, rsf=None, **act):
    pairs = [
        (t, k, int(topk_ids[t, k]))
        for t in range(x.shape[0])
        for k in range(topk_ids.shape[1])
    ]
    x_q = act_qdq(x)
    h = torch.stack([x_q[t] @ w1_dq[e].T for t, _, e in pairs])
    h_q = act_qdq(_reference_activation(h, **act))
    out = torch.zeros(x.shape, dtype=torch.float32)
    for i, (t, k, e) in enumerate(pairs):
        out[t] += topk_w[t, k] * (h_q[i] @ w2_dq[e].T)
    return out * (1.0 if rsf is None else rsf)


def _inputs(kind, num_tokens, topk, E, gate=2, seed=0):
    torch.manual_seed(seed)
    quant, act_qdq = _KINDS[kind]
    x = torch.randn(num_tokens, H, dtype=torch.bfloat16) * 0.5
    w1 = quant(torch.randn(E, gate * I, H) * 0.05)
    w2 = quant(torch.randn(E, H, I) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(num_tokens, E), -1), topk)
    return x, w1, w2, topk_w, topk_ids.to(torch.int32), act_qdq


def _packed_inputs(w1, w2):
    """Weights and scales as SGLang passes them on deepklox: packed at load time."""
    (q1, s1, _), (q2, s2, _) = w1, w2
    pack_s = lambda s: (
        None if s is None else moe_mod.prepack_moe_weight_scales_xe3(s.xpu())
    )  # noqa: E731
    return (*_prepacked(q1, q2), pack_s(s1), pack_s(s2))


@requires_deepklox
@pytest.mark.parametrize("num_tokens,topk,E", [(1, 1, 4), (37, 2, 8)])
@pytest.mark.parametrize("kind", ["mxfp8", "fp8_tensor", "bf16"])
def test_fused_experts_more_kinds(monkeypatch, kind, num_tokens, topk, E):
    # mxfp8 is forwarded to cutlass_fused_experts_fp8; per-tensor FP8 and bf16
    # run on deepklox inside fused_experts.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    x, w1, w2, topk_w, topk_ids, act_qdq = _inputs(kind, num_tokens, topk, E)
    q1, q2, s1, s2 = _packed_inputs(w1, w2)

    out = moe_mod.fused_experts(
        x.xpu(),
        q1,
        q2,
        topk_w.xpu(),
        topk_ids.xpu(),
        use_fp8_w8a8=kind != "bf16",
        w1_scale=s1,
        w2_scale=s2,
    )
    ref = _reference_moe_act(x, w1[2], w2[2], topk_ids, topk_w, act_qdq)
    assert _cosine(out.cpu(), ref) > 0.99


def _call_cutlass(kind, x, q1, q2, s1, s2, topk_w, topk_ids, **opts):
    if kind == "mxfp4":
        return moe_mod.cutlass_fused_experts_mxfp4(
            x, q1, q2, s1, s2, topk_w, topk_ids, **opts
        )
    E, dev = q1.shape[0], x.device
    unused = torch.empty((0,), dtype=torch.int64, device=dev)
    return moe_mod.cutlass_fused_experts_fp8(
        x,
        q1,
        q2,
        s1,
        s2,
        topk_w,
        topk_ids,
        *([unused] * 4),
        torch.zeros((64 * 1024 * 1024,), dtype=torch.uint8, device=dev),
        *([unused] * 5),
        torch.empty((E,), dtype=torch.int32, device=dev),
        torch.empty((E, 3), dtype=torch.int32, device=dev),
        torch.empty((E, 3), dtype=torch.int32, device=dev),
        use_mxfp8=kind == "mxfp8",
        **opts,
    )


@pytest.fixture(params=["native", "deepklox"])
def backend(request, monkeypatch):
    if not _xe3p():
        pytest.skip("needs an Xe3P XPU")
    if request.param == "deepklox" and not _xe3p_with_deepklox():
        pytest.skip("needs deepklox")
    on = request.param == "deepklox"
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: on)
    return request.param


@pytest.mark.parametrize("act", list(_ACTIVATIONS))
@pytest.mark.parametrize("kind", ["fp8_block", "mxfp8", "mxfp4"])
def test_cutlass_wrappers(backend, kind, act):
    # One reference for both backends of cutlass_fused_experts_*, every
    # activation between the GEMMs, and routed scaling in the combine.
    if act.startswith("situ") and kind != "mxfp4":
        pytest.skip("situ runs only in cutlass_fused_experts_mxfp4")
    opts = dict(_ACTIVATIONS[act], routed_scaling_factor=2.5)
    gate = 1 if opts.get("activation") == "relu2" else 2
    x, w1, w2, topk_w, topk_ids, act_qdq = _inputs(kind, 37, 2, 8, gate=gate)
    if backend == "deepklox":
        q1, q2, s1, s2 = _packed_inputs(w1, w2)
    else:
        q1, q2 = w1[0].xpu(), w2[0].xpu()
        s1, s2 = w1[1].xpu(), w2[1].xpu()
        if kind == "mxfp4":
            q1, q2 = q1.view(torch.uint8), q2.view(torch.uint8)

    out = _call_cutlass(
        kind, x.xpu(), q1, q2, s1, s2, topk_w.xpu(), topk_ids.xpu(), **opts
    )
    rsf = opts.pop("routed_scaling_factor")
    ref = _reference_moe_act(
        x, w1[2], w2[2], topk_ids, topk_w, act_qdq, rsf=rsf, **opts
    )
    if act == "dsv4_swiglu_clamped":
        # Most of GEMM1's output must lie past the limit, or the clamp is untested.
        h = act_qdq(x) @ w1[2][0].T
        assert (h.abs() > opts["swiglu_limit"]).float().mean() > 0.3
    if act.startswith("situ_capped"):
        # The softcaps must bend, or a situ that runs as plain SiLU would pass the
        # cosine check below too (about 0.79 / 0.89 against SiLU here).
        silu_ref = _reference_moe_act(x, w1[2], w2[2], topk_ids, topk_w, act_qdq, rsf=rsf)
        assert _cosine(ref, silu_ref) < 0.95
    assert _cosine(out.cpu(), ref) > (0.98 if kind == "mxfp4" else 0.99)
    # Cosine is blind to a uniform scale, so check the factor was applied.
    unscaled = _call_cutlass(
        kind, x.xpu(), q1, q2, s1, s2, topk_w.xpu(), topk_ids.xpu(), **opts
    )
    torch.testing.assert_close(
        out.float(), unscaled.float() * rsf, rtol=2e-2, atol=1e-2
    )


@requires_deepklox
@pytest.mark.parametrize("swiglu_limit", [None, 0.25])
@pytest.mark.parametrize(
    "num_tokens,topk,E,drop",
    [
        (37, 2, 8, False),
        (54, 8, 128, False),
        (10, 8, 128, True),
        (300, 4, 16, True),
        (1024, 8, 16, True),
    ],
)
@pytest.mark.parametrize("kind", ["fp8_block", "mxfp8", "mxfp4"])
def test_fused_producers_match_unfused(
    monkeypatch, kind, num_tokens, topk, E, drop, swiglu_limit
):
    # The fused scatter/activation + quant + pack kernels must hand deepklox
    # the same operands as scatter, quantize and pack done separately.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    x, w1, w2, topk_w, topk_ids, _ = _inputs(kind, num_tokens, topk, E)
    if drop:  # expert parallelism: other ranks' experts are -1
        topk_ids = torch.where(topk_ids < E // 2, topk_ids, -1)
    q1, q2, s1, s2 = _packed_inputs(w1, w2)
    opts = dict(swiglu_limit=swiglu_limit, routed_scaling_factor=2.5)

    def run():
        return _call_cutlass(
            kind, x.xpu(), q1, q2, s1, s2, topk_w.xpu(), topk_ids.xpu(), **opts
        )

    fused = run()
    monkeypatch.setattr(moe_mod, "_deepklox_fusable", lambda *a: False)
    unfused = run()
    assert torch.isfinite(unfused).all()
    assert torch.equal(fused, unfused)


@requires_deepklox
@pytest.mark.parametrize("kind", ["fp8_block", "mxfp8", "mxfp4"])
def test_fused_path_graph_replay(monkeypatch, kind):
    # Serving replays a captured MoE with new routing each step, so the routing
    # kernel must refresh the counts, offsets and surfaces rather than replay
    # the captured ones.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    num_tokens, topk, E = 54, 8, 128
    x, w1, w2, topk_w, ids_a, _ = _inputs(kind, num_tokens, topk, E)
    ids_b = _inputs(kind, num_tokens, topk, E, seed=1)[4]
    ids_drop = torch.where(ids_b < E // 2, ids_b, -1)
    q1, q2, s1, s2 = _packed_inputs(w1, w2)
    x, topk_w = x.xpu(), topk_w.xpu()
    static_ids = ids_a.xpu().clone()

    def run(ids):
        return _call_cutlass(kind, x, q1, q2, s1, s2, topk_w, ids)

    run(static_ids)
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        out = run(static_ids)
    for ids in (ids_b, ids_drop, ids_a):
        static_ids.copy_(ids.xpu())
        out.fill_(float("nan"))
        graph.replay()
        torch.xpu.synchronize()
        assert torch.equal(out, run(ids.xpu()))


@requires_deepklox
def test_fused_path_rejects_wider_output(monkeypatch):
    # The fused combine writes a's dtype; a wider output stays on the unfused
    # path, where moe_gemm rejects it instead of being half written.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    x, w1, w2, topk_w, topk_ids, _ = _inputs("mxfp8", 16, 2, 8)
    q1, q2, s1, s2 = _packed_inputs(w1, w2)
    out = torch.empty(x.shape, dtype=torch.float32, device="xpu")
    with pytest.raises(RuntimeError, match="bf16 output"):
        _call_cutlass(
            "mxfp8", x.xpu(), q1, q2, s1, s2, topk_w.xpu(), topk_ids.xpu(), output=out
        )


@requires_deepklox
@pytest.mark.parametrize("kind", ["fp8_block", "mxfp8", "mxfp4"])
def test_fused_path_honors_triton_combine(monkeypatch, kind):
    # set_triton_combine(True) selects moe_combine, which may also write an
    # FP8 target the SYCL combine knows nothing about. The spy combines with
    # the SYCL op, so the run needs no Triton compiler.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    x, w1, w2, topk_w, topk_ids, _ = _inputs(kind, 37, 2, 8)
    q1, q2, s1, s2 = _packed_inputs(w1, w2)

    def run():
        return _call_cutlass(
            kind, x.xpu(), q1, q2, s1, s2, topk_w.xpu(), topk_ids.xpu()
        )

    sycl = run()
    calls = []

    def spy(src, out, routes, weights, routed_scaling_factor=None):
        calls.append(src.shape)
        scale = 1.0 if routed_scaling_factor is None else routed_scaling_factor
        torch.ops.sgl_kernel.apply_shuffle_mul_sum.default(
            src, out, routes, scale, weights
        )
        return out

    monkeypatch.setattr(moe_mod, "use_triton_combine", lambda: True)
    monkeypatch.setattr(moe_mod, "moe_combine", spy)
    assert torch.equal(run(), sycl)
    assert len(calls) == 1


@requires_deepklox
@pytest.mark.parametrize("num_tokens", [1, 32])
def test_fused_path_passes_num_tokens(monkeypatch, num_tokens):
    # Both GEMMs get the token count, which bounds every expert's rows and lets
    # small decode batches take deepklox's decode plan; it is a speed hint, so
    # the output must equal the one without it.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    x, w1, w2, topk_w, topk_ids, _ = _inputs("mxfp4", num_tokens, 8, 128)
    q1, q2, s1, s2 = _packed_inputs(w1, w2)
    import deepklox as dk

    real, seen = dk.moe_gemm, []

    def spy(*args, drop=False, **kwargs):
        seen.append(kwargs.get("num_tokens"))
        if drop:
            kwargs.pop("num_tokens", None)
        return real(*args, **kwargs)

    def run(drop):
        monkeypatch.setattr(dk, "moe_gemm", lambda *a, **k: spy(*a, drop=drop, **k))
        return _call_cutlass(
            "mxfp4", x.xpu(), q1, q2, s1, s2, topk_w.xpu(), topk_ids.xpu()
        )

    hinted = run(False)
    assert seen == [num_tokens, num_tokens]
    assert torch.equal(hinted, run(True))


@pytest.mark.parametrize("act,gather", [(True, False), (False, True), (True, True)])
def test_fused_quant_opt_in_keeps_mxfp4_on_triton_producers(monkeypatch, act, gather):
    # set_moe_fused_quant(True) is a per-model choice of the Triton MXFP4
    # producers (sglang: DeepSeek-V4.1); the default-on SYCL path must not
    # override it. MXFP8 and FP8-block have no Triton producers and keep it.
    from sgl_kernel import deepklox_moe_act_quant as aq

    monkeypatch.setattr(aq, "_fused_act_quant", act)
    monkeypatch.setattr(aq, "_fused_gather_quant", gather)
    assert not moe_mod._deepklox_fusable("mxfp4", "silu", None, None)
    assert moe_mod._deepklox_fusable("mxfp8", "silu", None, None)
    assert moe_mod._deepklox_fusable("fp8_block", "silu", None, None)


def _spy_triton_producers(monkeypatch):
    """Count calls of the Triton MXFP4 producers the fused-quant tests target,
    so a test cannot pass by running some other path for both of its arms."""
    calls = {"gather": 0, "act": 0}
    for key, name in (
        ("gather", "gather_mxfp4_quant_deepklox"),
        ("act", "swiglu_mxfp4_quant_deepklox"),
    ):
        real = getattr(moe_mod, name)

        def spy(*args, _real=real, _key=key, **kwargs):
            calls[_key] += 1
            return _real(*args, **kwargs)

        monkeypatch.setattr(moe_mod, name, spy)
    return calls


@requires_xe3
@pytest.mark.parametrize("op", ["scatter", "act"])
@pytest.mark.parametrize("kind,width", [(0, 64), (2, 32), (2, 8)])
def test_fused_producers_reject_wrong_row_width(op, kind, width):
    # K = 32: MXFP8 rows are 32 bytes and MXFP4 rows 16. The kernels write at
    # that stride whatever out_q.size(1) is, and moe_gemm reads K from it.
    E, K, routes = 4, 32, 2
    ids = torch.zeros(routes, dtype=torch.int32, device="xpu")
    counts = torch.tensor([routes, 0, 0, 0], dtype=torch.int32, device="xpu")
    c_map = torch.arange(routes, dtype=torch.int32, device="xpu")
    offsets = torch.zeros(3 * E, dtype=torch.int32, device="xpu")
    layout = layout_mod.deepklox_a_scale_layout()
    surface = torch.empty(
        layout_mod.scale_a_max_elems(routes, E, K // 32, 1),
        dtype=torch.uint8,
        device="xpu",
    )
    out_q = torch.empty(routes, width, dtype=torch.uint8, device="xpu")
    align = layout.align_elems(1)
    with pytest.raises(RuntimeError, match="out_q must be"):
        if op == "scatter":
            x = torch.zeros(routes, K, dtype=torch.bfloat16, device="xpu")
            torch.ops.sgl_kernel.deepklox_scatter_quant.default(
                x,
                ids,
                c_map,
                counts,
                offsets,
                kind,
                layout.row_align,
                align,
                out_q,
                surface,
            )
        else:
            h = torch.zeros(routes, 2 * K, dtype=torch.bfloat16, device="xpu")
            torch.ops.sgl_kernel.deepklox_act_quant.default(
                h,
                ids,
                c_map,
                counts,
                kind,
                0.0,
                offsets,
                layout.row_align,
                align,
                out_q,
                surface,
            )


@requires_xe3
@pytest.mark.parametrize(
    "tokens,topk,E,drop",
    [
        (1, 1, 4, False),
        (54, 8, 128, False),
        (300, 4, 16, True),
        # From 49152 routes on, the tiled multi-work-group path.
        (6143, 8, 256, False),
        (6144, 8, 256, False),
        (8192, 8, 288, True),
        (16385, 10, 512, True),
    ],
)
@pytest.mark.parametrize("scale_bytes", [1, 4])
def test_moe_route_kernel(tokens, topk, E, drop, scale_bytes, a_layout):
    # deepklox_moe_route: counts, the experts' first rows and their blocks'
    # first entries in both GEMMs' surfaces, and a c_map that gives every
    # expert's routes exactly its rows, on both the one-work-group and the
    # tiled path.
    torch.manual_seed(0)
    ids = torch.topk(torch.rand(tokens, E), topk).indices.to(torch.int32)
    if drop:
        ids = torch.where(ids < E // 2, ids, -1)
    flat = ids.reshape(-1)
    counts, c_map = torch.empty(E, dtype=torch.int32), torch.empty(
        flat.numel(), dtype=torch.int32
    )
    offsets = torch.empty((3, E), dtype=torch.int32)
    scale_k1, scale_k2 = 56, 3
    row_align, base_align_bytes = a_layout
    align = max(1, base_align_bytes // scale_bytes)
    out = [t.xpu() for t in (counts, c_map, offsets)]
    torch.ops.sgl_kernel.deepklox_moe_route.default(
        flat.xpu(), scale_k1, scale_k2, row_align, align, *out
    )
    counts, c_map, offsets = (t.cpu() for t in out)

    ref = torch.bincount(flat[flat >= 0], minlength=E).to(torch.int32)
    assert torch.equal(counts, ref)
    padded = (ref + row_align - 1) // row_align * row_align
    assert torch.equal(offsets[0], torch.cumsum(ref, 0) - ref)
    for slot, scale_k in ((1, scale_k1), (2, scale_k2)):
        block = (padded * scale_k + align - 1) // align * align
        assert torch.equal(offsets[slot], (torch.cumsum(block, 0) - block).int())
    assert torch.equal(c_map[flat < 0], torch.full_like(c_map[flat < 0], -1))
    for e in range(E):
        rows = c_map[flat == e].sort().values
        start = int(offsets[0, e])
        assert torch.equal(
            rows, torch.arange(start, start + int(ref[e]), dtype=torch.int32)
        )


def _fused_ops_vs_unfused(quant, dtype, layout, swiglu_limit=None):
    """deepklox_moe_route + deepklox_scatter_quant / deepklox_act_quant against
    the unfused path (row scatter or SiLU, _deepklox_quantize_a,
    _deepklox_pack_a_scales) under `layout`; asserts both GEMMs' quantized rows
    and A-scale surfaces match byte for byte up to the last expert's block."""
    torch.manual_seed(0)
    tokens, topk, E, K, inter = 37, 4, 16, 256, 128
    kind = moe_mod._DEEPKLOX_FUSED_KINDS[quant]
    x = (torch.randn(tokens, K) * 0.5).to(dtype).xpu()
    ids = torch.topk(torch.rand(tokens, E), topk).indices.to(torch.int32)
    ids = torch.where(ids < E - 3, ids, -1).reshape(-1).contiguous().xpu()
    routes = ids.numel()
    layout_mod.set_deepklox_a_scale_layout(layout)
    try:
        scale_k1, scale_bytes = moe_mod._deepklox_scale_k_and_bytes(K, quant)
        scale_k2, _ = moe_mod._deepklox_scale_k_and_bytes(inter, quant)
        row_align, align = layout.row_align, layout.align_elems(scale_bytes)
        counts = torch.empty(E, dtype=torch.int32, device="xpu")
        c_map = torch.empty(routes, dtype=torch.int32, device="xpu")
        offsets = torch.empty((3, E), dtype=torch.int32, device="xpu")
        torch.ops.sgl_kernel.deepklox_moe_route.default(
            ids, scale_k1, scale_k2, row_align, align, counts, c_map, offsets
        )
        rows = int(counts.sum())
        keep = c_map >= 0
        token_of = torch.arange(routes, device="xpu") // topk
        h = (torch.randn(rows, 2 * inter) * 2).to(dtype).xpu()
        cases = []
        for slot, width in ((1, K), (2, inter)):
            a_q, surface = moe_mod._deepklox_fused_a(
                rows, width, quant, E, layout, "xpu"
            )
            if slot == 1:
                torch.ops.sgl_kernel.deepklox_scatter_quant.default(
                    x, ids, c_map, counts, offsets, kind, row_align, align, a_q, surface
                )
                src = torch.empty(rows, K, dtype=dtype, device="xpu")
                src[c_map[keep].long()] = x[token_of[keep]]
            else:
                torch.ops.sgl_kernel.deepklox_act_quant.default(
                    h,
                    ids,
                    c_map,
                    counts,
                    kind,
                    0.0 if swiglu_limit is None else swiglu_limit,
                    offsets,
                    row_align,
                    align,
                    a_q,
                    surface,
                )
                src = moe_mod._moe_unfused_activation(
                    h, "silu", None, None, swiglu_limit
                )
            ref_q, ref_scale = moe_mod._deepklox_quantize_a(src, quant)
            ref_surface = moe_mod._deepklox_pack_a_scales(ref_scale, counts)
            # The fused ops write every expert's block; the tail past the last
            # block is moe_gemm's to ignore.
            scale_k = scale_k1 if slot == 1 else scale_k2
            used = int(offsets[slot, -1]) + int(
                layout_mod.scale_a_block_elems(
                    int(counts[-1]), scale_k, scale_bytes, layout
                )
            )
            cases.append(
                (slot, a_q, ref_q, surface[:used], ref_surface.reshape(-1)[:used])
            )
    finally:
        layout_mod.set_deepklox_a_scale_layout(None)
    for slot, a_q, ref_q, surface, ref_surface in cases:
        assert torch.equal(a_q.view(torch.uint8), ref_q.view(torch.uint8)), slot
        assert torch.equal(_as_bytes(surface), _as_bytes(ref_surface)), slot


@requires_xe3
@pytest.mark.parametrize(
    "row_align,base_align_bytes,legacy",
    [(4, 64, False), (64, 1, True), (4, 128, False), (8, 96, False), (3, 1, False)],
)
@pytest.mark.parametrize("quant", ["mxfp8", "fp8_block", "mxfp4"])
def test_fused_ops_take_any_positive_layout(quant, row_align, base_align_bytes, legacy):
    # The fused producers pack whatever geometry the installed deepklox reports,
    # as deepklox_pack_a_scales does, so a larger XE3_SCALE_BASE_ALIGN_BYTES (or
    # any other positive layout) keeps the fused path instead of failing it.
    layout = layout_mod.DeepkloxAScaleLayout(row_align, base_align_bytes, legacy)
    _fused_ops_vs_unfused(quant, torch.bfloat16, layout)


@requires_xe3
@pytest.mark.parametrize("swiglu_limit", [None, 1.0])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("quant", ["mxfp8", "fp8_block", "mxfp4"])
def test_fused_ops_match_standalone_kernels(quant, dtype, swiglu_limit):
    # The producers take fp16 as well as bf16 (dispatch_moe_quant, and
    # moe_silu_mul's half arithmetic), but the wrappers only hand them bf16:
    # check both dtypes, plain and clamped SiLU, against the standalone
    # scatter / silu_and_mul(_clamp) + quantize + pack kernels directly.
    _fused_ops_vs_unfused(
        quant, dtype, layout_mod.deepklox_a_scale_layout(), swiglu_limit
    )


def _check_routing(ids, counts, c_map, offsets):
    """counts / offsets[0] / c_map are a valid routing of ids: per-expert counts,
    exclusive row starts, every local route a distinct row in its expert's
    range (rows within an expert come in atomic order) and -1 for the rest."""
    E = counts.numel()
    local = (ids >= 0) & (ids < E)
    ref = torch.bincount(ids[local].long(), minlength=E).to(torch.int32)
    assert torch.equal(counts, ref)
    assert torch.equal(offsets[0], (torch.cumsum(ref, 0) - ref).int())
    assert (c_map[~local] == -1).all()
    rows, e = c_map[local].long(), ids[local].long()
    assert torch.equal(rows.sort().values, torch.arange(int(ref.sum())))
    start = offsets[0].long()[e]
    assert ((rows >= start) & (rows < start + ref.long()[e])).all()


@requires_xe3
def test_moe_route_tiled_graph_replay():
    # From 49152 routes deepklox_moe_route zeroes the counts, takes a fresh
    # `next` workspace and runs count / scan / assign launches. Captured once,
    # every replay with new (and dropped) ids must rebuild all three outputs.
    tokens, topk, E = 6144, 8, 256
    assert tokens * topk >= 49152
    scale_k1, scale_k2 = 56, 3
    layout = layout_mod.deepklox_a_scale_layout()
    row_align, align = layout.row_align, layout.align_elems(1)

    def make_ids(seed, drop):
        g = torch.Generator().manual_seed(seed)
        ids = torch.topk(torch.rand(tokens, E, generator=g), topk).indices
        if drop:  # expert parallelism: other ranks' experts are -1
            ids = torch.where(ids < E // 2, ids, -1)
        return ids.to(torch.int32).reshape(-1).contiguous()

    static_ids = make_ids(0, False).xpu()
    counts = torch.empty(E, dtype=torch.int32, device="xpu")
    c_map = torch.empty(static_ids.numel(), dtype=torch.int32, device="xpu")
    offsets = torch.empty((3, E), dtype=torch.int32, device="xpu")

    def route():
        torch.ops.sgl_kernel.deepklox_moe_route.default(
            static_ids, scale_k1, scale_k2, row_align, align, counts, c_map, offsets
        )

    route()
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        route()
    for seed, drop in ((1, False), (2, True), (0, False), (3, True)):
        ids = make_ids(seed, drop)
        static_ids.copy_(ids.xpu())
        for t in (counts, c_map, offsets):
            t.fill_(-7)
        graph.replay()
        torch.xpu.synchronize()
        _check_routing(ids, counts.cpu(), c_map.cpu(), offsets.cpu())


@requires_xe3
@pytest.mark.parametrize("op", ["scatter", "act"])
@pytest.mark.parametrize("bad", ["surface", "offsets", "row_align"])
def test_fused_producers_reject_small_buffers(op, bad, a_layout):
    # Undersized surfaces or offsets would be written or read out of bounds,
    # and a non-positive layout has no geometry at all.
    E, K, routes = 4, 32, 1
    ids = torch.zeros(routes, dtype=torch.int32, device="xpu")
    counts = torch.tensor([1, 0, 0, 0], dtype=torch.int32, device="xpu")
    c_map = torch.zeros(routes, dtype=torch.int32, device="xpu")
    offsets = torch.zeros(
        3 * E if bad != "offsets" else 2 * E, dtype=torch.int32, device="xpu"
    )
    row_align, base_align_bytes = a_layout
    size = layout_mod.scale_a_max_elems(routes, E, K // 32, 1)
    surface = torch.empty(
        size if bad != "surface" else size - 1, dtype=torch.uint8, device="xpu"
    )
    out_q = torch.empty(routes, K, dtype=torch.uint8, device="xpu")
    rows_arg = row_align if bad != "row_align" else 0
    align_elems = max(1, base_align_bytes)
    with pytest.raises(RuntimeError, match=bad):
        if op == "scatter":
            x = torch.zeros(routes, K, dtype=torch.bfloat16, device="xpu")
            torch.ops.sgl_kernel.deepklox_scatter_quant.default(
                x, ids, c_map, counts, offsets, 0, rows_arg, align_elems, out_q, surface
            )
        else:
            h = torch.zeros(routes, 2 * K, dtype=torch.bfloat16, device="xpu")
            torch.ops.sgl_kernel.deepklox_act_quant.default(
                h,
                ids,
                c_map,
                counts,
                0,
                0.0,
                offsets,
                rows_arg,
                align_elems,
                out_q,
                surface,
            )


@pytest.mark.parametrize("limit", [0.0, -1.0, float("nan")])
def test_invalid_swiglu_limit_rejected(limit):
    # The fused kernels read <= 0 as "no clamp"; the entry points must reject it.
    with pytest.raises(ValueError, match="swiglu_limit must be positive"):
        moe_mod._validate_moe_activation("silu", None, None, limit)


def test_prepare_moe_b_scales_mn_major_layout():
    grid = torch.randint(0, 255, (3, 96, 8), dtype=torch.uint8)
    mn = moe_mod.prepare_moe_b_scales_mn_major(grid)
    assert torch.equal(mn, grid)
    assert mn.transpose(1, 2).is_contiguous()
    assert moe_mod._is_mn_major(mn) and not moe_mod._is_mn_major(grid)


@pytest.mark.parametrize("sglang_transposed", [False, True])
@pytest.mark.parametrize("kind", ["mxfp8", "mxfp4"])
def test_native_mn_major_b_scales(monkeypatch, kind, sglang_transposed):
    # Scales stored MN-major at load skip the native kernels' per-call
    # transpose, and must not change a bit of the output.
    if not _xe3p():
        pytest.skip("needs an Xe3P XPU")
    # run_deepklox_tests.sh runs this module with USE_DEEPKLOX=1, under which
    # the unpacked inputs below are rejected before either native GEMM runs.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: False)
    if kind == "mxfp4" and sglang_transposed:
        pytest.skip("cutlass_fused_experts_mxfp4 takes no transposed views")
    # An intermediate size of H / 4: at the module's 2 * I == H the wrapper
    # cannot tell sglang's transposed weights from natural ones.
    torch.manual_seed(0)
    quant, _ = _KINDS[kind]
    x = torch.randn(37, H, dtype=torch.bfloat16) * 0.5
    w1 = quant(torch.randn(8, H // 2, H) * 0.05)
    w2 = quant(torch.randn(8, H, H // 4) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(37, 8), -1), 2)
    topk_ids = topk_ids.to(torch.int32)
    q1, q2 = w1[0].xpu(), w2[0].xpu()
    if kind == "mxfp4":
        q1, q2 = q1.view(torch.uint8), q2.view(torch.uint8)
    s1, s2 = w1[1].xpu(), w2[1].xpu()
    view = (lambda t: t.transpose(1, 2)) if sglang_transposed else (lambda t: t)

    def run(a, b):
        return _call_cutlass(
            kind,
            x.xpu(),
            view(q1),
            view(q2),
            view(a),
            view(b),
            topk_w.xpu(),
            topk_ids.xpu(),
        )

    ref = run(s1, s2)
    got = run(*(moe_mod.prepare_moe_b_scales_mn_major(s) for s in (s1, s2)))
    assert torch.isfinite(ref).all()
    assert torch.equal(got, ref)


@pytest.mark.parametrize("kind", ["mxfp8", "mxfp4"])
def test_native_strided_b_scales(monkeypatch, kind):
    # Scales that are neither contiguous nor MN-major, as a tensor-parallel
    # slice along N gives, must read as their values: the native per-call
    # transpose used to read them as dense row-major.
    if not _xe3p():
        pytest.skip("needs an Xe3P XPU")
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: False)
    torch.manual_seed(0)
    quant, _ = _KINDS[kind]
    x = torch.randn(37, H, dtype=torch.bfloat16) * 0.5
    w1 = quant(torch.randn(8, H // 2, H) * 0.05)
    w2 = quant(torch.randn(8, H, H // 4) * 0.05)
    topk_w, topk_ids = torch.topk(torch.softmax(torch.randn(37, 8), -1), 2)
    topk_ids = topk_ids.to(torch.int32)
    q1, q2 = w1[0].xpu(), w2[0].xpu()
    if kind == "mxfp4":
        q1, q2 = q1.view(torch.uint8), q2.view(torch.uint8)
    s1, s2 = w1[1].xpu(), w2[1].xpu()

    def sliced(s):
        # s as the first N rows of an [E, 2N, K/32] grid.
        full = torch.cat(
            [s, torch.randint_like(s.view(torch.uint8), 100, 140).view(s.dtype)], 1
        )
        view = full[:, : s.shape[1]]
        assert not view.is_contiguous() and not moe_mod._is_mn_major(view)
        return view

    def run(a, b):
        return _call_cutlass(kind, x.xpu(), q1, q2, a, b, topk_w.xpu(), topk_ids.xpu())

    ref = run(s1, s2)
    assert torch.isfinite(ref).all()
    assert torch.equal(run(sliced(s1), sliced(s2)), ref)


_SITU_CASES = [k for k in _ACTIVATIONS if k.startswith("situ")]


def _bf16_round(x: torch.Tensor) -> torch.Tensor:
    # W4A16 and bf16 MoE keep activations in bf16: round, do not quantize.
    return x.to(torch.bfloat16).float()


def _assert_situ_sensitive(act, ref, x, w1, w2, topk_ids, topk_w, act_qdq):
    if act.startswith("situ_capped"):
        # The softcaps must bend, or a situ that ran as plain SiLU would pass too.
        silu_ref = _reference_moe_act(x, w1[2], w2[2], topk_ids, topk_w, act_qdq)
        assert _cosine(ref, silu_ref) < 0.95


@pytest.mark.skipif(
    not (torch.xpu.is_available() and (moe_mod.is_xe2_arch() or moe_mod.is_xe3_arch())),
    reason="needs an Xe2 or Xe3 XPU",
)
@pytest.mark.parametrize("act", _SITU_CASES)
# The native W4A16 path needs a multiple of 8 experts.
@pytest.mark.parametrize("num_tokens,topk,E", [(1, 1, 8), (37, 2, 8)])
def test_fused_experts_situ_w4a16(monkeypatch, act, num_tokens, topk, E):
    # fused_experts(use_mxfp4_w4a16=True, activation="situ") off deepklox. On Xe3 the
    # situ ActType (5) is remapped to a compiled id for the unfused Xe35 W4A16 GEMMs,
    # and situ_and_mul runs between them; on Xe2 the W4A16 GEMMs take no activation.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: False)
    opts = _ACTIVATIONS[act]
    x, w1, w2, topk_w, topk_ids, _ = _inputs("mxfp4", num_tokens, topk, E)
    out = moe_mod.fused_experts(
        x.xpu(),
        w1[0].xpu(),
        w2[0].xpu(),
        topk_w.xpu(),
        topk_ids.xpu(),
        use_mxfp4_w4a16=True,
        w1_scale=w1[1].xpu(),
        w2_scale=w2[1].xpu(),
        **opts,
    )
    ref = _reference_moe_act(x, w1[2], w2[2], topk_ids, topk_w, _bf16_round, **opts)
    _assert_situ_sensitive(act, ref, x, w1, w2, topk_ids, topk_w, _bf16_round)
    assert _cosine(out.cpu(), ref) > 0.99


@requires_deepklox
@pytest.mark.parametrize("act", _SITU_CASES)
@pytest.mark.parametrize("num_tokens,topk,E", [(1, 1, 4), (37, 2, 8)])
def test_fused_experts_situ_deepklox_bf16(monkeypatch, act, num_tokens, topk, E):
    # bf16 weights run on deepklox inside fused_experts, situ between its GEMMs.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    opts = _ACTIVATIONS[act]
    x, w1, w2, topk_w, topk_ids, act_qdq = _inputs("bf16", num_tokens, topk, E)
    q1, q2, s1, s2 = _packed_inputs(w1, w2)
    out = moe_mod.fused_experts(
        x.xpu(), q1, q2, topk_w.xpu(), topk_ids.xpu(), w1_scale=s1, w2_scale=s2, **opts
    )
    ref = _reference_moe_act(x, w1[2], w2[2], topk_ids, topk_w, act_qdq, **opts)
    _assert_situ_sensitive(act, ref, x, w1, w2, topk_ids, topk_w, act_qdq)
    assert _cosine(out.cpu(), ref) > 0.99


def _as_bytes(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8) if t.element_size() == 1 else t


@requires_xe3
@pytest.mark.parametrize(
    "counts",
    [
        [0] * 8,
        [1] * 8,
        [32] * 8,
        [64] + [1] * 7,
        [63, 64, 65, 0, 1, 0, 0, 0],
        [9, 11, 7, 9, 12, 10, 10, 6],
        [40, 0, 3, 0, 70, 0, 0, 0],
        [16] * 64,
        [0] * 120 + [100] * 8,
        # Decode at 128 experts, where most work-groups find no rows.
        [8] * 54 + [0] * 74,
        [0] * 96 + [3] * 16 + [2] * 16,
    ],
)
@pytest.mark.parametrize("kind", ["fp8_block", "mxfp8", "mxfp4", "fp8_tensor"])
def test_pack_kernel_matches_reference(kind, counts, a_layout):
    # The XPU packer kernel against the CPU packer, which the tests above pin
    # to deepklox's own; torch-op packing gave wrong surfaces this large on CRI.
    torch.manual_seed(0)
    rows = sum(counts)
    m_counts = torch.tensor(counts, dtype=torch.int32)
    if kind == "fp8_block":
        a_scale = torch.rand(rows, 16) + 0.5
    else:
        shape = (rows,) if kind == "fp8_tensor" else (rows, 64)
        a_scale = torch.randint(1, 255, shape, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
    ref = moe_mod._deepklox_pack_a_scales(a_scale, m_counts)
    got = moe_mod._deepklox_pack_a_scales(a_scale.xpu(), m_counts.xpu()).cpu()
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert torch.equal(_as_bytes(got), _as_bytes(ref))


@requires_xe3
@pytest.mark.parametrize("row_align,base_align_bytes", [(4, 128), (8, 96), (3, 1)])
@pytest.mark.parametrize("kind", ["fp8_block", "mxfp8"])
def test_pack_kernel_takes_any_positive_layout(kind, row_align, base_align_bytes):
    # deepklox_pack_a_scales packs the geometry the installed deepklox reports,
    # e.g. a larger XE3_SCALE_BASE_ALIGN_BYTES, not only powers of two up to 64.
    torch.manual_seed(0)
    counts = [3, 0, 70, 5, 1, 0, 9, 12]
    m_counts = torch.tensor(counts, dtype=torch.int32)
    if kind == "fp8_block":
        a_scale = torch.rand(sum(counts), 16) + 0.5
    else:
        a_scale = torch.randint(1, 255, (sum(counts), 64), dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
    layout_mod.set_deepklox_a_scale_layout(
        layout_mod.DeepkloxAScaleLayout(row_align, base_align_bytes, False)
    )
    try:
        ref = moe_mod._deepklox_pack_a_scales(a_scale, m_counts)
        got = moe_mod._deepklox_pack_a_scales(a_scale.xpu(), m_counts.xpu()).cpu()
    finally:
        layout_mod.set_deepklox_a_scale_layout(None)
    assert torch.equal(_as_bytes(got), _as_bytes(ref))


@requires_xe3
@pytest.mark.parametrize("rows,k", [(1, 768), (74, 2048), (256, 7168)])
def test_quant_fp8_per_token_kernel(rows, k):
    torch.manual_seed(0)
    x = torch.randn(rows, k) * 3.0
    x[0] = 0.0
    x = x.to(torch.bfloat16)
    ref_q, ref_s = moe_mod._per_token_quant_fp8_e8m0(x)
    q, s = moe_mod._per_token_quant_fp8_e8m0(x.xpu())
    assert torch.equal(q.cpu().view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(s.cpu().view(torch.uint8), ref_s.view(torch.uint8))


# ---------------------------------------------------------------------------
# GLM-like MoE shape at scale: 288 experts, top-8. Opt-in (SGL_MOE_LARGE_TESTS=1):
# the weights alone are ~7 GB. Weights are generated already quantized and the
# reference dequantizes one expert at a time, all on the device, with plain
# arithmetic only: x[idx] with a large idx loses the device on CRI.
# ---------------------------------------------------------------------------

_GLM_EXPERTS, _GLM_TOPK = 288, 8
_GLM_HIDDEN = int(os.environ.get("SGL_MOE_GLM_HIDDEN", "4096"))

requires_large = pytest.mark.skipif(
    os.environ.get("SGL_MOE_LARGE_TESTS") != "1",
    reason="large MoE shape; set SGL_MOE_LARGE_TESTS=1",
)


def _e8m0_bytes(shape, lo, hi, dev):
    return torch.randint(lo, hi, shape, dtype=torch.uint8, device=dev)


def _fp4_values(packed: torch.Tensor) -> torch.Tensor:
    """[..., K/2] uint8 e2m1 pairs -> [..., K] fp32, low nibble first."""
    nib = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2).to(torch.int32)
    sign = 1.0 - 2.0 * (nib >> 3).float()
    exp, man = ((nib >> 1) & 3).float(), (nib & 1).float()
    mag = torch.where(exp == 0, man * 0.5, torch.exp2(exp - 1) * (1.0 + man * 0.5))
    return sign * mag


def _glm_weights(kind, E, N, K, dev):
    """Quantized [E, N, K] weights, their scale grid, and a per-expert dequantizer."""
    if kind == "bf16":
        w = (torch.randn(E, N, K, device=dev) * 0.02).to(torch.bfloat16)
        return w, None, lambda e: w[e].float()
    if kind == "mxfp4":
        w = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
        s = _e8m0_bytes((E, N, K // 32), 120, 124, dev)
        deq = lambda e: _fp4_values(w[e]) * torch.exp2(  # noqa: E731
            s[e].float() - 127
        ).repeat_interleave(32, dim=-1)
        return w, s, deq
    w = (torch.randn(E, N, K, device=dev) * 2.0).to(torch.float8_e4m3fn)
    if kind == "mxfp8":
        s = _e8m0_bytes((E, N, K // 32), 118, 122, dev)
        deq = lambda e: w[e].float() * torch.exp2(  # noqa: E731
            s[e].float() - 127
        ).repeat_interleave(32, dim=-1)
        return w, s, deq
    s = torch.rand(E, N // 128, K // 128, device=dev) * 0.01 + 0.005
    deq = lambda e: w[e].float() * s[e].repeat_interleave(
        128, 0
    ).repeat_interleave(  # noqa: E731
        128, 1
    )
    return w, s, deq


_GLM_LIMIT = 10.0  # GLM-5.3-Flash swiglu_limit


def _swiglu_clamped(h: torch.Tensor, limit) -> torch.Tensor:
    """GLM-5.3-Flash's activation on the bf16 GEMM1 output (sglang
    swiglu_clamped): gate upper-clamped, up clamped to [-limit, limit], both in
    bf16 as silu_and_mul_clamp does, then silu(gate) * up in fp32."""
    gate, up = h.to(torch.bfloat16).chunk(2, dim=-1)
    if limit is not None:
        lim = torch.tensor(limit, dtype=torch.bfloat16).item()
        gate, up = gate.clamp(max=lim), up.clamp(min=-lim, max=lim)
    return F.silu(gate.float()) * up.float()


# --- GLM-5.3-Flash per-rank shapes -------------------------------------------
_GLM_RSF = 2.5  # routed_scaling_factor
_GLM_TP_WIDTH = {"tp4": 512, "tp2": 1024, "tp1": 2048}  # I / TP


# --- PyTorch references with the kernels' rounding ---------------------------
def _ref_quant_8bit(x: torch.Tensor, group: int, ue8m0: bool):
    """sgl_per_token_group_quant_8bit: absmax over each group (at least 1e-10),
    y_s = absmax / 448, with UE8M0 y_s = 2^ceil(log2 y_s); q = clamp(x / y_s)
    computed as x * (1 / y_s), as the kernel does. Returns (q fp8, scales)."""
    g = x.float().unflatten(-1, (-1, group))
    y_s = g.abs().amax(-1).clamp_min(1e-10) / 448.0
    if ue8m0:
        exp = torch.ceil(torch.log2(y_s.clamp_min(1e-10)))
        y_s = torch.exp2(exp)
        scale = (exp + 127).to(torch.uint8)
    else:
        scale = y_s
    q = (g * (1.0 / y_s).unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.flatten(-2), scale


def _ref_quant_mxfp4(x: torch.Tensor):
    """sgl_per_token_group_quant_fp4: exp = floor(log2 absmax) - 2 (OCP MX),
    clamped to [-127, 127]; E2M1 round-ties-to-even, saturating at 6.
    Returns (decoded fp32 values, E8M0 bytes) so it compares by value."""
    g = x.float().unflatten(-1, (-1, 32))
    absmax = g.abs().amax(-1).clamp_min(1e-10)
    _, e = torch.frexp(absmax)
    exp = (e - 1 - 2).clamp(-127, 127)
    v = (g * torch.exp2(-exp.float()).unsqueeze(-1)).abs()
    edges = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device)
    strict = torch.tensor([1, 0, 1, 0, 1, 0, 1], dtype=torch.bool, device=x.device)
    idx = torch.where(strict, v.unsqueeze(-1) > edges, v.unsqueeze(-1) >= edges).sum(-1)
    mag = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)[idx]
    vals = torch.where(g < 0, -mag, mag) * torch.exp2(exp.float()).unsqueeze(-1)
    return vals.flatten(-2), (exp + 127).to(torch.uint8)


def _check_quant(kind, x, q, s):
    """q, s from the kernel against the reference for kind, at the same rounding.
    Scales must match exactly; values must match wherever the scale does (fp32
    log2 at a power-of-two boundary is the only allowed difference, <= 0.1 %)."""
    if kind == "mxfp4":
        ref_v, ref_s = _ref_quant_mxfp4(x)
        got_v = _fp4_values(q.view(torch.uint8)) * torch.exp2(
            s.view(torch.uint8).float() - 127
        ).repeat_interleave(32, -1)
        got_s, groups = s.view(torch.uint8), 32
    else:
        group, ue8m0 = (32, True) if kind == "mxfp8" else (128, False)
        ref_q, ref_s = _ref_quant_8bit(x, group, ue8m0)
        got_s = s.view(torch.uint8) if ue8m0 else s
        deq = lambda qq, ss: qq.float() * (  # noqa: E731
            torch.exp2(ss.float() - 127) if ue8m0 else ss
        ).repeat_interleave(group, -1)
        ref_v, got_v, groups = deq(ref_q, ref_s), deq(q, got_s), group
    same_scale = got_s == ref_s
    assert (
        same_scale.float().mean() >= 0.999
    ), f"{kind}: scales differ in {(~same_scale).sum()} groups"
    row_ok = same_scale.repeat_interleave(groups, -1)
    assert torch.equal(
        got_v[row_ok], ref_v[row_ok]
    ), f"{kind}: values differ at matching scales"
    assert torch.isfinite(got_v).all()


# --- A: activation kernels (clamped SwiGLU, then GEMM2's input quant) --------
def _gemm1_output(rows, width, case, dev):
    """[rows, 2 * width] bf16 GEMM1 output ([gate | up]) for a value case."""
    torch.manual_seed(0)
    h = torch.randn(rows, 2 * width, device=dev)
    if case == "inside":
        h = h * 3.0  # |h| < 10 except a ~0.1 % tail, clamped to 9.9 below
        h = h.clamp(-9.9, 9.9)
    elif case in ("gate_over", "up_over"):
        h = h * 9.0  # 10-30 % of |h| past 10 (P(|z| > 1.11) ~ 27 %)
    elif case == "at_limit":
        h = torch.where(torch.rand_like(h) < 0.5, 10.0, -10.0) * torch.ones_like(h)
    elif case == "zero_rows":
        h = h * 9.0
        h[::2] = 0.0
    if case == "gate_over":
        h[:, width:] = h[:, width:].clamp(-9.9, 9.9)  # only gate exceeds
    if case == "up_over":
        h[:, :width] = h[:, :width].clamp(max=9.9)  # only up exceeds, both signs
    return h.to(torch.bfloat16)


_ACT_CASES = ["inside", "gate_over", "up_over", "at_limit", "zero_rows"]


@requires_xe3
@requires_large
@pytest.mark.parametrize("out", ["bf16", "mxfp8", "mxfp4", "fp8_block"])
@pytest.mark.parametrize("case", _ACT_CASES)
@pytest.mark.parametrize("rows", [1, 8, 31, 2048, 65536])
@pytest.mark.parametrize("tp", ["tp4", "tp2", "tp1"])
def test_glm_activation(tp, rows, case, out):
    # Spec A: GEMM1-output-shaped input through the clamped SwiGLU and GEMM2's
    # input quantization, against swiglu_clamped + the same quantization.
    width = _GLM_TP_WIDTH[tp]
    h = _gemm1_output(rows, width, case, "xpu")
    act = moe_mod._moe_unfused_activation(h, "silu", None, None, _GLM_LIMIT)
    ref = _swiglu_clamped(h, _GLM_LIMIT).to(torch.bfloat16)
    if case != "inside":
        gate, up = h.float().chunk(2, -1)
        frac = ((gate > _GLM_LIMIT) | (up.abs() > _GLM_LIMIT)).float().mean().item()
        assert case in ("zero_rows", "at_limit") or 0.05 < frac < 0.4, frac
    # silu(gate) * up in fp32, one rounding to bf16 on each side.
    assert torch.allclose(act.float(), ref.float(), rtol=2**-7, atol=1e-6)
    if case == "zero_rows":
        assert not act[::2].any()
    if out != "bf16":
        q, s = moe_mod._deepklox_quantize_a(act, out)
        _check_quant(out, act, q, s)
        if case == "zero_rows":  # finite scales (checked above), all-zero values
            assert not q.view(torch.uint8)[::2].any()
    # swiglu_limit=None is today's plain SiLU, bit for bit.
    plain = moe_mod._moe_unfused_activation(h, "silu", None, None, None)
    ref_plain = torch.empty_like(plain)
    torch.ops.sgl_kernel.silu_and_mul(ref_plain, h)
    assert torch.equal(plain, ref_plain)


# --- B: GEMM1 input quantization, grouped by expert --------------------------
def _glm_counts(routing, tokens):
    """Per-expert row counts for tokens x top-8 routed rows over 288 experts."""
    E, topk, rows = _GLM_EXPERTS, _GLM_TOPK, tokens * _GLM_TOPK
    g = torch.Generator().manual_seed(1)
    if routing == "uniform":
        ids = torch.rand(tokens, E, generator=g).topk(topk, -1).indices
        return torch.bincount(ids.flatten(), minlength=E).to(torch.int32)
    counts = torch.zeros(E, dtype=torch.int64)
    if routing == "skewed":  # half the rows to 8 experts, the rest uniform
        hot = rows // 2
        counts[:8] += hot // 8
        counts[:8][: hot % 8] += 1
        rest = torch.randint(0, E, (rows - hot,), generator=g)
        counts += torch.bincount(rest, minlength=E)
    elif routing == "one_expert":
        counts[7] = rows
    else:  # "sparse": 16 experts get every row, 272 get none
        sel = torch.randperm(E, generator=g)[:16]
        counts[sel] = torch.bincount(
            torch.randint(0, 16, (rows,), generator=g), minlength=16
        )
    return counts.to(torch.int32)


@requires_deepklox
@requires_large
@pytest.mark.parametrize("kind", ["mxfp8", "mxfp4", "fp8_block"])
@pytest.mark.parametrize("routing", ["uniform", "skewed", "one_expert", "sparse"])
@pytest.mark.parametrize("tokens", [1, 64, 256, 8192])
def test_glm_gemm1_input_quant(monkeypatch, tokens, routing, kind):
    # Spec B: [8 M, 4096] bf16 rows grouped by expert, quantized and packed as
    # GEMM1's A operand: values and scales against the reference, the surface
    # byte for byte against deepklox's packer, and moe_gemm reading it.
    import deepklox
    from deepklox.moe_scales import pack_moe_scales_xe3

    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    dev, H, E, N = "xpu", _GLM_HIDDEN, _GLM_EXPERTS, 256
    counts = _glm_counts(routing, tokens)
    rows = int(counts.sum())
    torch.manual_seed(2)
    a = (torch.randn(rows, H, device=dev) * 2.0).to(torch.bfloat16)
    a_q, a_s = moe_mod._deepklox_quantize_a(a, kind)
    _check_quant(kind, a, a_q, a_s)

    surface = moe_mod._deepklox_pack_a_scales(a_s, counts.to(dev))
    group = 128 if kind == "fp8_block" else 32
    w, w_s, deq_w = _glm_weights(kind, E, N, H, dev)
    w_s_host = (
        w_s.cpu() if kind == "fp8_block" else w_s.cpu().view(torch.float8_e8m0fnu)
    )
    host, _ = pack_moe_scales_xe3(
        a_s.cpu(),
        w_s_host,
        counts,
        N,
        H,
        E,
        False,
        group_k=group,
        group_n=128 if kind == "fp8_block" else 1,
    )
    as_bytes = lambda t: (
        t.reshape(-1).view(torch.uint8) if t.element_size() == 1 else t.reshape(-1)
    )  # noqa: E731
    got = as_bytes(surface).cpu()
    assert torch.equal(got[: host.numel()], as_bytes(host))
    assert not got[host.numel() :].any()

    # moe_gemm reads the surface: its output against the dequantized operands.
    b = moe_mod.prepack_moe_weights_xe3(w)
    b_s = moe_mod.prepack_moe_weight_scales_xe3(w_s)
    out = torch.empty(rows, N, dtype=torch.bfloat16, device=dev)
    deepklox.moe_gemm(
        a_q,
        b.view(torch.uint8) if kind == "mxfp4" else b,
        a_scale=surface,
        b_scale=b_s if kind == "fp8_block" else b_s.view(torch.float8_e8m0fnu),
        m_counts=counts.to(dev),
        out=out,
    )
    if kind == "mxfp4":
        a_deq = _fp4_values(a_q.view(torch.uint8)) * torch.exp2(
            a_s.view(torch.uint8).float() - 127
        ).repeat_interleave(32, -1)
    elif kind == "mxfp8":
        a_deq = a_q.float() * torch.exp2(
            a_s.view(torch.uint8).float() - 127
        ).repeat_interleave(32, -1)
    else:
        a_deq = a_q.float() * a_s.repeat_interleave(128, -1)
    start = 0
    for e, c in enumerate(counts.tolist()):
        if c:
            ref = a_deq[start : start + c] @ deq_w(e).T
            assert _cosine(out[start : start + c].float(), ref) > 0.999, f"expert {e}"
        start += c


# --- C: one routed-expert MoE layer end to end -------------------------------
_glm_weight_cache = {}


def _glm_layer_weights(kind, n, H, dev):
    """GLM-sized weights for (kind, n), one set cached at a time (several GB)."""
    key = (kind, n, H)
    if key not in _glm_weight_cache:
        _glm_weight_cache.clear()
        torch.xpu.empty_cache()
        torch.manual_seed(0)
        w1, s1, deq1 = _glm_weights(kind, _GLM_EXPERTS, 2 * n, H, dev)
        w2, s2, deq2 = _glm_weights(kind, _GLM_EXPERTS, H, n, dev)
        q1, q2 = moe_mod.prepack_moe_weights_xe3(w1), moe_mod.prepack_moe_weights_xe3(
            w2
        )
        p1, p2 = (
            None if sc is None else moe_mod.prepack_moe_weight_scales_xe3(sc)
            for sc in (s1, s2)
        )
        _glm_weight_cache[key] = (q1, q2, p1, p2, deq1, deq2)
    return _glm_weight_cache[key]


def _run_glm_layer(
    kind,
    tokens,
    n,
    hidden,
    swiglu_limit,
    target_std=None,
    routing="uniform",
    routed_scaling_factor=None,
):
    """One routed-expert MoE layer (288 experts, top-8) through fused_experts on
    deepklox, against a reference with unquantized activations, the clamp on
    the bf16 GEMM1 output, and the routed scaling. With target_std the input
    is scaled so GEMM1's outputs have about that std. Returns the share of
    gate > limit, up > limit and up < -limit."""
    dev, E, topk, H = "xpu", _GLM_EXPERTS, _GLM_TOPK, hidden
    q1, q2, p1, p2, deq1, deq2 = _glm_layer_weights(kind, n, H, dev)
    g = torch.Generator().manual_seed(3)
    x = torch.randn(tokens, H, generator=g)
    if target_std is not None:
        probe = x[:64].to(dev) @ deq1(0).T
        x = x * (target_std / probe.std().item())
    x = x.to(torch.bfloat16)
    logits = torch.randn(tokens, E, generator=g)
    if routing == "skewed":  # half the tokens prefer 8 experts
        logits[: tokens // 2 + tokens % 2, :8] += 8.0
    scores = torch.sigmoid(logits)
    topk_w, topk_ids = torch.topk(scores, topk)
    topk_w = topk_w / topk_w.sum(-1, keepdim=True)  # norm_topk_prob
    topk_ids = topk_ids.to(torch.int32)
    flags = {"mxfp4": dict(use_mxfp4_w4a16=True), "bf16": {}}.get(
        kind, dict(use_fp8_w8a8=True)
    )
    out = (
        moe_mod.fused_experts(
            x.to(dev),
            q1,
            q2,
            topk_w.to(dev),
            topk_ids.to(dev),
            w1_scale=p1,
            w2_scale=p2,
            swiglu_limit=swiglu_limit,
            routed_scaling_factor=routed_scaling_factor,
            **flags,
        )
        .float()
        .cpu()
    )

    pairs = topk_ids.flatten().to(torch.int64)
    order = torch.argsort(pairs, stable=True)
    counts = torch.bincount(pairs, minlength=E).tolist()
    token_of = order // topk
    x_rows = x.to(dev).float().index_select(0, token_of.to(dev))
    contrib = torch.empty(x_rows.shape[0], H, dtype=torch.float32, device=dev)
    beyond = torch.zeros(3)
    start = 0
    for e, c in enumerate(counts):
        if c:
            h = x_rows[start : start + c] @ deq1(e).T
            if swiglu_limit is not None:
                gate, up = h.chunk(2, dim=-1)
                beyond += (
                    torch.stack(
                        [
                            (gate > swiglu_limit).sum(),
                            (up > swiglu_limit).sum(),
                            (up < -swiglu_limit).sum(),
                        ]
                    )
                    .float()
                    .cpu()
                )
            contrib[start : start + c] = _swiglu_clamped(h, swiglu_limit) @ deq2(e).T
        start += c
    weights = topk_w.flatten()[order].unsqueeze(1)
    ref = torch.zeros(tokens, H).index_add_(0, token_of, contrib.cpu() * weights)
    if routed_scaling_factor is not None:
        ref = ref * routed_scaling_factor
    assert torch.isfinite(out).all()
    assert _cosine(out, ref) > (0.95 if kind == "mxfp4" else 0.99)
    return beyond / (x_rows.shape[0] * n)


def _glm_layer_cases():
    # (kind, tp, tokens, routing), weight sets outermost so each is built once.
    cases = []
    for kind in ("mxfp8", "mxfp4", "fp8_block"):
        for tp in ("tp4", "tp2"):
            for tokens in (1, 64, 256, 8192):
                for routing in ("uniform", "skewed"):
                    cases.append((kind, tp, tokens, routing))
    cases += [("mxfp8", "tp1", t, "uniform") for t in (64, 8192)]
    cases += [
        ("bf16", "tp4", t, "uniform") for t in (64, 8192)
    ]  # MXFP4 recipe's MTP layer
    return cases


@requires_deepklox
@requires_large
@pytest.mark.parametrize("kind,tp,tokens,routing", _glm_layer_cases())
def test_glm_moe_layer(monkeypatch, kind, tp, tokens, routing):
    # Spec C: one GLM-5.3-Flash routed-expert layer per rank, clamp firing,
    # top-8 weights normalized and scaled by 2.5.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    beyond = _run_glm_layer(
        kind,
        tokens,
        _GLM_TP_WIDTH[tp],
        _GLM_HIDDEN,
        _GLM_LIMIT,
        1.5 * _GLM_LIMIT,
        routing,
        _GLM_RSF,
    )
    assert (beyond > 0.05).all(), f"clamp barely fires: {beyond.tolist()}"


@requires_deepklox
@requires_large
def test_glm_moe_layer_no_clamp(monkeypatch):
    # swiglu_limit=None through the same layer: plain SiLU, unclamped reference.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    _run_glm_layer(
        "mxfp8",
        64,
        _GLM_TP_WIDTH["tp4"],
        _GLM_HIDDEN,
        None,
        routed_scaling_factor=_GLM_RSF,
    )


@requires_deepklox
@pytest.mark.parametrize("tokens", [1, 37, 512])
def test_fused_experts_288_experts_fp8_block_clamped(monkeypatch, tokens):
    # The official GLM-5.3-Flash checkpoint's format (128x128-block FP8) at its
    # expert count, top-k and clamp; small enough for the default device run.
    monkeypatch.setattr(moe_mod, "use_deepklox_api", lambda: True)
    beyond = _run_glm_layer("fp8_block", tokens, 256, 512, _GLM_LIMIT, 1.5 * _GLM_LIMIT)
    assert (beyond > 0.05).all(), f"clamp barely fires: {beyond.tolist()}"


@pytest.mark.parametrize("kind", ["fp8_block", "mxfp8", "mxfp4"])
def test_cutlass_wrappers_default_is_plain_silu(backend, kind):
    # Callers that pass no activation keep today's numerics: bit-identical to
    # an explicit plain SiLU without a clamp, on both backends.
    x, w1, w2, topk_w, topk_ids, _ = _inputs(kind, 37, 2, 8)
    if backend == "deepklox":
        q1, q2, s1, s2 = _packed_inputs(w1, w2)
    else:
        q1, q2, s1, s2 = w1[0].xpu(), w2[0].xpu(), w1[1].xpu(), w2[1].xpu()
        if kind == "mxfp4":
            q1, q2 = q1.view(torch.uint8), q2.view(torch.uint8)
    args = (kind, x.xpu(), q1, q2, s1, s2, topk_w.xpu(), topk_ids.xpu())
    default = _call_cutlass(*args)
    explicit = _call_cutlass(
        *args, activation="silu", swiglu_limit=None, routed_scaling_factor=None
    )
    assert torch.equal(default, explicit)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
