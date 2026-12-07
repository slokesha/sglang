"""Numerics of sageattn_v3, sageattn_v3_hybrid and sageattn (V2 MXFP8) on Xe3P."""

import math
import sys

import pytest
import torch
import torch.nn.functional as F
from sgl_kernel import is_xe3_arch, sageattn, sageattn_v3, sageattn_v3_hybrid

# XPU-only suite: tests/utils.get_device() would pick CUDA first on a mixed host.
device = torch.device("xpu")

# Measured on Gaussian inputs over seeds and shapes with deepklox ef782c4
# (MXFP4-bound, hmt or not): cosine ~0.966 pure / ~0.986 hybrid;
# ||out - ref|| / ||ref|| ~0.26 / ~0.17; ||out|| / ||ref|| 1.022-1.028 /
# 0.986-0.991. Cosine is blind to a rescaled output, so the last two bound the
# magnitude (a 2x output has rel L2 1.0). V2 MXFP8 (V smoothing, rh128 rotation or
# none), measured with deepklox 8c831da on seed 0 over SHAPES: cosine ~0.998,
# rel L2 0.058-0.069, norm ratio 1.000-1.001.
MIN_COSINE = {"pure": 0.95, "hybrid": 0.975, "mxfp8": 0.99}
MAX_REL_L2 = {"pure": 0.30, "hybrid": 0.20, "mxfp8": 0.10}
NORM_RATIO = {"pure": (0.98, 1.07), "hybrid": (0.95, 1.02), "mxfp8": (0.97, 1.03)}
# The aggregates above cannot see a few bad rows: zeroing the last 4 of 4100 query
# rows gives cosine 0.997, rel L2 0.078. So also bound the worst (token, head) row,
# ||out - ref|| / ||ref|| over head_dim; a zeroed or doubled row scores 1.0. Max over
# SHAPES, seeds 0-4 (both V2 rotations), deepklox 3768415f: 0.69 pure, 0.52 hybrid,
# 0.160 mxfp8 (whole-tensor ~0.06, e4m3's 2^-4 relative step); reference rows have
# min/mean norm >= 0.65, so the ratio is well conditioned.
MAX_ROW_REL_L2 = {"pure": 0.85, "hybrid": 0.65, "mxfp8": 0.25}
# (max, mean) |lse - reference| in log2; measured max ~0.30 pure, ~0.17 hybrid.
# V2 MXFP8 (deepklox 6af0539, test shape, seed 0): max 0.93, mean 0.116. Its LSE is
# looser than V3's although its output is closer; the max is on the last, partial
# query tile (rows 992-999; 0.53 elsewhere). A log2/ln mix-up would give ~4.
MAX_LSE_ERROR = {"pure": (0.4, 0.15), "hybrid": (0.25, 0.08), "mxfp8": (1.2, 0.15)}


def _deepklox_installed() -> bool:
    try:
        import deepklox  # noqa: F401
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not (torch.xpu.is_available() and is_xe3_arch() and _deepklox_installed()),
    reason="needs an Xe3P device and the deepklox package",
)

# (seq_q, seq_kv, heads, head_dim)
SHAPES = [
    (1024, 1024, 8, 128),
    (1000, 1000, 4, 128),
    (777, 1300, 4, 128),
    (4096, 4096, 40, 128),
]


def _qkv(seq_q, seq_kv, heads, head_dim):
    torch.manual_seed(0)
    q = torch.randn(1, seq_q, heads, head_dim, dtype=torch.bfloat16, device=device)
    k = torch.randn(1, seq_kv, heads, head_dim, dtype=torch.bfloat16, device=device)
    v = torch.randn(1, seq_kv, heads, head_dim, dtype=torch.bfloat16, device=device)
    return q, k, v


def _reference(q, k, v, valid_kv_len=None):
    q, k, v = (t.float().transpose(1, 2) for t in (q, k, v))
    mask = None
    if valid_kv_len is not None:
        mask = torch.arange(k.shape[2], device=k.device) < valid_kv_len
        mask = mask[None, None, None, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2)


def _cosine(out, ref):
    return F.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()


def _check(out, ref, q, kind):
    assert out.dtype == torch.bfloat16 and out.shape == q.shape
    assert torch.isfinite(out).all()
    out = out.float()
    cosine = _cosine(out, ref)
    rel_l2 = ((out - ref).norm() / ref.norm()).item()
    norm_ratio = (out.norm() / ref.norm()).item()
    low, high = NORM_RATIO[kind]
    assert cosine >= MIN_COSINE[kind], cosine
    assert rel_l2 <= MAX_REL_L2[kind], rel_l2
    assert low <= norm_ratio <= high, norm_ratio
    row_rel_l2 = ((out - ref).norm(dim=-1) / ref.norm(dim=-1)).max().item()
    assert row_rel_l2 <= MAX_ROW_REL_L2[kind], row_rel_l2


@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("hmt", [False, True])
def test_sageattn_v3(shape, layout, hmt):
    q, k, v = _qkv(*shape)
    ref = _reference(q, k, v)
    if layout == "HND":
        out = sageattn_v3(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), "HND", hmt=hmt
        ).transpose(1, 2)
    else:
        out = sageattn_v3(q, k, v, hmt=hmt)
    _check(out, ref, q, "pure")


@pytest.mark.parametrize("shape", SHAPES + [(1000, 1000, 4, 256)], ids=str)
@pytest.mark.parametrize("hmt", [False, True])
def test_sageattn_v3_hybrid(shape, hmt):
    if hmt and shape[3] != 128:
        pytest.skip("the Hadamard rotation needs head_dim 128")
    q, k, v = _qkv(*shape)
    _check(sageattn_v3_hybrid(q, k, v, hmt=hmt), _reference(q, k, v), q, "hybrid")


@pytest.mark.parametrize("shape", SHAPES[:3], ids=str)
def test_sageattn_v3_hybrid_valid_kv_len(shape):
    q, k, v = _qkv(*shape)
    valid = shape[1] * 3 // 4
    out = sageattn_v3_hybrid(q, k, v, valid_kv_len=valid)
    masked_ref, unmasked_ref = _reference(q, k, v, valid), _reference(q, k, v)
    _check(out, masked_ref, q, "hybrid")
    assert _cosine(out, unmasked_ref) < _cosine(out, masked_ref)


def _sage_v2_built() -> bool:
    import deepklox._C

    return hasattr(deepklox._C, "sageattn_v2")


def _sageattn_v2_mxfp8(q, k, v, qk_rotation="rh128", return_lse=False):
    # SGLang's Sage V2 MXFP8 fallback call. The rh128 rotation is orthonormal, so
    # the LSE is that of the unrotated Q/K.
    if not _sage_v2_built():
        pytest.skip(
            "deepklox was built without SageAttention V2 (DEEPKLOX_SAGEATTN_V2)"
        )
    return sageattn(
        q,
        k,
        v,
        precision="mxfp8",
        sm_scale=q.shape[3] ** -0.5,
        smooth_k=False,
        smooth_v=True,
        qk_rotation=qk_rotation,
        rotation_seed=42,
        return_lse=return_lse,
    )


@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("qk_rotation", ["rh128", None])
def test_sageattn_v2_mxfp8(shape, qk_rotation):
    q, k, v = _qkv(*shape)
    out = _sageattn_v2_mxfp8(q, k, v, qk_rotation=qk_rotation)
    _check(out, _reference(q, k, v), q, "mxfp8")


@pytest.mark.parametrize("corruption", ["zero", "double"])
def test_check_catches_partial_tail_corruption(corruption):
    # Rows 4096-4099 are the partial last query tile for any power-of-two tile size
    # of 8 to 4096; corrupting only them keeps every whole-tensor metric in bounds.
    q, k, v = _qkv(4100, 4100, 4, 128)
    ref = _reference(q, k, v)
    out = _sageattn_v2_mxfp8(q, k, v)
    _check(out, ref, q, "mxfp8")
    out[:, 4096:] = 0 if corruption == "zero" else 2 * out[:, 4096:]
    with pytest.raises(AssertionError):
        _check(out, ref, q, "mxfp8")


@pytest.mark.parametrize("kind", ["pure", "hybrid", "mxfp8"])
def test_return_lse(kind):
    seq, heads, head_dim = 1000, 4, 128
    q, k, v = _qkv(seq, seq, heads, head_dim)
    attn = {
        "pure": sageattn_v3,
        "hybrid": sageattn_v3_hybrid,
        "mxfp8": _sageattn_v2_mxfp8,
    }[kind]
    out, lse = attn(q, k, v, return_lse=True)
    _check(out, _reference(q, k, v), q, kind)
    logits = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * head_dim**-0.5
    ref_lse = torch.logsumexp(logits, dim=-1) / math.log(2)
    assert lse.dtype == torch.float32 and lse.shape == (1, heads, seq)
    error = (lse - ref_lse).abs()
    max_error, mean_error = MAX_LSE_ERROR[kind]
    assert error.max().item() < max_error
    assert error.mean().item() < mean_error


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
