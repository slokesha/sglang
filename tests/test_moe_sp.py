"""Sequence-parallel MXFP4 MoE contract and distributed correctness tests."""

import importlib.util
import traceback
from datetime import timedelta
from functools import lru_cache
from queue import Empty
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import sgl_kernel.moe as moe_mod
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from sgl_kernel import ccl

_HAS_DEEPKLOX = importlib.util.find_spec("deepklox") is not None
_HAS_DEEP_SYMM = importlib.util.find_spec("deep_symm") is not None
_NUM_XPUS = torch.xpu.device_count() if torch.xpu.is_available() else 0
_TOKEN_COUNTS = (1024, 4096, 8192)


def test_sp_buffer_reused(monkeypatch):
    monkeypatch.setattr(ccl, "_moe_sp_buffers", {})
    group = object()
    device = torch.device("xpu:0")

    def construct(**kwargs):
        return SimpleNamespace(
            **kwargs,
            scale_dtype=kwargs["dispatch_scale_dtype"],
            scale_cols=kwargs["hidden"] // kwargs["dispatch_group_size"],
        )

    constructor = Mock(side_effect=construct)

    def get_buffer(tokens, topk=4):
        return ccl._get_moe_sp_buffer(
            constructor,
            group,
            device,
            tokens,
            512,
            topk,
            torch.float8_e8m0fnu,
            32,
            torch.bfloat16,
        )

    buffer = get_buffer(3)
    assert get_buffer(4) is buffer
    assert get_buffer(1) is buffer
    constructor.assert_called_once_with(
        group=group,
        num_max_tokens_per_rank=4,
        hidden=512,
        num_topk=4,
        combine_reduce_type=torch.bfloat16,
        dispatch_scale_dtype=torch.float8_e8m0fnu,
        dispatch_group_size=32,
    )
    grown = get_buffer(5)
    assert grown is not buffer
    assert grown.num_max_tokens_per_rank == 8
    assert get_buffer(4) is grown
    assert constructor.call_count == 2
    smaller_topk = get_buffer(4, topk=2)
    assert smaller_topk is not grown
    assert smaller_topk.num_topk == 2
    assert smaller_topk.num_max_tokens_per_rank == 8
    assert get_buffer(1, topk=2) is smaller_topk
    assert grown.num_topk == 4
    assert constructor.call_count == 3


@pytest.fixture
def moe_inputs():
    num_tokens, hidden, intermediate, num_experts, topk = 3, 128, 128, 4, 2
    return dict(
        hidden_states=torch.zeros(num_tokens, hidden, dtype=torch.bfloat16),
        w1=torch.zeros(num_experts, 2 * intermediate, hidden // 2, dtype=torch.uint8),
        w2=torch.zeros(num_experts, hidden, intermediate // 2, dtype=torch.uint8),
        w1_scale=torch.full(
            (num_experts, 2 * intermediate, hidden // 32), 127, dtype=torch.uint8
        ),
        w2_scale=torch.full(
            (num_experts, hidden, intermediate // 32), 127, dtype=torch.uint8
        ),
        topk_weights=torch.full((num_tokens, topk), 1 / topk),
        topk_ids=torch.zeros(num_tokens, topk, dtype=torch.int64),
    )


def test_sp_rejects_non_deepklox_mxfp4(monkeypatch, moe_inputs):
    monkeypatch.setattr(moe_mod, "is_xe2_arch", lambda: False)
    monkeypatch.setattr(moe_mod, "is_xe3_arch", lambda: True)
    monkeypatch.setattr(moe_mod, "_deepklox_packed_kind", lambda *args: None)

    with pytest.raises(RuntimeError, match="sp_enabled is only supported.*MXFP4"):
        moe_mod.fused_experts(**moe_inputs, use_mxfp4_w4a16=True, sp_enabled=True)


def test_sp_rejects_no_combine(monkeypatch, moe_inputs):
    monkeypatch.setattr(moe_mod, "is_xe2_arch", lambda: False)
    monkeypatch.setattr(moe_mod, "is_xe3_arch", lambda: True)
    monkeypatch.setattr(moe_mod, "_deepklox_packed_kind", lambda *args: "mxfp4")

    with pytest.raises(AssertionError, match="no_combine does not support SP"):
        moe_mod.fused_experts(
            **moe_inputs, use_mxfp4_w4a16=True, sp_enabled=True, no_combine=True
        )


@pytest.mark.parametrize("ep_size", [2, 4])
@pytest.mark.parametrize("use_deepsymm", [False, True])
@pytest.mark.parametrize("entry", ["fused_experts", "cutlass", "dispatch"])
def test_sp_rejects_ep(monkeypatch, moe_inputs, ep_size, use_deepsymm, entry):
    monkeypatch.setattr(ccl, "_use_deepsymm", use_deepsymm)
    world_size = Mock(side_effect=AssertionError("must reject before communication"))
    backend = Mock(side_effect=AssertionError("must reject before backend selection"))
    monkeypatch.setattr(dist, "get_world_size", world_size)
    monkeypatch.setattr(moe_mod, "_deepklox_packed_kind", backend)
    monkeypatch.setattr(ccl, "_resolve_deepsymm_moe", backend)

    with pytest.raises(RuntimeError, match=r"SP \+ EP is not supported"):
        if entry == "fused_experts":
            moe_mod.fused_experts(
                **moe_inputs, use_mxfp4_w4a16=True, sp_enabled=True, ep_size=ep_size
            )
        elif entry == "cutlass":
            moe_mod.cutlass_fused_experts_mxfp4(
                a=moe_inputs["hidden_states"],
                w1_q=moe_inputs["w1"],
                w2_q=moe_inputs["w2"],
                w1_scale=moe_inputs["w1_scale"],
                w2_scale=moe_inputs["w2_scale"],
                topk_weights=moe_inputs["topk_weights"],
                topk_ids=moe_inputs["topk_ids"],
                sp_enabled=True,
                ep_size=ep_size,
            )
        else:
            ccl.allgather_local_permute_fusion_with_scale(
                hidden_shard=moe_inputs["hidden_states"],
                topk_idx=moe_inputs["topk_ids"],
                topk_weights=moe_inputs["topk_weights"],
                num_experts=moe_inputs["w1"].shape[0],
                scale=torch.zeros(3, 4, dtype=torch.uint8),
                ep_size=ep_size,
            )
    world_size.assert_not_called()
    backend.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("hidden", 256),
        ("num_topk", 1),
        ("num_topk", 3),
        ("num_max_tokens_per_rank", 2),
        ("scale_cols", 1),
    ],
)
def test_sp_rejects_incompatible_buffer(monkeypatch, moe_inputs, field, value):
    monkeypatch.setattr(moe_mod, "_deepklox_packed_kind", lambda *args: "mxfp4")
    monkeypatch.setattr(ccl, "_use_deepsymm", True)
    group = object()
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(
        moe_mod,
        "sgl_per_token_group_quant_fp4",
        Mock(
            return_value=(
                torch.zeros(3, 64, dtype=torch.uint8),
                torch.zeros(3, 4, dtype=torch.uint8),
            )
        ),
    )
    buffer = SimpleNamespace(
        hidden=128,
        num_topk=2,
        num_max_tokens_per_rank=3,
        scale_cols=4,
        group=group,
        num_ranks=2,
        scale_dtype=torch.float8_e8m0fnu,
        combine_reduce_type=torch.bfloat16,
    )
    setattr(buffer, field, value)

    with pytest.raises(ValueError, match="sp_buffer configuration does not fit"):
        moe_mod.cutlass_fused_experts_mxfp4(
            a=moe_inputs["hidden_states"],
            w1_q=moe_inputs["w1"],
            w2_q=moe_inputs["w2"],
            w1_scale=moe_inputs["w1_scale"],
            w2_scale=moe_inputs["w2_scale"],
            topk_weights=moe_inputs["topk_weights"],
            topk_ids=moe_inputs["topk_ids"],
            sp_enabled=True,
            sp_group=group,
            sp_buffer=buffer,
        )


@pytest.mark.parametrize("routed_scaling_factor", [None, 0.25])
@pytest.mark.parametrize("provide_output", [False, True])
@pytest.mark.parametrize("provide_buffer", [False, True])
def test_sp_ccl_dispatch(
    monkeypatch, moe_inputs, routed_scaling_factor, provide_output, provide_buffer
):
    monkeypatch.setattr(moe_mod, "_deepklox_packed_kind", lambda *args: "mxfp4")
    quantized = torch.zeros(3, 64, dtype=torch.uint8)
    scales = torch.full((3, 4), 127, dtype=torch.uint8)
    quantize = Mock(return_value=(quantized, scales))
    monkeypatch.setattr(moe_mod, "sgl_per_token_group_quant_fp4", quantize)
    handle = SimpleNamespace(rows_per_expert=torch.tensor([4, 4, 4, 0]))
    remapped = torch.empty(12, 64, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    remapped_scales = torch.empty(12, 4, dtype=torch.float8_e8m0fnu)
    dispatch = Mock(return_value=(remapped, remapped_scales, handle))
    monkeypatch.setattr(ccl, "allgather_local_permute_fusion_with_scale", dispatch)
    buffer = object() if provide_buffer else None
    group = object()
    run_moe = Mock(side_effect=lambda *args, **kwargs: args[9])
    monkeypatch.setattr(moe_mod, "_deepklox_fused_moe", run_moe)
    output = torch.empty_like(moe_inputs["hidden_states"]) if provide_output else None

    actual = moe_mod.cutlass_fused_experts_mxfp4(
        a=moe_inputs["hidden_states"],
        w1_q=moe_inputs["w1"],
        w2_q=moe_inputs["w2"],
        w1_scale=moe_inputs["w1_scale"],
        w2_scale=moe_inputs["w2_scale"],
        topk_weights=moe_inputs["topk_weights"],
        topk_ids=moe_inputs["topk_ids"],
        output=output,
        routed_scaling_factor=routed_scaling_factor,
        sp_enabled=True,
        sp_group=group,
        sp_buffer=buffer,
    )

    quantize.assert_called_once()
    assert quantize.call_args.kwargs == {"group_size": 32}
    dispatch.assert_called_once()
    dispatch_args = dispatch.call_args.kwargs
    assert dispatch_args["hidden_shard"].dtype == torch.float4_e2m1fn_x2
    assert dispatch_args["scale"].dtype == torch.float8_e8m0fnu
    assert dispatch_args["group"] is group
    assert dispatch_args["sp_buffer"] is buffer
    assert dispatch_args["combine_reduce_type"] == torch.bfloat16
    assert dispatch_args["topk_idx"] is moe_inputs["topk_ids"]
    assert dispatch_args["num_experts"] == 4
    assert dispatch_args["ep_size"] == 1
    factor = 1.0 if routed_scaling_factor is None else routed_scaling_factor
    torch.testing.assert_close(
        dispatch_args["topk_weights"], moe_inputs["topk_weights"] * factor
    )
    run_moe.assert_called_once()
    moe_args = run_moe.call_args.args
    assert moe_args[0][0].dtype == torch.uint8
    assert moe_args[0][1] is remapped_scales
    assert moe_args[6] is handle.rows_per_expert
    assert moe_args[7] is None and moe_args[8] is None
    assert moe_args[-1] is None
    assert run_moe.call_args.kwargs == {"sp_handle": handle}
    assert actual.shape == moe_inputs["hidden_states"].shape
    assert actual.dtype == torch.bfloat16
    if provide_output:
        assert actual is output


@pytest.mark.parametrize("empty_routes", [False, True])
def test_sp_ccl_combine_participation(monkeypatch, moe_inputs, empty_routes):
    rows = 0 if empty_routes else 6
    monkeypatch.setattr(moe_mod, "_routed_rows", lambda *args: rows)
    gemm = Mock()
    monkeypatch.setattr(moe_mod, "_deepklox_grouped_gemm", gemm)
    monkeypatch.setattr(
        moe_mod,
        "_moe_unfused_activation",
        Mock(return_value=torch.empty(rows, 128)),
    )
    combine = Mock(side_effect=lambda *args, **kwargs: kwargs["output"])
    monkeypatch.setattr(ccl, "unpermute_reducescatter_fusion", combine)
    output = torch.empty_like(moe_inputs["hidden_states"])
    handle = object()
    actual = moe_mod._deepklox_fused_moe(
        (torch.zeros(6, 64, dtype=torch.uint8), torch.zeros(6, 4, dtype=torch.uint8)),
        moe_inputs["w1"],
        moe_inputs["w2"],
        moe_inputs["w1_scale"],
        moe_inputs["w2_scale"],
        "mxfp4",
        torch.tensor([rows, 0, 0, 0], dtype=torch.int32),
        None,
        None,
        output,
        "silu",
        None,
        None,
        None,
        None,
        sp_handle=handle,
    )
    assert actual is output
    combine.assert_called_once()
    assert combine.call_args.args[0].shape == (rows, 128)
    assert combine.call_args.args[1] is handle
    assert gemm.call_count == (0 if empty_routes else 2)


@lru_cache(maxsize=1)
def _sp_weights(rank, hidden, intermediate, num_experts, device):
    generator = torch.Generator(device=device).manual_seed(1234 + rank)
    weights = {}
    for name, rows, cols in (
        ("w1", 2 * intermediate, hidden),
        ("w2", hidden, intermediate),
    ):
        quantized = torch.randint(
            0,
            256,
            (num_experts, rows, cols // 2),
            generator=generator,
            dtype=torch.uint8,
            device=device,
        )
        scales = torch.full(
            (num_experts, rows, cols // 32), 121, dtype=torch.uint8, device=device
        )
        weights[name] = moe_mod.prepack_moe_weights_xe3(quantized.view(torch.int8))
        weights[f"{name}_scale"] = moe_mod.prepack_moe_weight_scales_xe3(scales)
    return weights


def _run_sp_case(
    rank,
    tp_size,
    hidden,
    topk,
    num_experts,
    num_tokens,
    intermediate,
    routed_scaling_factor,
    inplace,
    use_deepsymm,
):
    device = torch.device("xpu", rank)
    weights = _sp_weights(rank, hidden, intermediate, num_experts, device)
    ccl.set_deepsymm(use_deepsymm)
    generator = torch.Generator().manual_seed(42 + num_tokens)
    total_tokens = tp_size * num_tokens
    hidden_states = (torch.randn(total_tokens, hidden, generator=generator) * 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    topk_weights, topk_ids = torch.topk(
        torch.softmax(torch.randn(total_tokens, num_experts, generator=generator), -1),
        topk,
    )
    topk_weights /= topk_weights.sum(dim=-1, keepdim=True)
    topk_weights = topk_weights.to(device)
    topk_ids = topk_ids.to(device=device, dtype=torch.int32)
    if num_tokens > 1:
        hidden_states[-1].zero_()
        topk_weights[-1].zero_()

    reference = moe_mod.fused_experts(
        hidden_states,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        use_mxfp4_w4a16=True,
        routed_scaling_factor=routed_scaling_factor,
        **weights,
    ).float()
    dist.all_reduce(reference)
    shard = slice(rank * num_tokens, (rank + 1) * num_tokens)
    expected = reference[shard].cpu()

    local_input = hidden_states[shard].clone()
    actual = moe_mod.fused_experts(
        local_input,
        topk_weights=topk_weights[shard].contiguous(),
        topk_ids=topk_ids[shard].contiguous(),
        use_mxfp4_w4a16=True,
        routed_scaling_factor=routed_scaling_factor,
        inplace=inplace,
        sp_enabled=True,
        sp_group=dist.group.WORLD,
        **weights,
    )

    assert actual.shape == (num_tokens, hidden)
    assert actual.dtype == torch.bfloat16
    assert actual.device == device
    if inplace:
        assert actual.data_ptr() == local_input.data_ptr()
    else:
        torch.testing.assert_close(local_input, hidden_states[shard])
    actual = actual.float().cpu()
    assert torch.isfinite(actual).all()
    relative_error = (actual - expected).norm() / expected.norm()
    assert relative_error < 0.03, (
        f"rank={rank}, tp_size={tp_size}, deepsymm={use_deepsymm}, "
        f"experts={num_experts}, tokens={num_tokens}, hidden={hidden}, "
        f"intermediate={intermediate}, topk={topk}, "
        f"inplace={inplace}: relative error={relative_error}"
    )
    if num_tokens > 1 and rank == tp_size - 1:
        assert torch.count_nonzero(actual[-1]) == 0


@torch.inference_mode()
def _sp_worker(rank, tp_size, init_method, hidden, topk, requests, results):
    try:
        device = torch.device("xpu", rank)
        torch.xpu.set_device(device)
        dist.init_process_group(
            backend=dist.get_default_backend_for_device(device),
            init_method=init_method,
            rank=rank,
            world_size=tp_size,
            timeout=timedelta(seconds=180),
        )
        while True:
            config = requests.get()
            if config is None:
                break
            _run_sp_case(rank, tp_size, hidden, topk, **config)
            torch.xpu.synchronize()
            results.put((rank, None))
    except Exception:
        results.put((rank, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.fixture(scope="module")
def sp_workers(tp_size, hidden, topk, tmp_path_factory):
    context = mp.get_context("spawn")
    requests = [context.Queue() for _ in range(tp_size)]
    results = context.Queue()
    init_method = f"file://{tmp_path_factory.mktemp('moe-sp') / 'rendezvous'}"
    processes = [
        context.Process(
            target=_sp_worker,
            args=(rank, tp_size, init_method, hidden, topk, requests[rank], results),
        )
        for rank in range(tp_size)
    ]
    broken = False

    def stop(force=False):
        if not force:
            for request in requests:
                request.put(None)
        for process in processes:
            if not force:
                process.join(timeout=10)
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(timeout=10)

    def run_case(**config):
        nonlocal broken
        if broken:
            pytest.skip("SP worker group aborted after a previous failure")
        for request in requests:
            request.put(config)
        for _ in range(tp_size):
            try:
                rank, error = results.get(timeout=240)
            except Empty:
                error = f"SP workers timed out for {config}"
            else:
                if error is not None:
                    error = f"SP rank {rank} failed for {config}:\n{error}"
            if error is not None:
                broken = True
                stop(force=True)
                pytest.fail(error, pytrace=False)

    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setenv("USE_DEEPKLOX", "1")
            for process in processes:
                process.start()
        yield run_case
    finally:
        stop(force=broken)
        for request in requests:
            request.close()
        results.close()


@pytest.mark.skipif(_NUM_XPUS < 2, reason="SP MoE requires at least two Intel XPUs")
@pytest.mark.skipif(
    _NUM_XPUS > 0 and not moe_mod.is_xe3_arch(),
    reason="DeepKLOX MXFP4 MoE requires Xe3P XPUs",
)
@pytest.mark.skipif(not _HAS_DEEPKLOX, reason="DeepKLOX is not installed")
@pytest.mark.parametrize(
    "tp_size",
    [
        pytest.param(
            size,
            id=f"tp{size}",
            marks=pytest.mark.skipif(
                _NUM_XPUS < size, reason=f"SP MoE requires {size} Intel XPUs"
            ),
        )
        for size in (2, 4)
    ],
    scope="module",
)
@pytest.mark.parametrize(
    "hidden,moe_intermediate_size,num_experts,topk",
    [
        pytest.param(4096, 1536, 128, 8, id="qwen3-235b-a22b"),
        pytest.param(4096, 1024, 512, 10, id="qwen3.5-397b-a17b"),
    ],
    scope="module",
)
@pytest.mark.parametrize("num_tokens", _TOKEN_COUNTS)
@pytest.mark.parametrize("routed_scaling_factor", [None])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize(
    "use_deepsymm",
    [
        pytest.param(False, id="torch-distributed"),
        pytest.param(
            True,
            id="deepsymm-managed-buffer",
            marks=pytest.mark.skipif(
                not _HAS_DEEP_SYMM, reason="DeepSymm SymmBuffer is not installed"
            ),
        ),
    ],
)
def test_sp_matches_tp_all_reduce(
    sp_workers,
    tp_size,
    moe_intermediate_size,
    num_experts,
    num_tokens,
    routed_scaling_factor,
    inplace,
    use_deepsymm,
):
    sp_workers(
        num_experts=num_experts,
        num_tokens=num_tokens,
        intermediate=moe_intermediate_size // tp_size,
        routed_scaling_factor=routed_scaling_factor,
        inplace=inplace,
        use_deepsymm=use_deepsymm,
    )
