import importlib.util
import multiprocessing as mp
import socket
import sys

import pytest
import torch
import torch.distributed as dist

_MIN_BYTES = 1 << 20
_HAS_DEEPSYMM = importlib.util.find_spec("deep_symm") is not None

try:
    from deep_symm.collectives import (
        ring_all_reduce_inplace as _ring_all_reduce_inplace,
    )
except ImportError:
    _HAS_DEEPSYMM_ALLREDUCE = False
else:
    _HAS_DEEPSYMM_ALLREDUCE = callable(_ring_all_reduce_inplace)


def _rs_supported() -> bool:
    from sgl_kernel import ccl

    return ccl.deepsymm_reduce_scatter_supported()


_RS_SUPPORTED = _HAS_DEEPSYMM and _rs_supported()


def _open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _rank_input(rank: int, numel: int, dtype: torch.dtype, device) -> torch.Tensor:
    # Small integers sum exactly in every supported dtype.
    generator = torch.Generator().manual_seed(1234 + rank)
    values = torch.randint(-8, 8, (numel,), generator=generator)
    return values.to(device=device, dtype=dtype)


def _worker(
    world_size: int,
    rank: int,
    port: int,
    mode,
    cases,
    op=None,
    input_shape=None,
    weight_shape=None,
) -> None:
    from sgl_kernel import ccl

    device = torch.device("xpu", rank)
    torch.xpu.set_device(device)
    dist.init_process_group(
        backend=dist.get_default_backend_for_device(device),
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        ccl.set_deepsymm(mode, min_bytes=_MIN_BYTES)
        if op is not None:
            _check_fused_op(
                ccl, world_size, rank, device, op, input_shape, weight_shape
            )
            return
        assert ccl.deepsymm_available() == (
            mode is not False and _HAS_DEEPSYMM_ALLREDUCE
        )
        for numel, dtype, expect_deepsymm in cases:
            x = _rank_input(rank, numel, dtype, device)
            expected = sum(
                _rank_input(r, numel, dtype, device) for r in range(world_size)
            )
            assert ccl.uses_deepsymm(x) == expect_deepsymm, (numel, dtype)
            out = ccl.all_reduce(x)
            assert out is x
            torch.testing.assert_close(x, expected, rtol=0, atol=0)
        _check_graph_capture(ccl, world_size, mode, device)
    finally:
        dist.barrier()
        dist.destroy_process_group()


def _check_fused_op(ccl, world_size, rank, device, op, input_shape, weight_shape):
    gather = "all_gather" in op
    rows, hidden = input_shape
    out_features, weight_hidden = weight_shape
    assert hidden == weight_hidden
    torch.manual_seed(1234 + rank)
    input = torch.rand(input_shape, dtype=torch.bfloat16, device=device)
    weight = torch.rand(weight_shape, dtype=torch.bfloat16, device=device)
    args = [input, weight]
    input_ref, weight_ref = input.float(), weight.float()
    if "scaled" in op:
        input, weight = input.to(torch.float8_e4m3fn), weight.to(torch.float8_e4m3fn)
        input_scale = torch.randint(
            125, 129, (rows, hidden // 32), dtype=torch.uint8, device=device
        ).view(torch.float8_e8m0fnu)
        weight_scale = torch.randint(
            125, 129, (out_features, hidden // 32), dtype=torch.uint8, device=device
        ).view(torch.float8_e8m0fnu)
        args = [input, weight, input_scale, weight_scale]
        input_ref = input.float() * input_scale.float().repeat_interleave(32, dim=-1)
        weight_ref = weight.float() * weight_scale.float().repeat_interleave(32, dim=-1)
    if gather:
        shards = [torch.empty_like(input_ref) for _ in range(world_size)]
        dist.all_gather(shards, input_ref)
        expected = (torch.cat(shards) @ weight_ref.t()).to(torch.bfloat16)
    else:
        expected = (input_ref @ weight_ref.t()).to(torch.bfloat16)
        if "scaled" in op:
            expected = expected.float()
        dist.all_reduce(expected)
        expected = expected.chunk(world_size)[rank].to(torch.bfloat16)
    output = getattr(ccl, op)(*args, group=dist.group.WORLD)
    torch.testing.assert_close(output, expected, rtol=1e-2, atol=5e-1)
    if "scaled" in op:
        prepared = weight_scale.t().contiguous()
        prepared_output = getattr(ccl, op)(
            *args, group=dist.group.WORLD, weight_scale_native=prepared
        )
        torch.testing.assert_close(prepared_output, output, rtol=0, atol=0)


def _check_graph_capture(ccl, world_size: int, mode, device) -> None:
    # A DeepSymm-eligible tensor captured into an XPU graph must use XCCL, and
    # every replay must reduce the current input.
    x = torch.ones(_MIN_BYTES, dtype=torch.bfloat16, device=device)
    assert ccl.uses_deepsymm(x) == (mode is None and _HAS_DEEPSYMM_ALLREDUCE)
    stream = torch.xpu.Stream()
    with torch.xpu.stream(stream):
        ccl.all_reduce(x)
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=stream):
        captured_uses_deepsymm = ccl.uses_deepsymm(x)
        ccl.all_reduce(x)
    assert not captured_uses_deepsymm
    for value in range(1, 4):
        x.fill_(value)
        graph.replay()
        torch.xpu.synchronize()
        torch.testing.assert_close(
            x, torch.full_like(x, value * world_size), rtol=0, atol=0
        )


def _run(
    world_size: int, mode, cases, op=None, input_shape=None, weight_shape=None
) -> None:
    ctx = mp.get_context("spawn")
    port = _open_port()
    procs = [
        ctx.Process(
            target=_worker,
            args=(world_size, rank, port, mode, cases, op, input_shape, weight_shape),
        )
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    assert all(proc.exitcode == 0 for proc in procs), [p.exitcode for p in procs]


def _world_sizes():
    count = torch.xpu.device_count() if torch.xpu.is_available() else 0
    return [n for n in (2, 4) if n <= count]


_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@pytest.mark.parametrize(
    "world_size",
    _world_sizes() or [pytest.param(2, marks=pytest.mark.skip(reason="needs 2 XPUs"))],
)
@pytest.mark.parametrize("mode", [None, False])
def test_all_reduce(world_size, mode):
    use_deepsymm = mode is None and _HAS_DEEPSYMM_ALLREDUCE
    cases = []
    for dtype in _DTYPES:
        itemsize = torch.empty((), dtype=dtype).element_size()
        threshold = _MIN_BYTES // itemsize
        # Below the threshold, and a numel the ring cannot split, stay on XCCL.
        cases.append((world_size * 64, dtype, False))
        cases.append((threshold + 1, dtype, False))
        # Exactly at the threshold (routing is inclusive) and well above it.
        cases.append((threshold, dtype, use_deepsymm))
        cases.append((threshold * 2, dtype, use_deepsymm))
    _run(world_size, mode, cases)


_FUSED_MODES = [
    pytest.param(False, id="pytorch"),
    pytest.param(
        True,
        id="deepsymm",
        marks=pytest.mark.skipif(not _HAS_DEEPSYMM, reason="needs deep_symm"),
    ),
]
_FUSED_TP_SIZES = [
    pytest.param(
        size,
        id=f"tp{size}",
        marks=pytest.mark.skipif(
            size not in _world_sizes(), reason=f"needs {size} XPUs"
        ),
    )
    for size in (2, 4)
]
_FUSED_SHAPES = [
    pytest.param((512, 256), (128, 256), id="m512-k256-n128"),
    pytest.param((1024, 128), (256, 128), id="m1024-k128-n256"),
]


@pytest.mark.parametrize("mode", _FUSED_MODES)
@pytest.mark.parametrize("world_size", _FUSED_TP_SIZES)
@pytest.mark.parametrize("input_shape,weight_shape", _FUSED_SHAPES)
def test_fused_all_gather_matmul(world_size, mode, input_shape, weight_shape):
    _run(world_size, mode, (), "fused_all_gather_matmul", input_shape, weight_shape)


@pytest.mark.parametrize("mode", _FUSED_MODES)
@pytest.mark.parametrize("world_size", _FUSED_TP_SIZES)
@pytest.mark.parametrize("input_shape,weight_shape", _FUSED_SHAPES)
def test_fused_matmul_reduce_scatter(world_size, mode, input_shape, weight_shape):
    _run(world_size, mode, (), "fused_matmul_reduce_scatter", input_shape, weight_shape)


@pytest.mark.parametrize("mode", _FUSED_MODES)
@pytest.mark.parametrize("world_size", _FUSED_TP_SIZES)
@pytest.mark.parametrize("input_shape,weight_shape", _FUSED_SHAPES)
def test_fused_all_gather_scaled_matmul_v2(world_size, mode, input_shape, weight_shape):
    _run(
        world_size,
        mode,
        (),
        "fused_all_gather_scaled_matmul_v2",
        input_shape,
        weight_shape,
    )


@pytest.mark.parametrize("mode", _FUSED_MODES)
@pytest.mark.parametrize("world_size", _FUSED_TP_SIZES)
@pytest.mark.parametrize("input_shape,weight_shape", _FUSED_SHAPES)
def test_fused_scaled_matmul_v2_reduce_scatter(
    world_size, mode, input_shape, weight_shape
):
    _run(
        world_size,
        mode,
        (),
        "fused_scaled_matmul_v2_reduce_scatter",
        input_shape,
        weight_shape,
    )


def _rs_worker(world_size: int, rank: int, port: int, enabled: bool) -> None:
    from sgl_kernel import ccl

    device = torch.device("xpu", rank)
    torch.xpu.set_device(device)
    dist.init_process_group(
        backend=dist.get_default_backend_for_device(device),
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        ccl.set_deepsymm_reduce_scatter(enabled)
        for rows, cols, dtype in [
            (world_size * 8, 256, torch.bfloat16),
            (world_size * 3, 96, torch.float32),
        ]:
            x = _rank_input(rank, rows * cols, dtype, device).view(rows, cols)
            expected = sum(
                _rank_input(r, rows * cols, dtype, device) for r in range(world_size)
            ).view(world_size, rows // world_size, cols)[rank]
            out = torch.empty(rows // world_size, cols, dtype=dtype, device=device)
            assert ccl.uses_deepsymm_reduce_scatter(out, x) == enabled
            assert ccl.reduce_scatter(out, x) is out
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
        # Rows that do not split evenly stay on XCCL's path checks.
        odd = torch.empty(world_size * 2 + 1, 8, dtype=torch.bfloat16, device=device)
        assert not ccl.uses_deepsymm_reduce_scatter(odd[:1], odd)
    finally:
        dist.barrier()
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "world_size",
    _world_sizes() or [pytest.param(2, marks=pytest.mark.skip(reason="needs 2 XPUs"))],
)
@pytest.mark.parametrize(
    "enabled",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not _RS_SUPPORTED,
                reason="DeepSymm symmetric memory needs deep_symm and a SYS_PTRACE "
                "container",
            ),
        ),
    ],
)
def test_reduce_scatter(world_size, enabled):
    """reduce_scatter equals the summed rows of this rank's block, on XCCL and on
    DeepSymm's push reduce-scatter (set_deepsymm_reduce_scatter)."""
    ctx = mp.get_context("spawn")
    port = _open_port()
    procs = [
        ctx.Process(target=_rs_worker, args=(world_size, rank, port, enabled))
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    assert all(proc.exitcode == 0 for proc in procs), [p.exitcode for p in procs]


def _rs_fp8_worker(world_size: int, rank: int, port: int) -> None:
    from sgl_kernel import ccl
    from sgl_kernel.fp8_reduce_scatter import (
        dequant_sum,
        fp8_push_reduce_scatter_quantized,
        quantize_blocks,
    )

    device = torch.device("xpu", rank)
    torch.xpu.set_device(device)
    dist.init_process_group(
        backend=dist.get_default_backend_for_device(device),
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        ccl.set_deepsymm_reduce_scatter(True, fp8=True)
        rows, cols = 8, 256
        # New data every call: the peer slots and scales of the reused workspace
        # must be the current call's.
        for it in range(3):
            xs = [
                _rank_input(
                    r + 16 * it, world_size * rows * cols, torch.bfloat16, device
                )
                .view(world_size * rows, cols)
                .mul_(it + 1)
                for r in range(world_size)
            ]
            blocks = [quantize_blocks(x) for x in xs]
            # Independent of the transport: every source's block for this rank,
            # quantized here and summed by the same dequant kernel.
            q = torch.stack([b[0].view(world_size, rows, cols)[rank] for b in blocks])
            s = torch.stack(
                [b[1].view(world_size, rows, cols // 128)[rank] for b in blocks]
            )
            own = xs[rank].view(world_size, rows, cols)[rank]
            expected = dequant_sum(own, q, s, rank, torch.empty_like(own))
            # Each source's e4m3 block is within half an e4m3 ulp (3 mantissa
            # bits, subnormal step 2^-9 of the scale) of its bf16 rows.
            for src in range(world_size):
                if src == rank:
                    continue
                scale = s[src].repeat_interleave(128, dim=1)
                ref = xs[src].view(world_size, rows, cols)[rank].float()
                err = (q[src].float() * scale - ref).abs()
                assert (err <= ref.abs() / 16 + scale / 2**9).all(), err.max()

            out = torch.empty_like(own)
            assert ccl.uses_deepsymm_reduce_scatter(out, xs[rank])
            assert ccl.reduce_scatter(out, xs[rank]) is out
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            # Rows already in e4m3 blocks (as the MoE combine writes them).
            pre = torch.empty_like(own)
            fp8_push_reduce_scatter_quantized(
                blocks[rank][0], blocks[rank][1], own, dist.group.WORLD, pre
            )
            torch.testing.assert_close(pre, expected, rtol=0, atol=0)
    finally:
        ccl.set_deepsymm_reduce_scatter(False, fp8=False)
        dist.barrier()
        dist.destroy_process_group()


@pytest.mark.skipif(
    not _RS_SUPPORTED,
    reason="DeepSymm symmetric memory needs deep_symm and a SYS_PTRACE container",
)
@pytest.mark.parametrize(
    "world_size",
    _world_sizes() or [pytest.param(2, marks=pytest.mark.skip(reason="needs 2 XPUs"))],
)
def test_reduce_scatter_fp8(world_size):
    """The FP8 push reduce-scatter, plain and prequantized, gives every rank the
    dequantized sum of the other ranks' e4m3 blocks plus its own rows."""
    ctx = mp.get_context("spawn")
    port = _open_port()
    procs = [
        ctx.Process(target=_rs_fp8_worker, args=(world_size, rank, port))
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    assert all(proc.exitcode == 0 for proc in procs), [p.exitcode for p in procs]


def _moe_worker(world_size, rank, port, mode, shape, reverse_combine):
    from sgl_kernel import ccl

    device = torch.device("xpu", rank)
    torch.xpu.set_device(device)
    dist.init_process_group(
        backend=dist.get_default_backend_for_device(device),
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        ccl.set_deepsymm(mode)
        tokens, hidden, experts, topk = shape
        sp_buffer = None
        for use_override in (False, True) if mode else (False,):
            dispatched = []
            for iteration in range(2):
                dispatch_topk = topk if iteration == 0 else max(1, topk - 1)
                values = torch.arange(tokens * hidden).view(tokens, hidden)
                x = (values % 8 + rank + iteration).to(
                    device=device, dtype=torch.bfloat16
                )
                ids = (
                    torch.arange(tokens * dispatch_topk).view(tokens, dispatch_topk)
                    + rank
                    + iteration
                ) % experts
                if experts > 1 and iteration == 1:
                    ids[-1, -1] = -1
                weights = torch.full((tokens, dispatch_topk), (iteration + 1) / 4)
                valid_weights = weights * (ids >= 0)
                expected = (
                    world_size
                    * x.float()
                    * valid_weights.sum(-1, keepdim=True).to(device)
                ).to(torch.bfloat16)
                global_ids = torch.stack(
                    [
                        (
                            torch.arange(tokens * dispatch_topk).view(
                                tokens, dispatch_topk
                            )
                            + peer
                            + iteration
                        )
                        % experts
                        for peer in range(world_size)
                    ]
                )
                if experts > 1 and iteration == 1:
                    global_ids[:, -1, -1] = -1
                expected_counts = torch.bincount(
                    global_ids[global_ids >= 0], minlength=experts
                ).to(device=device, dtype=torch.int32)
                scale = torch.full(
                    (tokens, 1), iteration + 1, device=device, dtype=torch.float32
                )
                if sp_buffer is not None and sp_buffer.num_topk != dispatch_topk:
                    sp_buffer = None
                rows, remapped_scale, handle = (
                    ccl.allgather_local_permute_fusion_with_scale(
                        x,
                        ids.to(device=device, dtype=torch.int32),
                        weights.to(device),
                        experts,
                        scale,
                        sp_buffer=sp_buffer if use_override else None,
                    )
                )
                assert (handle.buffer is not None) == mode
                if mode:
                    routing_tensors = [
                        getattr(handle.backend_handle, name)
                        for name in (
                            "scatter_idx",
                            "global_topk_weights",
                            "global_topk_idx",
                            "abs_scatter_idx",
                        )
                    ]
                    assert all(tensor.is_contiguous() for tensor in routing_tensors)
                    assert (
                        len(
                            {
                                tensor.untyped_storage().data_ptr()
                                for tensor in routing_tensors
                            }
                        )
                        == 1
                    )
                    if dispatched:
                        previous_handle = dispatched[0][2]
                        assert handle.buffer.num_topk == dispatch_topk
                        assert (handle.buffer is previous_handle.buffer) == (
                            dispatch_topk == dispatched[0][-1]
                        )
                        for name in (
                            "scatter_idx",
                            "global_topk_weights",
                            "global_topk_idx",
                            "rows_per_expert",
                            "abs_scatter_idx",
                            "global_scale",
                        ):
                            current_tensor = getattr(handle.backend_handle, name)
                            previous_tensor = getattr(
                                previous_handle.backend_handle, name
                            )
                            assert (
                                current_tensor.data_ptr() != previous_tensor.data_ptr()
                            )
                    sp_buffer = handle.buffer
                dispatched.append(
                    (
                        rows,
                        remapped_scale,
                        handle,
                        expected,
                        expected_counts,
                        dispatch_topk,
                    )
                )
            order = (1, 0) if reverse_combine else (0, 1)
            for index in order:
                (
                    rows,
                    remapped_scale,
                    handle,
                    expected,
                    expected_counts,
                    dispatch_topk,
                ) = dispatched[index]
                torch.testing.assert_close(
                    handle.rows_per_expert, expected_counts, rtol=0, atol=0
                )
                if mode:
                    saved_weights = handle.backend_handle.global_topk_weights
                    assert saved_weights.dtype == torch.float32
                    torch.testing.assert_close(
                        saved_weights,
                        torch.full_like(saved_weights, (index + 1) / 4),
                        rtol=0,
                        atol=0,
                    )
                valid_rows = tokens * dispatch_topk * world_size
                if experts > 1 and index == 1:
                    valid_rows -= world_size
                torch.testing.assert_close(
                    remapped_scale[:valid_rows],
                    torch.full_like(remapped_scale[:valid_rows], index + 1),
                    rtol=0,
                    atol=0,
                )
                output = ccl.unpermute_reducescatter_fusion(rows, handle)
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
    finally:
        dist.barrier()
        dist.destroy_process_group()


@pytest.mark.parametrize("mode", _FUSED_MODES)
@pytest.mark.parametrize("world_size", _FUSED_TP_SIZES)
@pytest.mark.parametrize("shape", [(1, 8, 1, 1), (3, 8, 4, 2)])
@pytest.mark.parametrize("reverse_combine", [False, True])
def test_moe_interleaved_dispatch(world_size, mode, shape, reverse_combine):
    """Identity experts with integer inputs and binary-exact weights sum exactly."""
    ctx = mp.get_context("spawn")
    port = _open_port()
    procs = [
        ctx.Process(
            target=_moe_worker,
            args=(world_size, rank, port, mode, shape, reverse_combine),
        )
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    assert all(proc.exitcode == 0 for proc in procs), [p.exitcode for p in procs]


def test_deepsymm_missing(monkeypatch):
    from sgl_kernel import ccl

    # A None entry makes `import deep_symm...` raise ImportError.
    monkeypatch.setitem(sys.modules, "deep_symm", None)
    monkeypatch.setitem(sys.modules, "deep_symm.collectives", None)
    try:
        # Required: every call keeps failing; none falls back to XCCL.
        ccl.set_deepsymm(True)
        for _ in range(2):
            with pytest.raises(ImportError, match="USE_DEEPSYMM=1"):
                ccl.deepsymm_available()
        # Auto: falls back to XCCL.
        ccl.set_deepsymm(None)
        assert not ccl.deepsymm_available()
    finally:
        ccl.set_deepsymm(None)


def test_reduce_scatter_supported(monkeypatch):
    from sgl_kernel import ccl

    # Off until a framework turns it on.
    assert not ccl._use_rs and not ccl._use_rs_fp8
    monkeypatch.setattr(ccl, "_has_cap_sys_ptrace", lambda: False)
    assert not ccl.deepsymm_reduce_scatter_supported()
    monkeypatch.setattr(ccl, "_has_cap_sys_ptrace", lambda: True)
    monkeypatch.setitem(sys.modules, "deep_symm", None)
    monkeypatch.setitem(sys.modules, "deep_symm.collectives", None)
    assert not ccl.deepsymm_reduce_scatter_supported()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
