"""Collective communication entry points for XPU.

Frameworks call these instead of picking a collective library themselves; this
module chooses the backend per call:

- DeepSymm (applications.ai.gpu.deepsymm): ``all_reduce`` sends large
  contiguous bf16/fp16/fp32 tensors to ``deep_symm.collectives.
  ring_all_reduce_inplace``, which picks a copy-engine push ring or a pull ring
  by payload size.
- PyTorch XCCL (``torch.distributed``): the all-reduce fallback and MXFP8
    collectives paired with ``torch._scaled_mm``.
- PyTorch symmetric memory (``torch.ops.symm_mem``): the unscaled fused matmul
    collective fallback.

Sequence-parallel fused matmul collectives use ``deep_symm.async_tp`` without
the all-reduce size threshold. Unscaled operations fall back to PyTorch
symmetric-memory fused collectives; MXFP8 operations fall back to PyTorch
collectives and native scaled matmul without communication/compute overlap.
All matmul wrappers take linear weights in ``[out_features, in_features]``
layout and a PyTorch ``ProcessGroup`` (not a framework group coordinator).

MoE dispatch/combine wrappers use DeepSymm when available and otherwise gather,
permute, combine and reduce-scatter with PyTorch. DeepSymm buffers are owned
here and grow to fit equal-sized sequence shards on all ranks. Each dispatch
handle owns its routing tensors, so dispatches may precede earlier combines.
All ranks must issue collectives in the same order on the same current stream.
Graph capture uses the PyTorch backend, without allocating symmetric buffers.

``deep_symm`` is imported on first use, so importing ``sgl_kernel`` never
requires it.

Environment variables, read when ``sgl_kernel`` is imported:

- ``USE_DEEPSYMM``: unset uses DeepSymm when it is installed and falls back to
    PyTorch with a warning otherwise; ``1``/``true`` makes a missing DeepSymm an
    error; ``0``/``false`` uses the PyTorch backends for all operations.
- ``DEEPSYMM_ALLREDUCE_MIN_BYTES``: smallest payload, in bytes, sent to
  DeepSymm (default 16 MiB). Smaller payloads stay on XCCL.

``reduce_scatter`` goes to DeepSymm's ``push_reduce_scatter`` (copy-engine
pushes into a symmetric workspace, synchronized on the device) only after a
framework turns it on with ``set_deepsymm_reduce_scatter``; off by default.
oneCCL's large-message reduce-scatter waits on the host for all earlier queued
work, which drains the queue; this one does not. It needs the symmetric-memory
IPC, i.e. a container with SYS_PTRACE (``deepsymm_reduce_scatter_supported``).
With ``fp8=True`` it pushes e4m3 blocks (one fp32 scale per 128 columns of a
row) instead of bf16 / fp16, half the bytes (``sgl_kernel.fp8_reduce_scatter``);
lossy.
"""

import logging
import os
from dataclasses import dataclass, replace
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

logger = logging.getLogger(__name__)

DEEPSYMM_ENV_VAR = "USE_DEEPSYMM"
DEEPSYMM_MIN_BYTES_ENV_VAR = "DEEPSYMM_ALLREDUCE_MIN_BYTES"
_DEFAULT_DEEPSYMM_MIN_BYTES = 16 << 20
_DEEPSYMM_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_DEEPSYMM_MOE_MAX_EXPERTS = 512


def _parse_use_deepsymm(value: str) -> Optional[bool]:
    if value == "":
        return None
    if value in ("1", "true", "True", "TRUE"):
        return True
    if value in ("0", "false", "False", "FALSE"):
        return False
    raise ValueError(f"{DEEPSYMM_ENV_VAR} must be 0/1/true/false, got {value!r}")


def _parse_min_bytes(value: str) -> int:
    if value == "":
        return _DEFAULT_DEEPSYMM_MIN_BYTES
    parsed = int(value)
    if parsed < 0:
        raise ValueError(
            f"{DEEPSYMM_MIN_BYTES_ENV_VAR} must be a non-negative integer, got {value!r}"
        )
    return parsed


# None: use DeepSymm if installed. True: require it. False: never use it.
_use_deepsymm = _parse_use_deepsymm(os.environ.get(DEEPSYMM_ENV_VAR, ""))
_deepsymm_min_bytes = _parse_min_bytes(os.environ.get(DEEPSYMM_MIN_BYTES_ENV_VAR, ""))
_deepsymm_resolved = False
_ring_all_reduce_inplace: Optional[Callable[..., torch.Tensor]] = None
_deepsymm_async_tp_ops: dict[str, Optional[Callable[..., torch.Tensor]]] = {}
_deepsymm_moe_resolved = False
_deepsymm_moe_buffer_type: Optional[Callable[..., Any]] = None
_moe_sp_buffers: dict[tuple[ProcessGroup, torch.device], Any] = {}


def set_deepsymm(enabled: Optional[bool], min_bytes: Optional[int] = None) -> None:
    """Override ``USE_DEEPSYMM`` (and optionally the size threshold) at runtime.

    ``enabled`` takes the same meaning as the environment variable: ``None``
    uses DeepSymm when installed, ``True`` requires it, ``False`` disables it.
    Every rank of a group must make the same choice.
    """
    global _use_deepsymm, _deepsymm_min_bytes, _deepsymm_resolved
    global _ring_all_reduce_inplace
    global _deepsymm_moe_resolved, _deepsymm_moe_buffer_type
    _use_deepsymm = enabled
    if min_bytes is not None:
        if min_bytes < 0:
            raise ValueError(f"min_bytes must be non-negative, got {min_bytes}")
        _deepsymm_min_bytes = min_bytes
    _deepsymm_resolved = False
    _ring_all_reduce_inplace = None
    _deepsymm_async_tp_ops.clear()
    _deepsymm_moe_resolved = False
    _deepsymm_moe_buffer_type = None


def _resolve_deepsymm() -> Optional[Callable[..., torch.Tensor]]:
    """DeepSymm's ring all-reduce, or None when it is disabled or not installed.

    Only an ImportError falls back: it comes from the installed packages, which
    are the same on every rank, so every rank picks the same backend. Errors are
    not cached, so a required DeepSymm keeps failing instead of later calls
    quietly using XCCL.
    """
    global _deepsymm_resolved, _ring_all_reduce_inplace
    if _deepsymm_resolved:
        return _ring_all_reduce_inplace
    if _use_deepsymm is False:
        _deepsymm_resolved = True
        return None
    try:
        from deep_symm.collectives import ring_all_reduce_inplace
    except ImportError as exc:
        if _use_deepsymm:
            raise ImportError(
                f"{DEEPSYMM_ENV_VAR}=1 requires the deep_symm package "
                "(applications.ai.gpu.deepsymm) with ring_all_reduce_inplace."
            ) from exc
        if not dist.is_initialized() or dist.get_rank() == 0:
            logger.warning("DeepSymm unavailable (%s); XPU all-reduce uses XCCL", exc)
        _deepsymm_resolved = True
        return None
    _ring_all_reduce_inplace = ring_all_reduce_inplace
    _deepsymm_resolved = True
    return _ring_all_reduce_inplace


def deepsymm_available() -> bool:
    """Resolve the DeepSymm backend now instead of on the first large all-reduce.

    Returns whether DeepSymm will be used for eligible tensors. Raises
    ImportError when ``USE_DEEPSYMM=1`` and DeepSymm is not installed.
    """
    return _resolve_deepsymm() is not None


def uses_deepsymm(input: torch.Tensor, group: Optional[ProcessGroup] = None) -> bool:
    """Whether ``all_reduce(input, group)`` runs on DeepSymm."""
    if _use_deepsymm is False:
        return False
    world_size = dist.get_world_size(group)
    if not (
        world_size > 1
        and input.is_xpu
        and input.dtype in _DEEPSYMM_DTYPES
        and input.is_contiguous()
        and input.numel() * input.element_size() >= _deepsymm_min_bytes
        and input.numel() % world_size == 0
        # DeepSymm keeps per-call host state (workspace, iteration counter)
        # that a replayed graph would not update, so captures stay on XCCL.
        and not torch.xpu.is_current_stream_capturing()
    ):
        return False
    return _resolve_deepsymm() is not None


def all_reduce(
    input: torch.Tensor, group: Optional[ProcessGroup] = None
) -> torch.Tensor:
    """Sum ``input`` across ``group`` in place and return it."""
    if uses_deepsymm(input, group):
        return _ring_all_reduce_inplace(input, group=group)
    dist.all_reduce(input, group=group)
    return input


def _resolve_deepsymm_async_tp(name: str) -> Optional[Callable[..., torch.Tensor]]:
    if _use_deepsymm is False:
        return None
    if name in _deepsymm_async_tp_ops:
        return _deepsymm_async_tp_ops[name]
    try:
        from deep_symm import async_tp

        operation = getattr(async_tp, name, None)
        if operation is None:
            raise ImportError(f"deep_symm.async_tp does not provide {name}")
    except ImportError as exc:
        if _use_deepsymm:
            raise ImportError(
                f"{DEEPSYMM_ENV_VAR}=1 requires deep_symm.async_tp.{name}."
            ) from exc
        if not dist.is_initialized() or dist.get_rank() == 0:
            logger.warning("DeepSymm async TP unavailable (%s)", exc)
        _deepsymm_async_tp_ops[name] = None
        return None
    _deepsymm_async_tp_ops[name] = operation
    return operation


def _group_name(group: Optional[ProcessGroup]) -> str:
    if group is None:
        group = dist.group.WORLD
    if group is None:
        raise ValueError("A process group must be initialized before fused collectives")
    return group.group_name


@dataclass
class MoeDispatchHandle:
    """Routing and backend state retained from MoE dispatch until combine."""

    rows_per_expert: torch.Tensor
    group: ProcessGroup
    num_tokens_per_rank: int
    hidden: int
    combine_reduce_type: torch.dtype
    row_map: Optional[torch.Tensor] = None
    topk_weights: Optional[torch.Tensor] = None
    buffer: Any = None
    backend_handle: Any = None


def _resolve_deepsymm_moe() -> Optional[Callable[..., Any]]:
    global _deepsymm_moe_resolved, _deepsymm_moe_buffer_type
    if _use_deepsymm is False:
        return None
    if _deepsymm_moe_resolved:
        return _deepsymm_moe_buffer_type
    try:
        from deep_symm.moe_tp import SymmBuffer
    except ImportError as exc:
        if _use_deepsymm:
            raise ImportError(
                f"{DEEPSYMM_ENV_VAR}=1 requires deep_symm.moe_tp.SymmBuffer."
            ) from exc
        if not dist.is_initialized() or dist.get_rank() == 0:
            logger.warning("DeepSymm MoE unavailable (%s); using PyTorch", exc)
        _deepsymm_moe_resolved = True
        return None
    _deepsymm_moe_buffer_type = SymmBuffer
    _deepsymm_moe_resolved = True
    return SymmBuffer


def _get_moe_sp_buffer(
    buffer_type: Callable[..., Any],
    group: ProcessGroup,
    device: torch.device,
    num_tokens: int,
    hidden: int,
    topk: int,
    scale_dtype: torch.dtype,
    group_size: int,
    combine_reduce_type: torch.dtype,
):
    key = (group, device)
    buffer = _moe_sp_buffers.get(key)
    compatible = buffer is not None and (
        buffer.hidden == hidden
        and buffer.scale_dtype == scale_dtype
        and buffer.scale_cols == hidden // group_size
        and buffer.combine_reduce_type == combine_reduce_type
    )
    if (
        compatible
        and buffer.num_topk == topk
        and buffer.num_max_tokens_per_rank >= num_tokens
    ):
        return buffer
    capacity = 1 << (max(num_tokens, 1) - 1).bit_length()
    if compatible:
        capacity = max(capacity, buffer.num_max_tokens_per_rank)
    buffer = buffer_type(
        group=group,
        num_max_tokens_per_rank=capacity,
        hidden=hidden,
        num_topk=topk,
        combine_reduce_type=combine_reduce_type,
        dispatch_scale_dtype=scale_dtype,
        dispatch_group_size=group_size,
    )
    _moe_sp_buffers[key] = buffer
    return buffer


def allgather_local_permute_fusion_with_scale(
    hidden_shard: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    scale: torch.Tensor,
    group: Optional[ProcessGroup] = None,
    *,
    combine_reduce_type: torch.dtype = torch.bfloat16,
    sp_buffer=None,
    ep_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, MoeDispatchHandle]:
    """Gather equal-sized shards and group quantized rows/scales by expert.

    FP4 inputs use ``float4_e2m1fn_x2`` so the logical hidden size is explicit.
    Invalid expert IDs (including -1) are dropped; unused output rows are zero
    on the PyTorch path and must not be consumed on either backend. All ranks
    must use the same shapes and backend policy. ``sp_buffer`` is a legacy
    override; normally this module creates and reuses the buffer internally.
    Callers provide rank-2, same-device inputs with matching token counts and
    matching ``[tokens, topk]`` routing IDs and weights. Routing is retained
    independently per handle; dispatch and combine use the same current stream
    and collective order on every rank.
    An explicit ``sp_buffer`` must have ``num_topk == topk_idx.shape[1]``:
    DeepSymm slices its internal routing buffers without compacting columns.

    All ranks must share the same expert ID namespace. Pass the actual expert
    parallel size as ``ep_size``; sizes greater than one are unsupported and
    raise before communication, since rank-local IDs cannot be gathered safely.
    """
    if ep_size > 1:
        raise RuntimeError(
            "allgather_local_permute_fusion_with_scale: SP + EP is not supported; "
            "gathered topk_idx must use the same expert IDs on every rank"
        )
    group = group if group is not None else dist.group.WORLD
    if group is None:
        raise ValueError("A process group must be initialized before MoE collectives")
    num_tokens, hidden = hidden_shard.shape
    topk = topk_idx.shape[1]
    if hidden_shard.dtype == torch.float4_e2m1fn_x2:
        hidden *= 2
    if scale.shape[1] <= 0 or hidden % scale.shape[1]:
        raise ValueError("MoE scale columns must divide the logical hidden size")
    world_size = dist.get_world_size(group)
    capturing = hidden_shard.is_xpu and torch.xpu.is_current_stream_capturing()
    buffer = None if capturing or _use_deepsymm is False else sp_buffer
    if (
        buffer is None
        and hidden_shard.is_xpu
        and world_size > 1
        and num_tokens > 0
        and num_experts <= _DEEPSYMM_MOE_MAX_EXPERTS
        and combine_reduce_type in (torch.float16, torch.bfloat16)
        and not capturing
    ):
        buffer_type = _resolve_deepsymm_moe()
        if buffer_type is not None:
            with torch.xpu.device(hidden_shard.device):
                buffer = _get_moe_sp_buffer(
                    buffer_type,
                    group,
                    hidden_shard.device,
                    num_tokens,
                    hidden,
                    topk,
                    scale.dtype,
                    hidden // scale.shape[1],
                    combine_reduce_type,
                )
    if buffer is not None:
        if sp_buffer is not None and (
            buffer.hidden != hidden
            or buffer.num_topk != topk
            or buffer.num_max_tokens_per_rank < num_tokens
            or buffer.scale_cols != scale.shape[1]
            or buffer.num_ranks != world_size
            or buffer.group != group
            or buffer.scale_dtype != scale.dtype
            or buffer.combine_reduce_type != combine_reduce_type
        ):
            raise ValueError("sp_buffer configuration does not fit the MoE dispatch")
        remapped = hidden_shard.new_empty(
            (num_tokens * world_size * topk, hidden_shard.shape[1])
        )
        remapped, remapped_scale, backend_handle = (
            buffer.allgather_local_permute_fusion_with_scale(
                hidden_shard=hidden_shard.contiguous(),
                topk_idx=topk_idx.to(torch.int32).contiguous(),
                topk_weights=topk_weights.float().contiguous(),
                num_experts=num_experts,
                remap_hidden_states=remapped,
                scale=scale.contiguous(),
            )
        )
        routing_fields = (
            "scatter_idx",
            "global_topk_weights",
            "global_topk_idx",
            "abs_scatter_idx",
        )
        routing = torch.stack(
            [getattr(backend_handle, name).view(torch.uint8) for name in routing_fields]
        )
        backend_handle = replace(
            backend_handle,
            **{
                name: routing[index].view(getattr(backend_handle, name).dtype)
                for index, name in enumerate(routing_fields)
            },
            rows_per_expert=backend_handle.rows_per_expert.clone(),
            global_scale=(
                backend_handle.global_scale.clone()
                if backend_handle.global_scale is not None
                else None
            ),
        )
        handle = MoeDispatchHandle(
            backend_handle.rows_per_expert,
            group,
            num_tokens,
            hidden,
            combine_reduce_type,
            buffer=buffer,
            backend_handle=backend_handle,
        )
        return remapped, remapped_scale, handle

    gathered = _all_gather_mxfp8_tensor(hidden_shard, 0, group)
    gathered_scale = _all_gather_mxfp8_tensor(scale, 0, group)
    ids = _all_gather_mxfp8_tensor(topk_idx.to(torch.int64), 0, group).reshape(-1)
    weights = _all_gather_mxfp8_tensor(topk_weights.float(), 0, group)
    if world_size == 1:
        weights = weights.clone()
    valid = (ids >= 0) & (ids < num_experts)
    experts = torch.where(valid, ids, num_experts)
    order = torch.argsort(experts, stable=True)
    sorted_valid = valid.index_select(0, order)
    source_rows = order // topk
    remapped_bytes = (
        gathered.contiguous().view(torch.uint8).index_select(0, source_rows)
    )
    remapped_bytes.masked_fill_(~sorted_valid.unsqueeze(1), 0)
    remapped = remapped_bytes.view(hidden_shard.dtype)
    scale_bytes = (
        gathered_scale.contiguous().view(torch.uint8).index_select(0, source_rows)
    )
    scale_bytes.masked_fill_(~sorted_valid.unsqueeze(1), 0)
    remapped_scale = scale_bytes.view(scale.dtype)
    rows_per_expert = torch.zeros(num_experts, dtype=torch.int32, device=ids.device)
    rows_per_expert.scatter_add_(
        0, ids.clamp(0, num_experts - 1), valid.to(torch.int32)
    )
    row_map = torch.empty_like(order)
    row_map.scatter_(0, order, torch.arange(order.numel(), device=ids.device))
    row_map = torch.where(valid, row_map, -1).view_as(weights)
    handle = MoeDispatchHandle(
        rows_per_expert,
        group,
        num_tokens,
        hidden,
        combine_reduce_type,
        row_map=row_map,
        topk_weights=weights,
    )
    return remapped, remapped_scale, handle


def unpermute_reducescatter_fusion(
    expert_output: torch.Tensor,
    handle: MoeDispatchHandle,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Weight expert rows, restore token order and sum-scatter into ``output``.

    Callers provide expert rows with the dispatched hidden size. A supplied
    output is contiguous ``[local_tokens, hidden]`` in the handle's reduction
    dtype, on the same device as the expert rows.
    """
    if output is None:
        output = expert_output.new_empty(
            (handle.num_tokens_per_rank, handle.hidden),
            dtype=handle.combine_reduce_type,
        )
    if not output.is_contiguous():
        raise ValueError("MoE output must be contiguous")
    if handle.buffer is not None:
        handle.buffer.unpermute_reducescatter_fusion(
            expert_output=expert_output, handle=handle.backend_handle, output=output
        )
        return output
    row_map = handle.row_map
    weights = handle.topk_weights
    assert row_map is not None and weights is not None
    if expert_output.shape[0] == 0:
        combined = output.new_zeros((row_map.shape[0], handle.hidden))
    else:
        combined = torch.zeros(
            (row_map.shape[0], handle.hidden),
            dtype=torch.float32,
            device=expert_output.device,
        )
        for slot in range(row_map.shape[1]):
            rows = row_map[:, slot]
            valid = rows >= 0
            routed = expert_output.index_select(0, rows.clamp(min=0)).float()
            routed.masked_fill_(~valid.unsqueeze(-1), 0)
            route_weights = torch.where(valid, weights[:, slot], 0)
            combined.addcmul_(routed, route_weights.unsqueeze(-1))
        combined = combined.to(output.dtype)
    return reduce_scatter(output, combined, handle.group)


def all_gather(
    input: torch.Tensor, group: Optional[ProcessGroup] = None
) -> torch.Tensor:
    """Gather equal-sized sequence shards along dimension zero using PyTorch."""
    return _all_gather_mxfp8_tensor(input, 0, group)


def fused_all_gather_matmul(
    input: torch.Tensor,
    weight: torch.Tensor,
    gather_dim: int = 0,
    group: Optional[ProcessGroup] = None,
) -> torch.Tensor:
    """Gather sequence shards, then compute ``gathered @ weight.T``.

    Returns only the matmul output, never the gathered input or an output list.
    """
    operation = _resolve_deepsymm_async_tp("fused_all_gather_matmul")
    input = input.contiguous()
    if operation is not None:
        return operation(
            A_shard=input,
            B=weight.t(),
            gather_dim=gather_dim,
            group_name=_group_name(group),
        )
    from torch.distributed import _symmetric_memory  # noqa: F401

    _, mm_outputs = torch.ops.symm_mem.fused_all_gather_matmul(
        input,
        [weight.t()],
        gather_dim=gather_dim,
        group_name=_group_name(group),
    )
    return mm_outputs[0]


def fused_matmul_reduce_scatter(
    input: torch.Tensor,
    weight: torch.Tensor,
    reduce_op: str = "sum",
    scatter_dim: int = 0,
    group: Optional[ProcessGroup] = None,
) -> torch.Tensor:
    """Compute ``input @ weight.T`` and reduce-scatter along ``scatter_dim``."""
    if reduce_op not in ("sum", "avg"):
        raise ValueError(f"reduce_op must be 'sum' or 'avg', got {reduce_op!r}")
    operation = _resolve_deepsymm_async_tp("fused_matmul_reduce_scatter")
    input = input.contiguous()
    if operation is not None:
        return operation(
            A=input,
            B=weight.t(),
            reduce_op=reduce_op,
            scatter_dim=scatter_dim,
            group_name=_group_name(group),
        )
    from torch.distributed import _symmetric_memory  # noqa: F401

    return torch.ops.symm_mem.fused_matmul_reduce_scatter(
        input,
        weight.t(),
        reduce_op,
        scatter_dim=scatter_dim,
        group_name=_group_name(group),
    )


def _all_gather_mxfp8_tensor(
    input: torch.Tensor, dim: int, group: Optional[ProcessGroup]
) -> torch.Tensor:
    """Gather raw bytes so the collective need not support FP8/E8M0 dtypes."""
    world_size = dist.get_world_size(group)
    input = input.contiguous()
    if world_size == 1:
        return input
    payload = input.view(torch.uint8)
    shards = [torch.empty_like(payload) for _ in range(world_size)]
    dist.all_gather(shards, payload, group=group)
    return torch.cat(shards, dim=dim).view(input.dtype)


def _mxfp8_scaled_mm(
    input: torch.Tensor,
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    weight_scale_native: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Use XPU's native MXFP8 matmul with unpadded, unswizzled E8M0 scales."""
    if weight_scale_native is None:
        weight_scale_native = weight_scale.t().contiguous()
    elif (
        weight_scale_native.shape != (weight.shape[1] // 32, weight.shape[0])
        or weight_scale_native.dtype != weight_scale.dtype
        or weight_scale_native.device != weight_scale.device
        or not weight_scale_native.is_contiguous()
    ):
        raise ValueError(
            "weight_scale_native must be contiguous [in_features / 32, out_features] "
            "with the same dtype and device as weight_scale"
        )
    output = torch._scaled_mm(
        input.reshape(-1, input.shape[-1]),
        weight.t(),
        scale_a=input_scale.reshape(-1, input.shape[-1] // 32).contiguous(),
        scale_b=weight_scale_native,
        out_dtype=out_dtype,
    )
    return output.view(*input.shape[:-1], weight.shape[0])


def fused_all_gather_scaled_matmul_v2(
    input: torch.Tensor,
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    gather_dim: int = 0,
    group: Optional[ProcessGroup] = None,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    weight_scale_native: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """MXFP8 all-gather + matmul with E8M0 scales over 1x32 blocks.

    Inputs must already be quantized. ``weight_scale`` is the backend-ready
    scale layout for ``weight.T`` (SGLang's ``weight_scale_sp``), not the raw
    weight scales: contiguous ``[out_features, in_features / 32]`` E8M0.
    Quantization and scale packing remain the caller's job. The PyTorch
    fallback gathers quantized inputs and their scales before scaled matmul.

    To avoid a per-call scale copy on the PyTorch fallback, prepare
    ``weight_scale_native = weight_scale.t().contiguous()`` once at load time.
    It must be contiguous ``[in_features / 32, out_features]`` with the same
    dtype and device as ``weight_scale``; regenerate it if the scales change.
    DeepSymm ignores this optional tensor and still uses ``weight_scale``.
    """
    operation = _resolve_deepsymm_async_tp("fused_all_gather_scaled_matmul_v2")
    input = input.contiguous()
    if operation is not None:
        from deep_symm.async_tp import ScalingType

        return operation(
            A_shard=input,
            B=weight.t(),
            A_scale=input_scale,
            B_scale=weight_scale,
            recipe_a=ScalingType.BlockWise1x32,
            recipe_b=ScalingType.BlockWise1x32,
            gather_dim=gather_dim,
            group_name=_group_name(group),
            out_dtype=out_dtype,
        )

    input_scale = input_scale.reshape(*input.shape[:-1], input.shape[-1] // 32)
    gathered = _all_gather_mxfp8_tensor(input, gather_dim, group)
    gathered_scale = _all_gather_mxfp8_tensor(input_scale, gather_dim, group)
    return _mxfp8_scaled_mm(
        gathered,
        weight,
        gathered_scale,
        weight_scale,
        out_dtype,
        weight_scale_native=weight_scale_native,
    )


def fused_scaled_matmul_v2_reduce_scatter(
    input: torch.Tensor,
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    reduce_op: str = "sum",
    scatter_dim: int = 0,
    group: Optional[ProcessGroup] = None,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    weight_scale_native: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """MXFP8 matmul + reduce-scatter, with scales as in the gather wrapper.

    The PyTorch fallback computes the local scaled matmul in ``out_dtype``,
    reduces its partial outputs in FP32, then casts back to ``out_dtype``;
    it does not overlap communication and computation.

    ``weight_scale_native`` optionally supplies the pretransposed contiguous
    scales for the PyTorch fallback, as in ``fused_all_gather_scaled_matmul_v2``.
    DeepSymm continues to use ``weight_scale`` unchanged.
    """
    if reduce_op not in ("sum", "avg"):
        raise ValueError(f"reduce_op must be 'sum' or 'avg', got {reduce_op!r}")
    operation = _resolve_deepsymm_async_tp("fused_scaled_matmul_v2_reduce_scatter")
    input = input.contiguous()
    if operation is not None:
        from deep_symm.async_tp import ScalingType

        return operation(
            A=input,
            B=weight.t(),
            A_scale=input_scale,
            B_scale=weight_scale,
            recipe_a=ScalingType.BlockWise1x32,
            recipe_b=ScalingType.BlockWise1x32,
            reduce_op=reduce_op,
            orig_scatter_dim=scatter_dim,
            scatter_dim_after_maybe_reshape=scatter_dim,
            group_name=_group_name(group),
            output_shape=[*input.shape[:-1], weight.shape[0]],
            out_dtype=out_dtype,
        )

    full = _mxfp8_scaled_mm(
        input,
        weight,
        input_scale,
        weight_scale,
        out_dtype,
        weight_scale_native=weight_scale_native,
    )
    world_size = dist.get_world_size(group)
    if world_size == 1:
        return full
    full = full.float().movedim(scatter_dim, 0).contiguous()
    if full.shape[0] % world_size:
        raise ValueError("scatter dimension must be divisible by the group size")
    output = full.new_empty((full.shape[0] // world_size, *full.shape[1:]))
    dist.reduce_scatter_tensor(
        output,
        full,
        op=dist.ReduceOp.SUM if reduce_op == "sum" else dist.ReduceOp.AVG,
        group=group,
    )
    return output.movedim(0, scatter_dim).to(out_dtype)


_use_rs = False
_use_rs_fp8 = False
_push_reduce_scatter: Optional[Callable[..., torch.Tensor]] = None
_CAP_SYS_PTRACE = 19


def _has_cap_sys_ptrace() -> bool:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("CapEff:"):
                    return bool((int(line.split()[1], 16) >> _CAP_SYS_PTRACE) & 1)
    except (OSError, ValueError):
        pass
    return False


def deepsymm_reduce_scatter_supported() -> bool:
    """Whether DeepSymm's reduce-scatter can run here: ``deep_symm`` with
    ``push_reduce_scatter`` is installed and the process has CAP_SYS_PTRACE,
    which the symmetric-memory IPC (``pidfd_getfd``) needs in a container. Both
    are the same on every rank of a node, so every rank decides the same way."""
    try:
        from deep_symm.collectives import push_reduce_scatter  # noqa: F401
    except ImportError:
        return False
    return _has_cap_sys_ptrace()


def set_deepsymm_reduce_scatter(enabled: bool, fp8: Optional[bool] = None) -> None:
    """Send ``reduce_scatter`` to DeepSymm (and, with ``fp8``, push e4m3 blocks);
    off by default. Every rank of a group must make the same choice."""
    global _use_rs, _use_rs_fp8, _push_reduce_scatter
    _use_rs = enabled
    if fp8 is not None:
        _use_rs_fp8 = fp8
    _push_reduce_scatter = None


def _uses_fp8_reduce_scatter(input: torch.Tensor) -> bool:
    return (
        _use_rs_fp8
        and input.dtype in (torch.bfloat16, torch.float16)
        and input.dim() == 2
        and input.shape[1] % 128 == 0
    )


def uses_deepsymm_reduce_scatter(
    output: torch.Tensor, input: torch.Tensor, group: Optional[ProcessGroup] = None
) -> bool:
    """Whether ``reduce_scatter(output, input, group)`` runs on DeepSymm."""
    global _push_reduce_scatter
    if not _use_rs:
        return False
    world_size = dist.get_world_size(group)
    if not (
        world_size > 1
        and input.is_xpu
        and input.dtype in _DEEPSYMM_DTYPES
        and input.is_contiguous()
        and output.is_contiguous()
        and input.dim() >= 1
        and input.shape[0] % world_size == 0
        and output.shape[0] * world_size == input.shape[0]
        and output.shape[1:] == input.shape[1:]
        # Per-call host state (workspace, barrier channels) is not replayable.
        and not torch.xpu.is_current_stream_capturing()
    ):
        return False
    if _push_reduce_scatter is None:
        try:
            from deep_symm.collectives import push_reduce_scatter
        except ImportError as exc:
            raise ImportError(
                "DeepSymm reduce-scatter requires the deep_symm package "
                "(applications.ai.gpu.deepsymm) with push_reduce_scatter."
            ) from exc
        _push_reduce_scatter = push_reduce_scatter
    return True


def fp8_reduce_scatter_enabled(group: Optional[ProcessGroup] = None) -> bool:
    """Whether a contiguous bf16 / fp16 ``[world * rows, H]`` (H a multiple of 128)
    reduce-scatter on ``group`` pushes e4m3 blocks; callers that write those
    blocks themselves (``fp8_push_reduce_scatter_quantized``) check this first."""
    return (
        _use_rs
        and _use_rs_fp8
        and dist.get_world_size(group) > 1
        and not torch.xpu.is_current_stream_capturing()
    )


def reduce_scatter(
    output: torch.Tensor, input: torch.Tensor, group: Optional[ProcessGroup] = None
) -> torch.Tensor:
    """Sum ``input`` across ``group`` and write this rank's block of rows (dim 0)
    into ``output``, as ``torch.distributed.reduce_scatter_tensor``."""
    if uses_deepsymm_reduce_scatter(output, input, group):
        if _uses_fp8_reduce_scatter(input):
            from sgl_kernel.fp8_reduce_scatter import fp8_push_reduce_scatter

            return fp8_push_reduce_scatter(
                input, group if group is not None else dist.group.WORLD, output
            )
        _push_reduce_scatter(input, group, output)
        return output
    dist.reduce_scatter_tensor(output, input, group=group)
    return output
