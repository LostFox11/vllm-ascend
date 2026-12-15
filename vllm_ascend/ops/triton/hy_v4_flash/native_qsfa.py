# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sink-aware QSFA for the native HY4 attention adapter."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.ops.triton.hy_v4_flash import attention_ops
from vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention import attend_compact_c8 as _stock_compact_attention
from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import c8_sparse_attention as _stock_sparse_attention

_SPARSE_WIDTH = 2048
_QUANT_PER_TILE, _SPARSE_INDICES_ONLY, _MLA_ABSORB, _COMBINED_SCALE = 2, 0, 2, 1


def install_native_qsfa() -> None:
    """Select native QSFA in the shared HY4 P/D entry points."""
    attention_ops.c8_sparse_attention = _c8_sparse_attention
    attention_ops.attend_compact_c8 = _attend_compact_c8


def _c8_sparse_attention(
    query: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor, sink: torch.Tensor, scale: float, **layout
) -> torch.Tensor:
    """Run CANN sparse MLA with one packed C8 tensor as both key and value."""
    if _use_hy4_qsfa(query, kv, indices, sink, layout):
        context, _, _ = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
            query,
            kv,
            kv,
            indices,
            scale,
            key_quant_mode=_QUANT_PER_TILE,
            value_quant_mode=_QUANT_PER_TILE,
            sparse_mode=_SPARSE_INDICES_ONLY,
            attention_mode=_MLA_ABSORB,
            quant_scale_repo_mode=_COMBINED_SCALE,
            tile_size=128,
            rope_head_dim=64,
            sinks=sink,
            **layout,
        )
        return context

    return _stock_sparse_attention(query, kv, indices, sink, scale, **layout)


def _use_hy4_qsfa(query, kv, indices, sink, layout):
    # Route only shapes covered by the vLLM-Ascend kernel. The stock CANN
    # operator still handles short Prefill, paged KV, and other head counts.
    if not (
        query.device.type == "npu"
        and query.dtype == torch.bfloat16
        and kv.dtype == torch.float8_e4m3fn
        and indices.dtype == torch.int32
        and sink.dtype == torch.float32
        and query.ndim == kv.ndim == 4
        and query.shape[-2:] == (32, 576)
        and kv.shape[-2:] == (1, 656)
        and sink.shape == (32,)
        and layout.get("layout_query") == "BSND"
        and layout.get("layout_kv") == "BSND"
        and layout.get("sparse_block_size", 1) == 1
        and layout.get("block_table") is None
        and layout.get("actual_seq_lengths_query") is None
    ):
        return False

    batch, rows = query.shape[:2]
    if kv.shape[0] != batch or indices.shape != (batch, rows, 1, 2048) or not is_950():
        return False

    lengths = layout.get("actual_seq_lengths_kv")
    if lengths is None:
        return batch == 1 and 512 <= rows <= 8192 and 2048 <= kv.shape[1] <= 2**31 - 1
    return rows == 1 and 0 < batch <= 768 and kv.shape[1] == 2048 and lengths.shape == (batch,) and lengths.dtype == torch.int32


@triton.jit
def _sparse_metadata_kernel(
    selected, lengths, used_lengths, indices, row_stride: tl.constexpr, column_stride: tl.constexpr, width: tl.constexpr
):
    row = tl.program_id(0)
    lane = tl.arange(0, width)
    current = tl.load(selected + row * row_stride + lane * column_stride)
    valid = current >= 0
    length = tl.sum(valid.to(tl.int32), 0)
    tl.store(lengths + row, length)
    # The staged KV retains the physical slot for each candidate, including holes.
    tl.store(used_lengths + row, tl.where(length > 0, width, 1))
    tl.store(indices + row * width + lane, tl.where(valid, lane, -1))


def _sparse_metadata(selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = selected.shape[0]
    lengths = torch.empty(rows, dtype=torch.int32, device=selected.device)
    used_lengths = torch.empty_like(lengths)
    indices = torch.empty((rows, 1, 1, _SPARSE_WIDTH), dtype=torch.int32, device=selected.device)
    _sparse_metadata_kernel[(rows,)](
        selected, lengths, used_lengths, indices, *selected.stride(), _SPARSE_WIDTH, num_warps=4
    )
    return lengths, used_lengths, indices


def _attend_compact_c8(query, packed, selected, sink, scale, *, fuse_metadata=False, prepared_metadata=None):
    """Treat each verification slot as one independent sparse-attention batch."""
    queries, heads, _ = query.shape
    width = selected.shape[-1]
    if (heads, width) != (32, _SPARSE_WIDTH):
        return _stock_compact_attention(
            query, packed, selected, sink, scale, fuse_metadata=fuse_metadata, prepared_metadata=prepared_metadata
        )
    if prepared_metadata is not None:
        lengths, used_lengths, indices = prepared_metadata
    elif fuse_metadata:
        lengths, used_lengths, indices = _sparse_metadata(selected)
    else:
        lengths = (selected >= 0).sum(dim=-1, dtype=torch.int32)
        used_lengths = torch.where(lengths > 0, width, 1)
        indices = torch.arange(width, device=query.device, dtype=torch.int32)
        indices = indices.view(1, 1, 1, width).expand(queries, 1, 1, width).contiguous()
        indices.masked_fill_(selected[:, None, None] < 0, -1)
    kv = packed.view(queries, width, 1, C8_ROW_BYTES).view(torch.float8_e4m3fn)
    context = _c8_sparse_attention(
        query.view(queries, 1, heads, 576),
        kv,
        indices,
        sink.contiguous(),
        scale,
        actual_seq_lengths_kv=used_lengths,
        layout_query="BSND",
        layout_kv="BSND",
    )
    return context[:, 0].masked_fill(lengths[:, None, None] == 0, 0)
