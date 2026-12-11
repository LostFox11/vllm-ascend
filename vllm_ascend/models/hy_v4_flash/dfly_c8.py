# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Paged C8 attention for HY4 DFly draft queries."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

from .cache import write_c8_rows


@triton.jit
def _merge_attention_partitions(
    history,
    history_max,
    history_sum,
    history_live,
    local,
    local_max,
    local_sum,
    local_live,
    sinks,
    output,
    rows: tl.constexpr,
    heads: tl.constexpr,
    value_dim: tl.constexpr,
    tile: tl.constexpr,
):
    row = tl.program_id(0) * tile + tl.arange(0, tile)
    col = tl.arange(0, value_dim)
    valid = row < rows
    h_live = tl.load(history_live + row // heads, valid, 0).to(tl.int1)
    l_live = tl.load(local_live + row // heads, valid, 0).to(tl.int1)
    h_max = tl.load(history_max + row, h_live, -float("inf"))
    l_max = tl.load(local_max + row, l_live, -float("inf"))
    h_sum = tl.load(history_sum + row, h_live, 0.0)
    l_sum = tl.load(local_sum + row, l_live, 0.0)
    # A finite sink keeps the normalization defined when both partitions are empty.
    sink = tl.load(sinks + row % heads, h_live | l_live, 0.0)
    peak = tl.maximum(tl.maximum(h_max, l_max), sink)
    h_weight = h_sum * tl.exp(h_max - peak)
    l_weight = l_sum * tl.exp(l_max - peak)
    total = h_weight + l_weight + tl.exp(sink - peak)
    index = row[:, None] * value_dim + col[None, :]
    history_values = tl.load(history + index, h_live[:, None], 0.0).to(tl.float32)
    local_values = tl.load(local + index, l_live[:, None], 0.0).to(tl.float32)
    value = (history_values * h_weight[:, None] + local_values * l_weight[:, None]) / total[:, None]
    tl.store(output + index, value, valid[:, None])


@triton.jit
def _prepare_partitioned_c8_metadata(
    selected,
    positions,
    block_table,
    indices,
    tables,
    lengths,
    history_live,
    local_live,
    slots,
    scratch_first_page: tl.constexpr,
    block_size: tl.constexpr,
    position_stride: tl.constexpr,
    table_stride: tl.constexpr,
    table_column_stride: tl.constexpr,
    table_width: tl.constexpr,
    batch: tl.constexpr,
    queries: tl.constexpr,
    candidates: tl.constexpr,
    index_width: tl.constexpr,
    index_tile: tl.constexpr,
    table_tile: tl.constexpr,
):
    # Recalled history is shared across a request, followed by its causal draft slots.
    request = tl.program_id(0)
    cols = tl.arange(0, index_tile)
    first = request * queries
    count = batch * queries
    anchor = tl.load(positions + request * position_stride).to(tl.int32)
    position = tl.load(selected + first * candidates + cols, cols < candidates - queries, -1).to(tl.int32)
    valid = (position >= 0) & (position < anchor)
    rank = tl.cumsum(valid.to(tl.int32), axis=0)
    size = tl.sum(valid.to(tl.int32), axis=0)
    order = tl.where(valid, rank - 1, size + cols - rank)
    if table_tile:
        table_cols = tl.arange(0, table_tile)
        history_page = tl.load(
            block_table + request * table_stride + table_cols * table_column_stride,
            table_cols < table_width,
            0,
        )
    scratch_page = scratch_first_page + request
    for offset in tl.static_range(queries):
        row = first + offset
        local_row = count + row
        local = selected + row * candidates + candidates - queries
        local_position = tl.load(local + cols, cols < queries, -1)
        tl.store(indices + row * index_width + order, tl.where(valid, position, -1), cols < index_width)
        tl.store(indices + local_row * index_width + cols, tl.where(local_position >= 0, cols, -1), cols < index_width)
        if table_tile:
            tl.store(tables + row * table_width + table_cols, history_page, table_cols < table_width)
            tl.store(tables + local_row * table_width + table_cols, scratch_page, table_cols < table_width)
        tl.store(lengths + row, tl.maximum(tl.maximum(anchor, size), 1))
        tl.store(lengths + local_row, queries)
        tl.store(history_live + row, size > 0)
        tl.store(local_live + row, tl.load(local) >= 0)
        tl.store(slots + row, scratch_page.to(tl.int64) * block_size + offset)


@triton.jit
def _copy_partitioned_c8_block_tables(
    block_table,
    tables,
    scratch_first_page: tl.constexpr,
    table_stride: tl.constexpr,
    table_column_stride: tl.constexpr,
    table_width: tl.constexpr,
    batch: tl.constexpr,
    queries: tl.constexpr,
    tile: tl.constexpr,
):
    request = tl.program_id(0)
    cols = tl.program_id(1) * tile + tl.arange(0, tile)
    live = cols < table_width
    history_page = tl.load(block_table + request * table_stride + cols * table_column_stride, live, 0)
    scratch_page = scratch_first_page + request
    for offset in tl.static_range(queries):
        row = request * queries + offset
        tl.store(tables + row * table_width + cols, history_page, live)
        tl.store(tables + (batch * queries + row) * table_width + cols, scratch_page, live)


def draft_paged_c8_attention(
    query,
    cache,
    block_table,
    block_size,
    scratch_first_page,
    payload,
    rope,
    scales,
    positions,
    selected,
    sink,
    scale,
):
    """Attend to target pages and local draft rows with one batched QSFA call."""
    batch, queries, candidates = selected.shape
    count, heads, _ = query.shape
    index_width = triton.cdiv(max(candidates - queries, queries), SFA_QSFA_TILE_SIZE) * SFA_QSFA_TILE_SIZE
    table_width = block_table.shape[1]
    indices = torch.empty((2 * count, 1, 1, index_width), dtype=torch.int32, device=query.device)
    tables = torch.empty((2 * count, table_width), dtype=torch.int32, device=query.device)
    lengths = torch.empty(2 * count, dtype=torch.int32, device=query.device)
    history_live = torch.empty(count, dtype=torch.bool, device=query.device)
    local_live = torch.empty_like(history_live)
    slots = torch.empty(count, dtype=torch.int64, device=query.device)
    table_tile = triton.next_power_of_2(table_width)
    if table_tile > SFA_QSFA_TILE_SIZE:
        _copy_partitioned_c8_block_tables[(batch, triton.cdiv(table_width, SFA_QSFA_TILE_SIZE))](
            block_table,
            tables,
            scratch_first_page,
            block_table.stride(0),
            block_table.stride(1),
            table_width,
            batch,
            queries,
            SFA_QSFA_TILE_SIZE,
        )
        table_tile = 0
    _prepare_partitioned_c8_metadata[(batch,)](
        selected.contiguous(),
        positions,
        block_table,
        indices,
        tables,
        lengths,
        history_live,
        local_live,
        slots,
        scratch_first_page,
        block_size,
        positions.stride(0),
        block_table.stride(0),
        block_table.stride(1),
        table_width,
        batch,
        queries,
        candidates,
        index_width,
        triton.next_power_of_2(index_width),
        table_tile,
    )

    write_c8_rows(cache, slots, payload, rope, scales)
    packed = cache[: (scratch_first_page + batch) * block_size]
    packed = packed.view(-1, block_size, 1, C8_ROW_BYTES).view(payload.dtype)
    # Both partitions read the same paged C8 allocation. Batched rows share
    # the operator launch while retaining independent softmax statistics.
    partitions = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
        torch.cat((query, query))[:, None],
        packed,
        packed,
        indices,
        scale,
        key_quant_mode=2,
        value_quant_mode=2,
        sparse_mode=0,
        attention_mode=2,
        quant_scale_repo_mode=1,
        return_softmax_lse=True,
        layout_query="BSND",
        layout_kv="PA_BSND",
        block_table=tables,
        actual_seq_lengths_kv=lengths,
    )

    history = tuple(tensor[:count] for tensor in partitions)
    local = tuple(tensor[count:] for tensor in partitions)
    value_dim = partitions[0].shape[-1]
    out = query.new_empty((count, heads, value_dim))
    tile = 8
    _merge_attention_partitions[(triton.cdiv(count * heads, tile),)](
        *history,
        history_live,
        *local,
        local_live,
        sink,
        out,
        count * heads,
        heads,
        value_dim,
        tile,
    )
    return out
