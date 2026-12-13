# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash gather packed c8 rows."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES


@triton.jit
def _gather_packed_c8_rows(
    cache,
    table,
    positions,
    output,
    ROWS: tl.constexpr,
    ROWS_PER_REQUEST: tl.constexpr,
    CACHE_ROW_STRIDE: tl.constexpr,
    CACHE_COLUMN_STRIDE: tl.constexpr,
    TABLE_ROW_STRIDE: tl.constexpr,
    TABLE_COLUMN_STRIDE: tl.constexpr,
    POSITION_ROW_STRIDE: tl.constexpr,
    POSITION_COLUMN_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    FIELD_BYTES: tl.constexpr,
    ROW_TILE: tl.constexpr,
    COLUMN_TILE: tl.constexpr,
):
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    column = tl.arange(0, COLUMN_TILE)
    request = row // ROWS_PER_REQUEST
    offset = row % ROWS_PER_REQUEST
    position = tl.load(
        positions + request * POSITION_ROW_STRIDE + offset * POSITION_COLUMN_STRIDE,
        row < ROWS,
        other=0,
    )
    # Match the caller's clamp before page lookup, including padded candidates.
    position = tl.maximum(position, 0).to(tl.int64)
    page = position // BLOCK_SIZE
    block = tl.load(
        table + request * TABLE_ROW_STRIDE + page * TABLE_COLUMN_STRIDE,
        row < ROWS,
        other=0,
    ).to(tl.int64)
    slot = block * BLOCK_SIZE + position % BLOCK_SIZE
    live = (row[:, None] < ROWS) & (column[None, :] < FIELD_BYTES)
    value = tl.load(
        cache + slot[:, None] * CACHE_ROW_STRIDE + column[None, :] * CACHE_COLUMN_STRIDE,
        live,
        other=0,
    )
    tl.store(output + row[:, None] * FIELD_BYTES + column[None, :], value, live)


def gather_packed_c8_rows(cache, table, block_size, positions):
    """Copy CANN's raw C8 field directly from paged rows into its final layout."""
    batch = 1 if table.ndim == 1 else positions.shape[0]
    selected = positions.reshape(batch, -1)
    output = torch.empty((*positions.shape, C8_ROW_BYTES), device=cache.device, dtype=cache.dtype)
    row_tile = 64
    _gather_packed_c8_rows[(triton.cdiv(selected.numel(), row_tile),)](
        cache,
        table,
        selected,
        output,
        selected.numel(),
        selected.shape[1],
        *cache.stride(),
        0 if table.ndim == 1 else table.stride(0),
        table.stride(-1),
        *selected.stride(),
        block_size,
        C8_ROW_BYTES,
        row_tile,
        triton.next_power_of_2(C8_ROW_BYTES),
        num_warps=4,
    )
    return output
