# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash gather c8 rows."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.ops.triton.hy_v4_flash.c8_layout import (
    _LATENT,
    _ROPE,
    _ROWS_PER_PROGRAM,
    _decode_e4m3fn,
    cache_slots,
    dequantize_c8_rows,
)


@triton.jit(do_not_specialize=["count"])
def _read_c8_rows(
    cache,
    rope_cache,
    scale_cache,
    block_table,
    positions,
    output,
    count,
    ROW_BYTES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    LATENT: tl.constexpr,
    ROPE: tl.constexpr,
    SCALE_TILE: tl.constexpr,
    ROWS: tl.constexpr,
    TABLE_ROW_STRIDE: tl.constexpr = 0,
    TABLE_COLUMN_STRIDE: tl.constexpr = 1,
    POSITIONS_PER_REQUEST: tl.constexpr = 1,
    value_output=None,
):
    i = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    in_bounds = i < count
    if positions is None:
        position = i
        live = in_bounds
    else:
        position = tl.load(positions + i, in_bounds, -1)
        live = in_bounds & (position >= 0)
    table_offset = (position // PAGE_SIZE) * TABLE_COLUMN_STRIDE
    if TABLE_ROW_STRIDE:
        table_offset += (i // POSITIONS_PER_REQUEST) * TABLE_ROW_STRIDE
    page = tl.load(block_table + table_offset, live, 0).to(tl.int64)
    slot = page * PAGE_SIZE + position % PAGE_SIZE
    lane = tl.arange(0, LATENT)
    bits = tl.load(cache + slot[:, None] * ROW_BYTES + lane[None, :], live[:, None], 0)
    groups = tl.arange(0, LATENT // SCALE_TILE)
    scale = tl.load(
        scale_cache + slot[:, None] * (ROW_BYTES // 4) + (LATENT + 2 * ROPE) // 4 + groups[None, :],
        live[:, None],
        0.0,
    )
    # Read each scale once and broadcast it in the vector buffer to its 128 values.
    value = _decode_e4m3fn(bits).reshape((ROWS, LATENT // SCALE_TILE, SCALE_TILE))
    latent = (value * scale[:, :, None]).reshape((ROWS, LATENT))
    if value_output is not None:
        latent = latent.to(output.dtype.element_ty)
    dst = i[:, None] * (LATENT + ROPE)
    tl.store(output + dst + lane[None, :], latent, in_bounds[:, None])
    if value_output is not None:
        tl.store(value_output + i[:, None] * LATENT + lane[None, :], latent, in_bounds[:, None])
    r = tl.arange(0, ROPE)
    rope = tl.load(rope_cache + slot[:, None] * (ROW_BYTES // 2) + LATENT // 2 + r[None, :], live[:, None], 0.0)
    if value_output is None:
        rope = rope.to(tl.float32)
    tl.store(output + dst + LATENT + r[None, :], rope, in_bounds[:, None])


def gather_c8_rows(cache, block_table, block_size, positions, *, output=None):
    shape = (*positions.shape, _LATENT + _ROPE)
    if output is None:
        output = torch.empty(shape, dtype=torch.float32, device=cache.device)
    elif (
        output.shape != shape
        or output.dtype != torch.float32
        or output.device != cache.device
        or not output.is_contiguous()
    ):
        raise ValueError("C8 output must be contiguous FP32 with the requested shape and device")
    count = positions.numel()
    if count:
        _read_c8_rows[(triton.cdiv(count, _ROWS_PER_PROGRAM),)](
            cache,
            cache.view(torch.bfloat16),
            cache.view(torch.float32),
            block_table,
            positions.contiguous(),
            output,
            count,
            cache.shape[-1],
            block_size,
            _LATENT,
            _ROPE,
            SFA_QSFA_TILE_SIZE,
            _ROWS_PER_PROGRAM,
            num_warps=1,
        )
    return output


def read_c8_banded(cache, block_table, block_size, rows):
    """Read contiguous BF16 K/V through the common C8 dequantizing reader."""
    key = torch.empty((rows, _LATENT + _ROPE), device=cache.device, dtype=torch.bfloat16)
    value = torch.empty((rows, _LATENT), device=cache.device, dtype=torch.bfloat16)
    if rows:
        _read_c8_rows[(triton.cdiv(rows, _ROWS_PER_PROGRAM),)](
            cache,
            cache.view(torch.bfloat16),
            cache.view(torch.float32),
            block_table,
            None,
            key,
            rows,
            cache.shape[-1],
            block_size,
            _LATENT,
            _ROPE,
            SFA_QSFA_TILE_SIZE,
            _ROWS_PER_PROGRAM,
            value_output=value,
            num_warps=1,
        )
    return key, value


def gather_c8_rows_torch(cache, block_table, block_size, positions, *, padding_mask=None):
    """Read selected C8 rows through the page table, zeroing padded positions."""
    if not positions.numel():
        return cache.new_empty((*positions.shape, _LATENT + _ROPE), dtype=torch.float32)
    if not block_table.numel() or not cache.shape[0]:
        return cache.new_zeros((*positions.shape, _LATENT + _ROPE), dtype=torch.float32)
    logical = positions.clamp_min(0).long().flatten()
    slots = cache_slots(block_table, block_size, logical)
    if padding_mask is None:
        padding_mask = positions < 0
    else:
        # An all-padding Decode row can have a stale first block-table entry.
        slots.masked_fill_(padding_mask.flatten(), 0)
    packed = cache.index_select(0, slots)[:, :C8_ROW_BYTES].contiguous()
    rows = dequantize_c8_rows(packed).view(*positions.shape, _LATENT + _ROPE)
    return rows.masked_fill(padding_mask[..., None], 0)


def gather_prefill_c8_qk(query, cache, block_table, block_size, positions):
    """Return FP32 QK scores and the selected 512-wide latent values."""
    rows = gather_c8_rows_torch(cache, block_table, block_size, positions)
    scores = torch.bmm(query.float(), rows.transpose(1, 2))
    return scores, rows[..., :_LATENT].contiguous()
