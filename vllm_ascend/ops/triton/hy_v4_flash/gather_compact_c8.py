# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash gather compact c8."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.ops.triton.hy_v4_flash.c8_layout import _LATENT, _ROPE, _ROWS_PER_PROGRAM, PackedC8KV
from vllm_ascend.ops.triton.hy_v4_flash.gather_c8_rows import _read_c8_rows, gather_c8_rows_torch

_MAX_COMPACT_CANDIDATES = 8192


@triton.jit
def _compact_c8_positions_and_mask(
    positions, output, mask, candidates: tl.constexpr, input_stride: tl.constexpr, block: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    if block > 2048:
        # A full 8192-element scan exceeds the A5 UB limit. Keep the same
        # stable packing and launch count with bounded per-program scans.
        count = 0
        for tile in range(tl.cdiv(candidates, 2048)):
            lane = tile * 2048 + tl.arange(0, 2048)
            value = tl.load(positions + row * input_stride + lane, lane < candidates, -1)
            valid = (lane < candidates) & (value >= 0)
            destination = count + tl.cumsum(valid.to(tl.int32), 0) - 1
            tl.store(output + row * candidates + destination, value, valid)
            count += tl.sum(valid.to(tl.int32), 0)
        tl.store(output + row * candidates + col, -1, (col < candidates) & (col >= count))
    else:
        value = tl.load(positions + row * input_stride + col, col < candidates, -1)
        valid = (col < candidates) & (value >= 0)
        destination = tl.cumsum(valid.to(tl.int32), 0) - 1
        count = tl.sum(valid.to(tl.int32), 0)
        tl.store(output + row * candidates + col, -1, (col < candidates) & (col >= count))
        tl.store(output + row * candidates + destination, value, valid)
    tl.store(mask + row * candidates + col, col >= count, col < candidates)


def empty_packed_c8_rows(queries, candidates, device):
    return PackedC8KV(
        torch.empty((queries, candidates, _LATENT + _ROPE), dtype=torch.bfloat16, device=device),
        torch.empty((queries, 1, 1, candidates), dtype=torch.bool, device=device),
    )


def gather_compact_c8_packed_rows(cache, block_table, block_size, positions, *, output=None, queries_per_request=None):
    """Stable-pack BF16 KV from one page table or a batch of request tables.

    ``queries_per_request`` selects rank-wide tables, with adjacent query rows
    belonging to the same request. Both layouts use the same two launches.
    """
    queries, candidates = positions.shape
    batched = queries_per_request is not None
    if batched:
        if queries_per_request <= 0 or queries % queries_per_request or block_table.ndim != 2:
            raise ValueError("Batched C8 rows require equal query counts and a rank-wide page table")
        if block_table.shape[0] != queries // queries_per_request:
            raise ValueError("Batched C8 page table does not match the query batch")
    if output is None:
        output = empty_packed_c8_rows(queries, candidates, cache.device)
    values, mask = output
    if (
        values.shape != (queries, candidates, _LATENT + _ROPE)
        or mask.shape != (queries, 1, 1, candidates)
        or values.dtype != torch.bfloat16
        or mask.dtype != torch.bool
        or values.device != cache.device
        or mask.device != cache.device
        or not values.is_contiguous()
        or not mask.is_contiguous()
    ):
        raise ValueError("Packed C8 output must be contiguous BF16 KV and a matching boolean mask")
    use_direct_layout = (
        cache.device.type == "npu"
        and cache.ndim == 2
        and cache.dtype == torch.uint8
        and cache.is_contiguous()
        and cache.shape[-1] >= _LATENT + 2 * _ROPE + 4 * (_LATENT // SFA_QSFA_TILE_SIZE)
        and cache.shape[-1] % 4 == 0
        and cache.storage_offset() % 4 == 0
        and block_size > 0
        and block_table.dtype in (torch.int32, torch.int64)
        and block_table.device == cache.device
        and positions.device == cache.device
        and positions.dtype in (torch.int32, torch.int64)
        and candidates <= _MAX_COMPACT_CANDIDATES
        and (batched or (block_table.ndim == 1 and block_table.is_contiguous() and positions.stride(1) == 1))
    )
    if not use_direct_layout:
        if batched:
            for request in range(block_table.shape[0]):
                slots = slice(request * queries_per_request, (request + 1) * queries_per_request)
                gather_compact_c8_packed_rows(
                    cache,
                    block_table[request],
                    block_size,
                    positions[slots],
                    output=PackedC8KV(values[slots], mask[slots]),
                )
            return PackedC8KV(values, mask)
        # Compact indices before reading 576-wide rows so holes and leading padding
        # have the same layout as in the fused reader. Dequantization stays in FP32.
        order = torch.argsort((positions < 0).to(torch.int32), dim=1, stable=True)
        packed = positions.gather(1, order)
        invalid = packed < 0
        values.copy_(gather_c8_rows_torch(cache, block_table, block_size, packed, padding_mask=invalid))
        mask.copy_(invalid[:, None, None, :])
        return PackedC8KV(values, mask)
    if batched:
        positions = positions.contiguous()
    packed = torch.empty((queries, candidates), dtype=positions.dtype, device=positions.device)
    if queries and candidates:
        _compact_c8_positions_and_mask[(queries,)](
            positions,
            packed,
            mask,
            candidates,
            positions.stride(0),
            triton.next_power_of_2(candidates),
            num_warps=1,
        )
        # Retain FP32 dequantization, then round once on the BF16 output store.
        _read_c8_rows[(triton.cdiv(packed.numel(), _ROWS_PER_PROGRAM),)](
            cache,
            cache.view(torch.bfloat16),
            cache.view(torch.float32),
            block_table,
            packed,
            values,
            packed.numel(),
            cache.shape[-1],
            block_size,
            _LATENT,
            _ROPE,
            SFA_QSFA_TILE_SIZE,
            _ROWS_PER_PROGRAM,
            block_table.stride(0) if batched else 0,
            block_table.stride(1) if batched else 1,
            queries_per_request * candidates if batched else 1,
            num_warps=1,
            enable_fp_fusion=False,
            enable_graph_optimize=False,
        )
    return PackedC8KV(values, mask)


def gather_compact_c8_batch(cache, block_table, block_size, positions, queries_per_request, *, output):
    """Read rank-wide page tables through the common compact C8 wrapper."""
    return gather_compact_c8_packed_rows(
        cache, block_table, block_size, positions, output=output, queries_per_request=queries_per_request
    )
