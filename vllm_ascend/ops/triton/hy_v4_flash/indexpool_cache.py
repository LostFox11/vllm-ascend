# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 IndexPool cache addressing, transferable keys and local scoring pages."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.hy_v4_flash.c8_layout import cache_slots
from vllm_ascend.ops.triton.hy_v4_flash.gather_paged_field import copy_paged_cache_lanes, supports_paged_cache_copy
from vllm_ascend.ops.triton.hy_v4_flash.indexpool_geometry import INDEX_DIM, RATIO
from vllm_ascend.ops.triton.hy_v4_flash.pack_c8_queries import _store_c8_rows


@triton.jit
def pool_key_addresses(
    block_table,
    group,
    lane,
    live,
    ROW_WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RATIO: tl.constexpr,
    LANES_PER_ROW: tl.constexpr,
):
    token = group * RATIO
    block = tl.load(block_table + token // BLOCK_SIZE, mask=live, other=0).to(tl.int64)
    slot = block * BLOCK_SIZE + token % BLOCK_SIZE
    # Spread each key across the spare lanes of its group's token rows.
    return (
        (slot[:, None] + lane[None, :] // LANES_PER_ROW) * ROW_WIDTH
        + ROW_WIDTH
        - LANES_PER_ROW
        + lane[None, :] % LANES_PER_ROW
    )


_GROUPS_PER_PROGRAM = 16


@triton.jit(do_not_specialize=["first_group", "num_groups"])
def _copy_pool_keys(
    cache,
    block_table,
    keys,
    pages,
    scales,
    first_group,
    num_groups,
    end_group,
    ROW_WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RATIO: tl.constexpr,
    LANES_PER_ROW: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUPS: tl.constexpr,
    WRITE: tl.constexpr,
    DEVICE_START: tl.constexpr,
    DEVICE_END: tl.constexpr,
    WRITE_C8: tl.constexpr,
):
    row = tl.program_id(0) * GROUPS + tl.arange(0, GROUPS)
    lane = tl.arange(0, WIDTH)
    start = tl.load(first_group) if DEVICE_START else first_group
    group = row + start
    live = row < num_groups
    if DEVICE_END:
        live = live & (group < tl.load(end_group))
    address = pool_key_addresses(block_table, group, lane, live, ROW_WIDTH, BLOCK_SIZE, RATIO, LANES_PER_ROW)
    key_address = row[:, None] * WIDTH + lane[None, :]
    mask = live[:, None]
    if WRITE:
        values = tl.load(keys + key_address, mask=mask, other=0)
        tl.store(cache + address, values, mask=mask)
        if WRITE_C8:
            page_groups = BLOCK_SIZE // RATIO
            block = tl.load(block_table + group // page_groups, live, 0).to(tl.int64)
            target = block * page_groups + group % page_groups
            _store_c8_rows(values, pages, scales, target, lane, live, WIDTH)
    else:
        values = tl.load(cache + address, mask=mask, other=0).to(tl.float32)
        tl.store(keys + key_address, values, mask=row[:, None] < num_groups)


def copy_pool_keys(cache, block_table, keys, first_group, block_size, ratio, *, write, end_group=None, c8_pages=None):
    # The rounded E4M3 values have power-of-two row scales and fit exactly in BF16.
    cache = cache.view(torch.bfloat16)
    pages, scales = c8_pages if c8_pages is not None else (None, None)
    _copy_pool_keys[(triton.cdiv(keys.shape[0], _GROUPS_PER_PROGRAM),)](
        cache,
        block_table,
        keys,
        pages,
        scales,
        first_group,
        keys.shape[0],
        end_group,
        cache.shape[-1],
        block_size,
        ratio,
        INDEX_DIM // ratio,
        INDEX_DIM,
        _GROUPS_PER_PROGRAM,
        write,
        isinstance(first_group, torch.Tensor),
        end_group is not None,
        c8_pages is not None,
        num_warps=1,
    )


def _pool_key_addresses(cache, block_table, groups, live, block_size, ratio):
    lanes_per_row = INDEX_DIM // ratio
    lane = torch.arange(INDEX_DIM, device=cache.device)
    token = (groups * ratio).masked_fill(~live, 0)
    slot = cache_slots(block_table, block_size, token)
    row_width = cache.shape[-1]
    row = slot[:, None] + lane[None, :] // lanes_per_row
    column = row_width - lanes_per_row + lane % lanes_per_row
    return row * row_width + column


def read_prefill_pool(cache, block_table, groups, block_size, ratio):
    """Read full IndexPool groups from the BF16 lanes at the end of each cache row."""
    lanes_per_row = INDEX_DIM // ratio
    groups_per_page = block_size // ratio
    if (
        ratio == 4
        and 0 < groups <= block_table.numel() * groups_per_page
        and supports_paged_cache_copy(cache, block_table, block_size)
    ):
        row_bytes = lanes_per_row * torch.bfloat16.itemsize
        packed = copy_paged_cache_lanes(cache, block_table, groups * ratio, cache.size(-1) - row_bytes, row_bytes)
        return packed.view(torch.bfloat16).view(groups, INDEX_DIM)
    cache = cache.view(torch.bfloat16)
    pages_to_read = (groups + groups_per_page - 1) // groups_per_page
    page_lanes = cache.view(-1, block_size, cache.shape[-1])[..., -lanes_per_row:]
    pages = page_lanes.index_select(0, block_table[:pages_to_read])
    return pages.reshape(-1, INDEX_DIM)[:groups]


def gather_pool_keys(cache, block_table, groups, live, block_size, ratio):
    """Gather the IndexPool lanes that are spread across each group's rows."""
    cache = cache.view(torch.bfloat16)
    addresses = _pool_key_addresses(cache, block_table, groups, live, block_size, ratio)
    addresses = addresses.masked_fill(~live[:, None], 0)
    values = cache.flatten().index_select(0, addresses.flatten()).view(-1, INDEX_DIM)
    return values.masked_fill(~live[:, None], 0)


def copy_prefill_pool_keys(cache, block_table, keys, first_group, block_size, ratio, *, write, end_group=None):
    if not keys.shape[0]:
        return
    if (
        write
        and end_group is None
        and ratio == 4
        and isinstance(first_group, int)
        and first_group >= 0
        and (first_group + keys.shape[0]) * ratio <= block_table.numel() * block_size
        and keys.ndim == 2
        and keys.shape[1] == INDEX_DIM
        and keys.is_contiguous()
        and keys.dtype in (torch.bfloat16, torch.float32)
        and keys.device == cache.device
        and supports_paged_cache_copy(cache, block_table, block_size)
    ):
        copy_pool_keys(cache, block_table, keys, first_group, block_size, ratio, write=True)
        return
    groups = torch.arange(keys.shape[0], device=cache.device) + first_group
    live = groups >= 0 if end_group is None else (groups >= 0) & (groups < end_group)
    if write:
        cache = cache.view(torch.bfloat16)
        addresses = _pool_key_addresses(cache, block_table, groups, live, block_size, ratio)
        # Offset zero is outside the IndexPool lanes, even on a dummy page.
        addresses = addresses.masked_fill(~live[:, None], 0)
        flat = cache.flatten()
        values = torch.where(live[:, None], keys.bfloat16(), flat[:1])
        flat.index_copy_(0, addresses.flatten(), values.flatten())
    else:
        keys.copy_(gather_pool_keys(cache, block_table, groups, live, block_size, ratio))


COPY_GROUPS = 16


@triton.jit(do_not_specialize=["end_group"])
def _refresh_pages(
    cache,
    pages,
    scales,
    table,
    end_group,
    ROW_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    QUANTIZED: tl.constexpr,
    COPY_GROUPS: tl.constexpr = 16,
    WIDTH: tl.constexpr = 128,
    RATIO: tl.constexpr = 4,
):
    group = tl.program_id(0) * COPY_GROUPS + tl.arange(0, COPY_GROUPS)
    lane = tl.arange(0, WIDTH)
    live = group < end_group
    address = pool_key_addresses(table, group, lane, live, ROW_WIDTH, PAGE_SIZE, RATIO, WIDTH // RATIO)
    block = tl.load(table + group // (PAGE_SIZE // RATIO), live, 0).to(tl.int64)
    row = block * (PAGE_SIZE // RATIO) + group % (PAGE_SIZE // RATIO)
    key = tl.load(cache + address, live[:, None], 0)
    if QUANTIZED:
        _store_c8_rows(key, pages, scales, row, lane, live, WIDTH)
    else:
        tl.store(pages + row[:, None] * WIDTH + lane[None, :], key, live[:, None])


@triton.jit(do_not_specialize=["count"])
def _write_pages(
    keys,
    pages,
    table,
    first,
    end,
    count,
    PAGE_SIZE: tl.constexpr,
    COPY_GROUPS: tl.constexpr = 16,
    WIDTH: tl.constexpr = 128,
    RATIO: tl.constexpr = 4,
):
    row = tl.program_id(0) * COPY_GROUPS + tl.arange(0, COPY_GROUPS)
    group = tl.load(first) + row
    live = (row < count) & (group < tl.load(end))
    lane = tl.arange(0, WIDTH)
    block = tl.load(table + group // (PAGE_SIZE // RATIO), live, 0).to(tl.int64)
    target = block * (PAGE_SIZE // RATIO) + group % (PAGE_SIZE // RATIO)
    value = tl.load(keys + row[:, None] * WIDTH + lane[None, :], live[:, None], 0)
    tl.store(pages + target[:, None] * WIDTH + lane[None, :], value, live[:, None])


def supports_c8_page_layout(block_size, ratio):
    groups_per_page, remainder = divmod(block_size, ratio)
    # CANN paged QLI requires 16-aligned key pages measured in compressed groups.
    return remainder == 0 and 16 <= groups_per_page <= 1024 and groups_per_page % 16 == 0


def refresh_pages(cache, pages, table, block_size, sequence_length, *, scales=None, ratio=RATIO):
    """Seed local scoring pages from the authoritative, transferable IndexPool."""
    groups = sequence_length // ratio
    if groups:
        cache = cache.view(torch.bfloat16)
        _refresh_pages[(triton.cdiv(groups, COPY_GROUPS),)](
            cache,
            pages,
            scales,
            table,
            groups,
            cache.shape[-1],
            block_size,
            scales is not None,
            WIDTH=pages.shape[-1],
            RATIO=ratio,
            num_warps=1,
        )


def write_pages(keys, pages, table, first, end, block_size):
    count = keys.shape[0]
    if count:
        _write_pages[(triton.cdiv(count, COPY_GROUPS),)](keys, pages, table, first, end, count, block_size, num_warps=1)
