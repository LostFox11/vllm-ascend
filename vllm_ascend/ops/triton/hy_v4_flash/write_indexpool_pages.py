# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash write indexpool pages."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.hy_v4_flash.indexpool_geometry import RATIO
from vllm_ascend.ops.triton.hy_v4_flash.pack_c8_queries import _store_c8_rows
from vllm_ascend.ops.triton.hy_v4_flash.pool_key_addresses import pool_key_addresses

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
