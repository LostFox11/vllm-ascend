# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash gather paged field."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _gather_paged_field(
    cache,
    table,
    positions,
    out,
    count,
    per_batch,
    table_stride,
    page_size: tl.constexpr,
    row_words: tl.constexpr,
    first: tl.constexpr,
    width: tl.constexpr,
    rows: tl.constexpr,
    cols: tl.constexpr,
):
    i = tl.program_id(0) * rows + tl.arange(0, rows)
    j = tl.arange(0, cols)
    pos = tl.load(positions + i, mask=i < count, other=0)
    page = tl.load(table + (i // per_batch) * table_stride + pos // page_size, mask=i < count, other=0)
    slot = page.to(tl.int64) * page_size + pos % page_size
    mask = (i[:, None] < count) & (j[None, :] < width)
    values = tl.load(cache + slot[:, None] * row_words + first + j[None, :], mask=mask, other=0)
    tl.store(out + i[:, None] * width + j[None, :], values, mask=mask)


def gather_paged_field(cache, table, positions, page_size, start, end):
    width = (end - start) // 4
    output = torch.empty((*positions.shape, width), dtype=torch.int32, device=cache.device)
    if positions.numel():
        _gather_paged_field[(triton.cdiv(positions.numel(), 16),)](
            cache.view(torch.int32),
            table,
            positions,
            output,
            positions.numel(),
            positions.numel() if table.ndim == 1 else positions.shape[1],
            0 if table.ndim == 1 else table.stride(0),
            page_size,
            cache.shape[-1] // 4,
            start // 4,
            width,
            16,
            triton.next_power_of_2(width),
        )
    return output.view(torch.uint8)
