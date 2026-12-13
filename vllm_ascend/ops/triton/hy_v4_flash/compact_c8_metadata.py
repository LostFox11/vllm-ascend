# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash compact c8 metadata."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

pass


@triton.jit
def _compact_c8_metadata(
    selected,
    lengths,
    used_lengths,
    indices,
    WIDTH: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COLUMN_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    position = tl.load(selected + row * ROW_STRIDE + lane * COLUMN_STRIDE, lane < WIDTH, other=-1)
    length = tl.sum((position >= 0).to(tl.int32), 0)
    tl.store(lengths + row, length)
    tl.store(used_lengths + row, tl.maximum(length, 1))
    tl.store(indices + row * WIDTH + lane, lane, lane < WIDTH)


def compact_c8_metadata(selected):
    queries, width = selected.shape
    lengths = torch.empty((queries,), dtype=torch.int32, device=selected.device)
    used_lengths = torch.empty_like(lengths)
    indices = torch.empty((queries, 1, 1, width), dtype=torch.int32, device=selected.device)
    _compact_c8_metadata[(queries,)](
        selected,
        lengths,
        used_lengths,
        indices,
        width,
        *selected.stride(),
        triton.next_power_of_2(width),
        num_warps=4,
    )
    return lengths, used_lengths, indices
