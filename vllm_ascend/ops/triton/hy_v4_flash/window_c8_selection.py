# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash window c8 selection."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

pass


@triton.jit
def _window_c8_selection(
    logical,
    selected,
    lengths,
    used_lengths,
    indices,
    QUERIES: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COLUMN_STRIDE: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    position = tl.load(logical + row // QUERIES * ROW_STRIDE + row % QUERIES * COLUMN_STRIDE).to(tl.int64)
    length = tl.minimum(tl.maximum(position + 1, 0), WINDOW).to(tl.int32)
    start = tl.maximum(position + 1 - WINDOW, 0)
    value = tl.where(lane < length, start + lane, -1)
    tl.store(selected + row * WINDOW + lane, value, lane < WINDOW)
    tl.store(indices + row * WINDOW + lane, lane, lane < WINDOW)
    tl.store(lengths + row, length)
    tl.store(used_lengths + row, tl.maximum(length, 1))


def window_c8_selection(logical, window):
    batch, queries = logical.shape
    selected = torch.empty((batch, queries, window), dtype=torch.int64, device=logical.device)
    lengths = torch.empty((batch * queries,), dtype=torch.int32, device=logical.device)
    used_lengths = torch.empty_like(lengths)
    indices = torch.empty((batch * queries, 1, 1, window), dtype=torch.int32, device=logical.device)
    _window_c8_selection[(batch * queries,)](
        logical,
        selected,
        lengths,
        used_lengths,
        indices,
        queries,
        *logical.stride(),
        window,
        triton.next_power_of_2(window),
        num_warps=4,
    )
    return selected, (lengths, used_lengths, indices)
