# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash pool key addresses."""

from __future__ import annotations

from vllm.triton_utils import tl, triton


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
