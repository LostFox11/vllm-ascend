# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash pack c8 queries."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.hy_v4_flash.indexpool_geometry import _MIN_AMAX, FP8_MAX

_C8_MIN_AMAX = tl.constexpr(_MIN_AMAX)

_C8_FP8_MAX = tl.constexpr(FP8_MAX)


@triton.jit
def _store_c8_rows(values, data, scales, rows, lanes, live, width: tl.constexpr):
    # Match the BF16 scorer's inputs and the Prefill LIC8 scale convention.
    values = values.to(tl.bfloat16).to(tl.float32)
    largest = tl.maximum(tl.max(tl.abs(values), 1), _C8_MIN_AMAX)
    scale = tl.exp2(tl.ceil(tl.log2(largest / _C8_FP8_MAX)))
    encoded = tl.clamp(values / scale[:, None], -_C8_FP8_MAX, _C8_FP8_MAX).to(tl.float8e4nv)
    tl.store(data + rows[:, None] * width + lanes[None, :], encoded, live[:, None])
    tl.store(scales + rows, scale, live)


@triton.jit(do_not_specialize=["num_rows"])
def _pack_c8_queries(query, output, scales, num_rows, WIDTH: tl.constexpr, TILE: tl.constexpr):
    rows = tl.program_id(0) * TILE + tl.arange(0, TILE)
    lanes = tl.arange(0, WIDTH)
    live = rows < num_rows
    values = tl.load(query + rows[:, None] * WIDTH + lanes[None, :], live[:, None], 0)
    _store_c8_rows(values, output, scales, rows, lanes, live, WIDTH)


def pack_c8_queries(query):
    """Pack one Decode tile's already-rounded IndexPool query vectors."""
    width = query.shape[-1]
    rows = query.numel() // width
    output = torch.empty_like(query, dtype=torch.float8_e4m3fn)
    scales = torch.empty(query.shape[:-1], dtype=torch.float32, device=query.device)
    tile = 8
    _pack_c8_queries[(triton.cdiv(rows, tile),)](query, output, scales, rows, width, tile, num_warps=1)
    return output, scales
