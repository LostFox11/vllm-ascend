# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash engram gate residual."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.hy_v4_flash.engram_gate import _flash_prefill_gate


@triton.jit(do_not_specialize=["tokens"])
def _engram_gate_residual(
    hidden,
    hashes,
    dot0,
    dot1,
    dot2,
    dot3,
    scales,
    signal,
    gamma,
    inverse,
    output,
    tokens,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    HASH_ROW: tl.constexpr,
    HASH_COL: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    channel = tl.program_id(1)
    col = tl.program_id(2) * COLS + tl.arange(0, COLS)
    head = tl.arange(0, triton.next_power_of_2(HEADS))
    valid_row = row < tokens
    h = tl.load(
        hashes + row[:, None] * HASH_ROW + head[None, :] * HASH_COL,
        valid_row[:, None] & (head[None, :] < HEADS),
        other=-1,
    )
    active = tl.sum((h >= 0).to(tl.int32), 1) > 0

    dot = tl.where(channel < 2, tl.where(channel == 0, dot0, dot1), tl.where(channel == 2, dot2, dot3))
    raw = tl.load(dot + row, valid_row, other=0)
    dtype: tl.constexpr = hidden.dtype.element_ty
    gate = _flash_prefill_gate(raw, GATE_SCALE, dtype).to(tl.float32)

    valid = valid_row[:, None] & (col[None, :] < WIDTH)
    value = tl.load(signal + row[:, None] * WIDTH + col[None, :], valid, other=0).to(tl.float32)
    weight = tl.load(gamma + col, col < WIDTH, other=0)
    rstd = tl.load(inverse + row, valid_row, other=0)
    value = (weight[None, :] * value) * rstd[:, None]
    scale = tl.load(scales + channel * WIDTH + col, col < WIDTH, other=0)
    offset = (row[:, None] * 4 + channel) * WIDTH + col[None, :]
    orig = tl.load(hidden + offset, valid, other=0).to(tl.float32)
    residual = ((gate[:, None] + scale[None, :]) * value).to(dtype).to(tl.float32)
    tl.store(output + offset, (orig + tl.where(active[:, None], residual, 0.0)).to(dtype), valid)


def engram_gate_residual(hidden, hashes, dots, scales, value, gamma, inverse, scale):
    tokens, channels, width = hidden.shape
    result = torch.empty_like(hidden)
    rows, cols = 8, 1024
    _engram_gate_residual[(triton.cdiv(tokens, rows), channels, triton.cdiv(width, cols))](
        hidden,
        hashes,
        *dots,
        scales,
        value,
        gamma,
        inverse,
        result,
        tokens,
        width,
        hashes.shape[1],
        *hashes.stride(),
        scale,
        rows,
        cols,
        enable_fp_fusion=False,
    )
    return result
