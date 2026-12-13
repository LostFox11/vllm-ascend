# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash engram residual."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton


# HY4 applies per-channel residual scales and rounds the gate intermediates to the activation dtype.
@triton.jit(do_not_specialize=["tokens"])
def _engram_residual(
    hidden,
    hashes,
    gates,
    scales,
    signal,
    gamma,
    inverse,
    output,
    tokens,
    WIDTH: tl.constexpr,
    CHANNELS: tl.constexpr,
    HEADS: tl.constexpr,
    HASH_ROW: tl.constexpr,
    HASH_COL: tl.constexpr,
    BLOCK: tl.constexpr,
    NORMALIZE: tl.constexpr,
):
    token = tl.program_id(0)
    channel = tl.program_id(1)
    col = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    head = tl.arange(0, triton.next_power_of_2(HEADS))
    hashes_in_row = tl.load(hashes + token * HASH_ROW + head * HASH_COL, head < HEADS, other=-1)
    active = tl.sum((hashes_in_row >= 0).to(tl.int32), 0) > 0
    gate = tl.load(gates + token * CHANNELS + channel).to(tl.float32)
    scale = tl.load(scales + channel * WIDTH + col, col < WIDTH, other=0)
    value = tl.load(signal + token * WIDTH + col, col < WIDTH, other=0).to(tl.float32)
    if NORMALIZE:
        weight = tl.load(gamma + col, col < WIDTH, other=0)
        row_inverse = tl.load(inverse + token)
        value = (weight * value) * row_inverse
    offset = (token * CHANNELS + channel) * WIDTH + col
    orig = tl.load(hidden + offset, col < WIDTH, other=0).to(tl.float32)
    dtype: tl.constexpr = hidden.dtype.element_ty
    residual = ((gate + scale) * value).to(dtype).to(tl.float32)
    tl.store(output + offset, (orig + tl.where(active, residual, 0.0)).to(dtype), col < WIDTH)


def engram_residual(hidden, hashes, gates, scales, signal, *, gamma=None, inverse=None):
    tokens, channels, width = hidden.shape
    output = torch.empty_like(hidden)
    block = triton.next_power_of_2(width)
    _engram_residual[(tokens, channels, triton.cdiv(width, block))](
        hidden,
        hashes,
        gates,
        scales,
        signal,
        signal if gamma is None else gamma,
        signal if inverse is None else inverse,
        output,
        tokens,
        width,
        channels,
        hashes.shape[1],
        *hashes.stride(),
        block,
        gamma is not None,
        enable_fp_fusion=False,
    )
    return output
