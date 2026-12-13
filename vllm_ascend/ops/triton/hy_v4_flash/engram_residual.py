# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash engram residual."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

# HY4 applies per-channel residual scales and rounds the gate intermediates to the activation dtype.
_RESIDUAL_BLOCK = 1024


@triton.jit
def _residual_kernel(
    hidden,
    value,
    gamma,
    inverse,
    gate,
    scales,
    hashes,
    output,
    rows: tl.constexpr,
    channels: tl.constexpr,
    width: tl.constexpr,
    hash_width: tl.constexpr,
    hash_block: tl.constexpr,
    block: tl.constexpr,
):
    row_channel = tl.program_id(0)
    row = row_channel // channels
    channel = row_channel % channels
    column = tl.program_id(1) * block + tl.arange(0, block)
    live = column < width
    source = tl.load(value + row * width + column, live, 0).to(tl.float32)
    gain = tl.load(gamma + column, live, 0).to(tl.float32)
    rstd = tl.load(inverse + row).to(tl.float32)
    # Preserve gamma * value * inverse ordering, with contraction disabled.
    signal = (gain * source) * rstd
    probability = tl.load(gate + row_channel).to(tl.float32)
    offset = tl.load(scales + channel * width + column, live, 0).to(tl.float32)
    residual = ((probability + offset) * signal).to(tl.bfloat16).to(tl.float32)
    hash_index = tl.arange(0, hash_block)
    index = tl.load(hashes + row * hash_width + hash_index, hash_index < hash_width, -1)
    any_valid = tl.sum((index >= 0).to(tl.int32), 0) > 0
    residual = tl.where(any_valid, residual, 0.0)
    previous = tl.load(hidden + row_channel * width + column, live, 0).to(tl.float32)
    result = (previous + residual).to(tl.bfloat16)
    tl.store(output + row_channel * width + column, result, live)


def fused_residual(hidden, value, gamma, inverse, gate, scales, hashes):
    rows, channels, width = hidden.shape
    output = torch.empty_like(hidden)
    _residual_kernel[(rows * channels, triton.cdiv(width, _RESIDUAL_BLOCK))](
        hidden,
        value,
        gamma,
        inverse,
        gate,
        scales,
        hashes,
        output,
        rows,
        channels,
        width,
        hashes.shape[1],
        triton.next_power_of_2(hashes.shape[1]),
        _RESIDUAL_BLOCK,
        enable_fp_fusion=False,
    )
    return output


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
