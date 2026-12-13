# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash pack decode rotary inputs."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _pack_decode_rotary_inputs(
    query,
    key,
    query_out,
    key_out,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    Q_COL: tl.constexpr,
    K_ROW: tl.constexpr,
    K_COL: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1) * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    col = tl.arange(0, WIDTH)
    value = tl.load(
        query + row * Q_ROW + head[:, None] * Q_HEAD + col[None, :] * Q_COL,
        head[:, None] < HEADS,
        other=0,
    )
    tl.store(
        query_out + row * HEADS * WIDTH + head[:, None] * WIDTH + col[None, :],
        value,
        head[:, None] < HEADS,
    )
    if tl.program_id(1) == 0:
        key_value = tl.load(key + row * K_ROW + col * K_COL)
        tl.store(key_out + row * WIDTH + col, key_value)


def pack_decode_rotary_inputs(query, key):
    """Pack the two BF16 rotary views without changing either projection or norm.

    The Prefill projection packer also copies the non-rotary and latent fields.
    Decode keeps those original views, including the RMSNorm input strides,
    and only combines its two existing contiguous copies into one launch.
    Already-contiguous views retain the original no-copy path and its strides
    and aliases, including singleton rows.
    """
    if (
        query.device.type != "npu"
        or query.ndim != 3
        or key.ndim != 2
        or query.dtype != torch.bfloat16
        or key.dtype != query.dtype
        or key.device != query.device
        or query.is_contiguous()
        or key.is_contiguous()
        or query.shape[0] == 0
        or not 0 < query.shape[1] <= _DECODE_ROTARY_MAX_HEADS
        or query.shape[2] != _DECODE_ROTARY_WIDTH
        or key.shape != (query.shape[0], _DECODE_ROTARY_WIDTH)
    ):
        return None
    rows, heads, width = query.shape
    query_out = query.new_empty((rows, heads * width))
    key_out = key.new_empty((rows, width))
    _pack_decode_rotary_inputs[(rows, triton.cdiv(heads, _DECODE_ROTARY_HEAD_BLOCK))](
        query,
        key,
        query_out,
        key_out,
        rows,
        heads,
        width,
        *query.stride(),
        *key.stride(),
        _DECODE_ROTARY_HEAD_BLOCK,
    )
    return query_out, key_out


def pack_indexpool_rope_output(nope, rotary):
    """Write both fields to their final layout with native copy/cast semantics.

    native_indexpool_rope supplies non-rotary and rotated fields;
    the original vector dtype is owned by nope. Keep native conversion when
    copying the FP32 rotary result into the final output's rotary slice.
    """
    prefix_width = nope.shape[-1]
    output = nope.new_empty((*nope.shape[:-1], prefix_width + rotary.shape[-1]))
    output[..., :prefix_width].copy_(nope)
    output[..., prefix_width:].copy_(rotary)
    return output


_DECODE_ROTARY_WIDTH = 64

_DECODE_ROTARY_MAX_HEADS = 128

_DECODE_ROTARY_HEAD_BLOCK = 32
