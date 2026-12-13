# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash engram value inverse."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.hy_v4_flash.engram_gate_dot import _fold_1024


@triton.jit
def _load_square(value, offset):
    x = tl.load(value + offset).to(tl.float32)
    return x * x


@triton.jit(do_not_specialize=["value_stride"])
def _engram_gate_value_inverse(value, inverse, value_stride, EPS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 1024)
    offset = row * value_stride + col

    # CANN's 3072-wide row reduction adds the tail to the first half,
    # folds each half into a 64-lane vector, then reduces their sum.
    left = _load_square(value, offset) + _load_square(value, offset + 2048)
    right = _load_square(value, offset + 1024)
    mean = tl.sum(_fold_1024(left) + _fold_1024(right), 0) * (1.0 / 3072)
    tl.store(inverse + row, tl.div_rn(1.0, tl.sqrt(mean + EPS)))


def gate_value_inverse(value, epsilon):
    tokens = value.shape[0]
    inverse = value.new_empty(tokens, dtype=torch.float32)
    _engram_gate_value_inverse[(tokens,)](
        value,
        inverse,
        value.stride(0),
        epsilon,
        enable_fp_fusion=False,
    )
    return inverse


@triton.jit(do_not_specialize=["count"])
def _engram_value_squares(x, square, count, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    value = tl.load(x + i, i < count, other=0).to(tl.float32)
    tl.store(square + i, value * value, i < count)


def engram_value_inverse(value, epsilon):
    square = torch.empty_like(value, dtype=torch.float32)
    tile = 4096
    _engram_value_squares[(triton.cdiv(value.numel(), tile),)](value, square, value.numel(), tile)
    return (square.mean(-1, keepdim=True) + epsilon).rsqrt()
