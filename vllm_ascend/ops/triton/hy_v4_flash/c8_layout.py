# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash c8 layout."""

from __future__ import annotations

from typing import NamedTuple

import torch
from vllm.triton_utils import tl, triton


class PackedC8KV(NamedTuple):
    """Stable-packed BF16 [query, candidate, 576] KV with its invalid mask."""

    values: torch.Tensor
    mask: torch.Tensor


def compact_kv_rows(selected, nope, rope):
    """Stable-pack valid KV rows and zero padding for attention readers.

    Sliding windows have leading padding; sparse selections can have internal
    holes. Dropping the mask without this permutation changes attention.
    All operations stay on device and are capturable.
    """
    order = torch.argsort((selected < 0).to(torch.int32), dim=-1, stable=True)
    valid = selected.gather(1, order) >= 0

    def pack(value):
        index = order[:, :, None, None].expand(-1, -1, value.shape[2], value.shape[3])
        return torch.gather(value, 1, index).masked_fill(~valid[:, :, None, None], 0).contiguous()

    return pack(nope), pack(rope)


_LATENT = 512

_ROPE = 64

_ROPE_BYTES = 128

_SCALE_BYTES = 16

_ROWS_PER_PROGRAM = 8


def dequantize_c8_rows(packed: torch.Tensor) -> torch.Tensor:
    """Restore selected packed MLA rows to FP32 for eager attention."""
    nope, rope, scales = packed.split((_LATENT, _ROPE_BYTES, _SCALE_BYTES), dim=-1)
    scales = scales.view(torch.float32)
    nope = nope.view(torch.float8_e4m3fn).float().unflatten(-1, (scales.shape[-1], -1))
    latent = (nope * scales.unsqueeze(-1)).flatten(-2)
    return torch.cat((latent, rope.view(torch.bfloat16).float()), dim=-1)


@triton.jit
def _decode_e4m3fn(bits):
    bits = bits.to(tl.int32)
    exponent = (bits >> 3) & 15
    fraction = bits & 7
    # E4M3FN normal numbers embed exactly in FP32. The smallest
    # E4M3FN subnormal is 2**-9.
    normal = (((exponent + 120) << 23) | (fraction << 20)).to(tl.float32, bitcast=True)
    magnitude = tl.where(exponent == 0, fraction.to(tl.float32) * (2.0**-9), normal)
    value = tl.where(bits & 128 != 0, -magnitude, magnitude)
    return tl.where(bits & 127 == 127, float("nan"), value)


def cache_slots(block_table, block_size, positions):
    """Translate logical positions using one shared table or one table per request."""
    pages = positions // block_size
    if block_table.ndim == 1:
        blocks = block_table.index_select(0, pages.flatten()).view_as(positions)
    else:
        blocks = block_table.gather(1, pages)
    return blocks.long() * block_size + positions % block_size


_WORD_BYTES = torch.int32.itemsize
