# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash pack engram hashes."""

from __future__ import annotations

from vllm.triton_utils import tl, triton


@triton.jit
def _pack_engram_row_hashes(
    src,
    dst,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(src + (i // (T * H)) * S0 + ((i // H) % T) * S1 + (i % H) * S2, i < N, other=0)
    tl.store(dst + i, value, i < N)


def pack_engram_row_hashes(hashes, output):
    """Pack a strided [layers, tokens, heads] view into preallocated contiguous storage."""
    _, tokens, heads = hashes.shape
    block = 256
    _pack_engram_row_hashes[(triton.cdiv(hashes.numel(), block),)](
        hashes, output, *hashes.stride(), tokens, heads, hashes.numel(), block
    )
