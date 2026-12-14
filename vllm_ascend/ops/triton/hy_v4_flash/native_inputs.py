# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Additional target embedding launch."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _target_embedding_prepare_kernel(
    ids,
    weight,
    output,
    ID_STRIDE: tl.constexpr,
    WEIGHT_ROW: tl.constexpr,
    WEIGHT_COL: tl.constexpr,
    OUTPUT_ROW: tl.constexpr,
    OUTPUT_COL: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(ids + row * ID_STRIDE).to(tl.int64)
    token = tl.maximum(token, 0)
    values = tl.load(weight + token * WEIGHT_ROW + col * WEIGHT_COL, col < HIDDEN, other=0)
    tl.store(output + row * OUTPUT_ROW + col * OUTPUT_COL, values, col < HIDDEN)


def prepare_target_embeddings(ids: torch.Tensor, weight: torch.Tensor, output: torch.Tensor) -> None:
    """Fill active output rows; strides and output padding belong to the caller."""
    if ids.numel():
        _target_embedding_prepare_kernel[(ids.numel(), triton.cdiv(output.shape[1], 256))](
            ids,
            weight,
            output,
            ids.stride(0),
            *weight.stride(),
            *output.stride(),
            output.shape[1],
            256,
        )

