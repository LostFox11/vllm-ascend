# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused local-expert weight masking for the shared routing interface."""

import torch
from vllm.triton_utils import tl, triton

_EXPERT_MASK_BLOCK = 1024


@triton.jit(do_not_specialize=["elements"])
def _mask_local_experts(
    expert_map_ptr, ids_ptr, weights_ptr, output_ptr, elements, EXPERTS: tl.constexpr, BLOCK: tl.constexpr
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < elements
    expert = tl.load(ids_ptr + index, valid, other=0).to(tl.int32)
    expert = tl.where(expert < 0, expert + EXPERTS, expert)
    local = tl.load(expert_map_ptr + expert, valid, other=-1)
    weight = tl.load(weights_ptr + index, valid, other=0)
    tl.store(output_ptr + index, weight * (local != -1).to(weight.dtype), valid)


def mask_local_experts(expert_map, ids, weights, *, dtype=None):
    """Preserve Torch negative indexing and fuse masking with output conversion.

    expert_map, ids and weights must be contiguous on one device; ids must be
    in [-len(expert_map), len(expert_map)). Inputs are not modified.
    """
    output = torch.empty_like(weights, dtype=dtype)
    if ids.numel() == 0:
        return output
    block = _EXPERT_MASK_BLOCK
    _mask_local_experts[(triton.cdiv(ids.numel(), block),)](
        expert_map,
        ids,
        weights,
        output,
        ids.numel(),
        expert_map.numel(),
        block,
    )
    return output
