# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["elements"])
def _mask_local_experts(expert_map, ids, weights, output, elements, EXPERTS: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < elements
    expert = tl.load(ids + index, valid, other=0).to(tl.int32)
    expert = tl.where(expert < 0, expert + EXPERTS, expert)
    local = tl.load(expert_map + expert, valid, other=-1)
    weight = tl.load(weights + index, valid, other=0)
    tl.store(output + index, weight * (local != -1).to(weight.dtype), valid)


def mask_local_experts(expert_map, ids, weights, *, dtype=None):
    output = torch.empty_like(weights, dtype=dtype)
    block = 1024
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


@triton.jit
def _pad_router_input(x, output, valid, TILE: tl.constexpr):
    offset = tl.program_id(0) * TILE + tl.arange(0, TILE)
    values = tl.load(x + offset, offset < valid, other=0.0)
    tl.store(output + offset, values.to(tl.float32))


def pad_router_input(x):
    """Keep the fixed FP32 router tile, converting BF16 and zero filling in one pass."""
    out = torch.empty((64, 3072), dtype=torch.float32, device=x.device)
    _pad_router_input[(96,)](x, out, x.numel(), 2048)
    return out
