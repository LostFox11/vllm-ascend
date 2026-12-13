# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash pool norm."""

import torch
import torch.nn.functional as F
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.hy_v4_flash.indexpool_geometry import INDEX_DIM


def pooled_keys(raw, value_weight, gate_weight, ape, norm_weight, eps):
    values = F.linear(raw.float(), value_weight)
    gates = F.linear(raw.float(), gate_weight)
    pooled = (values * (gates + ape).softmax(dim=1)).sum(dim=1)
    return F.rms_norm(pooled, (INDEX_DIM,), norm_weight, eps).to(raw.dtype)


@triton.jit
def _pool_norm_kernel(projected, ape, gamma, output, ratio: tl.constexpr, width: tl.constexpr, epsilon: tl.constexpr):
    group = tl.program_id(0)
    token = tl.arange(0, ratio)
    col = tl.arange(0, width)
    offset = (group * ratio + token[:, None]) * (2 * width) + col[None, :]
    value = tl.load(projected + offset)
    gate = tl.load(projected + offset + width) + tl.load(ape + token[:, None] * width + col[None, :])
    probability = tl.exp(gate - tl.max(gate, 0)[None, :])
    probability = probability / tl.sum(probability, 0)[None, :]
    pooled = tl.sum(value * probability, 0)
    inverse = tl.rsqrt(tl.sum(pooled * pooled, 0) / width + epsilon)
    gain = tl.load(gamma + col)
    tl.store(output + group * width + col, (pooled * inverse) * gain)


def pool_norm(raw, projection, ape, gamma, epsilon):
    groups, ratio, width = raw.shape
    projected = torch.nn.functional.linear(raw.flatten(0, 1).float(), projection)
    output = torch.empty((groups, width), device=raw.device, dtype=raw.dtype)
    _pool_norm_kernel[(groups,)](
        projected,
        ape,
        gamma,
        output,
        ratio,
        width,
        epsilon,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


@triton.jit(do_not_specialize=["rows", "epsilon"])
def _index_pool_mean_square(keys, stats, rows, epsilon, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    channel = tl.arange(0, 128)
    valid = row < rows
    key = tl.load(keys + row[:, None] * 128 + channel[None, :], valid[:, None], other=0).to(tl.float32)
    mean = tl.sum(key * key, axis=1) * (1.0 / 128.0)
    tl.store(stats + row, mean + epsilon, valid)


def token_key_norm_inverse(keys, epsilon):
    rows = keys.shape[0]
    stats = torch.empty(rows, dtype=torch.float32, device=keys.device)
    tile = 16
    _index_pool_mean_square[(triton.cdiv(rows, tile),)](keys, stats, rows, epsilon, tile, enable_fp_fusion=False)
    return stats.rsqrt()
