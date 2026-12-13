# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram layout adapters for the common grouped RMSNorm."""

import torch

from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu


def fused_lookup_norm(source, hashes, gamma, epsilon, output_dtype):
    tokens, heads, width = source.shape
    output = torch.empty(source.shape, device=source.device, dtype=output_dtype)
    if tokens:
        layer_norm_fwd_npu(
            source.flatten(1),
            gamma.flatten(),
            None,
            epsilon,
            out=output.flatten(1),
            group_size=width,
            is_rms_norm=True,
            row_mask=hashes.contiguous(),
            rstd_mode="rsqrt",
            return_rstd=False,
        )
    return output


def apply_lookup_norm(rows, gamma, dtype, eps, *, inverse=None):
    tokens, heads, width = rows.shape
    output = torch.empty_like(rows, dtype=dtype)
    if tokens:
        layer_norm_fwd_npu(
            rows.flatten(1),
            gamma.flatten(),
            None,
            eps,
            out=output.flatten(1),
            group_size=width,
            is_rms_norm=True,
            inverse=None if inverse is None else inverse.reshape(tokens, heads),
            rstd_mode="corrected_reciprocal",
            return_rstd=False,
        )
    return output
