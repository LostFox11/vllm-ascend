# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash gather engram lookback."""

from __future__ import annotations

from vllm.triton_utils import triton

from vllm_ascend.ops.triton.engram_lookback import _gather_lookback_kernel


def gather_engram_lookback(output, idx_mapping, num_computed_tokens, all_token_ids):
    """Gather each request's preceding tokens into its preallocated history row."""
    num_reqs, depth = output.shape
    if num_reqs:
        _gather_lookback_kernel[(num_reqs,)](
            output,
            idx_mapping,
            num_computed_tokens,
            all_token_ids,
            all_token_ids.stride(0),
            num_reqs,
            DEPTH=depth,
            BLOCK_DEPTH=triton.next_power_of_2(depth),
        )
