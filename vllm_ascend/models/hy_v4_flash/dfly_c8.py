# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Paged C8 attention for HY4 DFly draft queries."""

import torch

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.ops.triton.hy_v4_flash.cache import write_c8_rows
from vllm_ascend.ops.triton.spec_decode.dfly_paged_c8 import merge_paged_c8_partitions, prepare_paged_c8_metadata

# QSFA ABI modes for absorbed MLA with packed NoPE, RoPE and tile scales.
_QSFA_QUANT_PER_TILE = 2
_QSFA_SPARSE_INDICES_ONLY = 0
_QSFA_MLA_ABSORB = 2
_QSFA_COMBINED_SCALE = 1


def draft_paged_c8_attention(
    query,
    cache,
    block_table,
    block_size,
    scratch_first_page,
    payload,
    rope,
    scales,
    positions,
    selected,
    sink,
    scale,
):
    """Attend to target pages and local draft rows with one batched QSFA call.

    The BF16 query is [batch * queries, heads, head_dim]. The uint8 cache
    contains contiguous packed C8 rows. Write only its scratch pages starting
    at scratch_first_page, leaving the historical pages and inputs intact.
    Return [batch * queries, heads, value_dim] in the query dtype.
    """
    if cache.ndim != 2 or not cache.is_contiguous() or cache.element_size() != payload.element_size():
        raise ValueError("Paged C8 requires a contiguous cache with the same element size as the payload")
    batch = selected.shape[0]
    end_row = (scratch_first_page + batch) * block_size
    if scratch_first_page < 0 or end_row > cache.shape[0]:
        raise ValueError("HY4 DFly C8 scratch pages exceed the cache allocation")
    indices, tables, lengths, partition_live, slots = prepare_paged_c8_metadata(
        selected, positions, block_table, block_size, scratch_first_page, index_alignment=SFA_QSFA_TILE_SIZE
    )
    write_c8_rows(cache, slots, payload, rope, scales)
    packed = cache[:end_row]
    packed = packed.view(-1, block_size, 1, cache.shape[-1]).view(payload.dtype)
    # Both partitions read the same paged C8 allocation. Batched rows share
    # the operator launch while retaining independent softmax statistics.
    context, maximum, sums = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
        query=torch.cat((query, query))[:, None],
        key=packed,
        value=packed,
        sparse_indices=indices,
        scale_value=scale,
        key_quant_mode=_QSFA_QUANT_PER_TILE,
        value_quant_mode=_QSFA_QUANT_PER_TILE,
        sparse_mode=_QSFA_SPARSE_INDICES_ONLY,
        attention_mode=_QSFA_MLA_ABSORB,
        quant_scale_repo_mode=_QSFA_COMBINED_SCALE,
        return_softmax_lse=True,
        layout_query="BSND",
        layout_kv="PA_BSND",
        block_table=tables,
        actual_seq_lengths_kv=lengths,
    )
    return merge_paged_c8_partitions(context, maximum, sums, partition_live, sink)
