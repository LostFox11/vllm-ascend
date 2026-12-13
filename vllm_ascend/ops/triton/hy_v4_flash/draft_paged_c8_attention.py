# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly draft paged c8 attention."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

from .merge_paged_c8_partitions import merge_paged_c8_partitions
from .prepare_paged_c8_metadata import prepare_paged_c8_metadata

# Native QSFA limits each draft attention invocation to eight requests.
ATTENTION_BATCH_CHUNK = 8
# CANN QSFA per-tile, index-only absorbed MLA ABI.
_QUANT_PER_TILE = 2
_SPARSE_INDICES_ONLY = 0
_MLA_ABSORB = 2
_COMBINED_SCALE = 1


@triton.jit
def _write_draft_c8_rows(cache, rows, slots, ROW_WORDS: tl.constexpr, C8_WORDS: tl.constexpr, TILE: tl.constexpr):
    token = tl.program_id(0)
    slot = tl.load(slots + token)
    words = tl.arange(0, TILE)
    live = (slot >= 0) & (words < C8_WORDS)
    value = tl.load(rows + token * C8_WORDS + words, live, 0)
    tl.store(cache + slot * ROW_WORDS + words, value, live)


def draft_paged_c8_attention(
    query: torch.Tensor,
    cache: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    query_kv: torch.Tensor,
    query_slots: torch.Tensor,
    positions: torch.Tensor,
    selected: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Write the draft C8 fields and attend over both partitions of the target pages."""
    indices, tables, lengths, partition_live = prepare_paged_c8_metadata(
        selected, positions, block_table, block_size, query_slots, index_alignment=SFA_QSFA_TILE_SIZE
    )
    c8_words = C8_ROW_BYTES // torch.int32.itemsize
    _write_draft_c8_rows[(query_slots.numel(),)](
        cache.view(torch.int32),
        query_kv.view(torch.int32),
        query_slots,
        ROW_WORDS=cache.shape[1] // torch.int32.itemsize,
        C8_WORDS=c8_words,
        TILE=triton.next_power_of_2(c8_words),
    )
    packed = cache.view(-1, block_size, 1, cache.shape[-1]).view(torch.float8_e4m3fn)
    context, maximum, sums = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
        query=torch.cat((query, query))[:, None],
        key=packed,
        value=packed,
        sparse_indices=indices,
        scale_value=scale,
        key_quant_mode=_QUANT_PER_TILE,
        value_quant_mode=_QUANT_PER_TILE,
        sparse_mode=_SPARSE_INDICES_ONLY,
        attention_mode=_MLA_ABSORB,
        quant_scale_repo_mode=_COMBINED_SCALE,
        return_softmax_lse=True,
        layout_query="BSND",
        layout_kv="PA_BSND",
        block_table=tables,
        actual_seq_lengths_kv=lengths,
    )
    return merge_paged_c8_partitions(context, maximum, sums, partition_live, sink)
