# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-launch vocabulary-shard indices with optional padding-row selection."""

import torch
from vllm.triton_utils import tl, triton

_VOCAB_INDEX_TILE = 512


@triton.jit
def rank_local_vocab_index(token, org_start, org_end, added_start, added_end, added_local, invalid_index):
    original = (token >= org_start) & (token < org_end)
    added = (token >= added_start) & (token < added_end)
    slot = tl.where(original, token - org_start, token - added_start + added_local)
    valid = original | added
    return tl.where(valid, slot, invalid_index), valid


@triton.jit(do_not_specialize=["rows", "org_start", "org_end", "added_start", "added_end", "added_local"])
def _mask_vocab_indices_kernel(
    tokens_ptr,
    indices_ptr,
    padding_ptr,
    rows,
    org_start,
    org_end,
    added_start,
    added_end,
    added_local,
    invalid_index,
    TILE: tl.constexpr,
    WRITE_MASK: tl.constexpr,
):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    token = tl.load(tokens_ptr + row, row < rows, other=-1)
    index, valid = rank_local_vocab_index(
        token,
        org_start,
        org_end,
        added_start,
        added_end,
        added_local,
        invalid_index,
    )
    tl.store(indices_ptr + row, index, row < rows)
    if WRITE_MASK:
        tl.store(padding_ptr + row, ~valid, row < rows)


def vocab_indices(tokens, shard, *, padding_index=None):
    """Map contiguous token IDs into one shard without modifying the input.

    With padding_index, invalid tokens select that row and only INT32 indices
    are returned. Otherwise return INT64 indices (invalid=0) and a BOOL mask.
    """
    rows = tokens.numel()
    write_mask = padding_index is None
    indices = torch.empty_like(tokens, dtype=torch.int64 if write_mask else torch.int32)
    padding = torch.empty_like(tokens, dtype=torch.bool) if write_mask else None
    added_local = shard.org_vocab_end_index - shard.org_vocab_start_index + shard.num_org_vocab_padding
    if rows == 0:
        return indices, padding
    tile = _VOCAB_INDEX_TILE
    _mask_vocab_indices_kernel[(triton.cdiv(rows, tile),)](
        tokens,
        indices,
        padding,
        rows,
        shard.org_vocab_start_index,
        shard.org_vocab_end_index,
        shard.added_vocab_start_index,
        shard.added_vocab_end_index,
        added_local,
        0 if write_mask else padding_index,
        tile,
        write_mask,
    )
    return indices, padding
