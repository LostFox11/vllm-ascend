# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from functools import lru_cache

import torch


@lru_cache(None)
def band_mask(device):
    return torch.triu(torch.ones(2048, 2048, device=device, dtype=torch.int8), diagonal=1)


def attend(query, cache, table, seq_lens, block_size, sink, scale, shared):
    """Reuse device lengths and metadata within one forward, never physical page IDs."""
    from cann_ops_transformer.ops import flash_mla, flash_mla_metadata

    batch = seq_lens.numel()
    pages = (512 + 5 + 2 * block_size - 2) // block_size
    capacity = pages * block_size
    args = dict(max_seqlen_q=6, max_seqlen_kv=capacity, mask_mode=4, win_left=511, win_right=0, layout_q="BSND")
    key = ("band_plan", block_size, batch)
    plan = shared.get(key)
    if plan is None:
        # Include the earliest of the six verification windows, aligned down to a page.
        ends = seq_lens.long().clamp_min(6)
        first = (ends - 517).clamp_min(0) // block_size
        used = (ends - first * block_size).int().contiguous()
        logical = first[:, None] + torch.arange(pages, device=query.device, dtype=torch.long)
        logical = torch.where(logical * block_size < ends[:, None], logical, first[:, None])
        metadata = flash_mla_metadata(used, 64, 1, **args)
        shared[key] = plan = (logical, used, metadata)
    logical, used, metadata = plan
    # Page IDs belong to this layer's cache group.
    physical = table.gather(1, logical).int().contiguous()
    pool = cache.view(-1, block_size, 1, 576)
    output, _ = flash_mla(
        query.reshape(batch, 6, 64, 576).contiguous(),
        pool,
        block_table=physical,
        cache_seqlens=used,
        sinks=sink,
        attn_mask=band_mask(query.device),
        metadata=metadata,
        softmax_scale=scale,
        **args,
    )
    return output.reshape(-1, 64, 512)
