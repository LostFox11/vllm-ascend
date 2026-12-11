# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.ops.triton.spec_decode.dfly_paged_c8 import merge_paged_c8_partitions, prepare_paged_c8_metadata


@pytest.mark.parametrize(("batch", "page_count", "column_stride"), [(2, 32, 1), (3, 2080, 2)])
def test_paged_c8_metadata_and_merge(batch, page_count, column_stride):
    queries, heads, value_dim, block_size = 6, 32, 512, 64
    count = batch * queries
    selected = torch.full((batch, queries, 2048 + queries), -1, dtype=torch.int32)
    positions = torch.arange(queries, dtype=torch.int32).expand(batch, -1).clone()
    positions[:-1] += 75
    selected[:-1, :, 0] = 3
    selected[:-1, :, 2] = 66
    causal = torch.tril(torch.ones(queries, queries, dtype=torch.bool))
    selected[:-1, :, -queries:] = (75 + torch.arange(queries)).masked_fill(~causal, -1)
    selected[0, 1, -queries] = -1
    table = torch.arange(batch * page_count * column_stride, device="npu", dtype=torch.int32)
    table = table.view(batch, -1)[:, ::column_stride]
    scratch_page = batch * page_count * column_stride

    indices, tables, lengths, live, slots = prepare_paged_c8_metadata(
        selected.npu(), positions.npu(), table, block_size, scratch_page, index_alignment=SFA_QSFA_TILE_SIZE
    )

    history = selected[:, :, :-queries].clone()
    history[:-1, :, 1] = 66
    history[:, :, 2] = -1
    local = torch.full_like(history, -1)
    local[:-1, :, :queries] = torch.arange(queries).masked_fill(~causal, -1)
    local[0, 1, :2] = torch.tensor([1, -1], dtype=torch.int32)
    torch.testing.assert_close(indices.view(2 * count, -1).cpu(), torch.cat((history, local)).flatten(0, 1))
    scratch_pages = scratch_page + torch.arange(batch, dtype=torch.int32)
    expected_tables = torch.cat((table.cpu(), scratch_pages[:, None].expand(-1, page_count)))
    torch.testing.assert_close(tables.cpu(), expected_tables.repeat_interleave(queries, dim=0))
    expected_slots = scratch_pages.long()[:, None] * block_size + torch.arange(queries)
    torch.testing.assert_close(slots.cpu(), expected_slots.flatten())
    history_lengths = positions[:, :1].clamp_min(1).expand(-1, queries)
    torch.testing.assert_close(
        lengths.cpu(), torch.cat((history_lengths.flatten(), torch.full_like(positions.flatten(), queries)))
    )
    live_queries = (torch.arange(batch) < batch - 1).repeat_interleave(queries).repeat(2)
    torch.testing.assert_close(live.cpu(), live_queries)

    rng = torch.Generator().manual_seed(11)
    maximum = torch.randn(2, count, heads, generator=rng)
    sinks = torch.randn(heads, generator=rng)
    sinks[0] = -torch.inf
    context = torch.randn(2, count, heads, value_dim, generator=rng).bfloat16()
    sums = torch.ones_like(maximum)
    output = merge_paged_c8_partitions(
        context.flatten(0, 1).npu(), maximum.flatten(0, 1).npu(), sums.flatten(0, 1).npu(), live, sinks.npu()
    )
    sinks = torch.where(live_queries[:count, None], sinks, 0)
    logits = torch.cat((maximum.masked_fill(~live_queries.view(2, count, 1), -torch.inf), sinks[None]))
    reference = (logits.softmax(0)[:2, ..., None] * context.float()).sum(0).bfloat16()
    torch.testing.assert_close(output.cpu(), reference, atol=2**-6, rtol=2**-6)
