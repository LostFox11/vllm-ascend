# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, pack_c8_components
from vllm_ascend.models.hy_v4_flash.attention_ops import (
    attend_compact_c8,
    attend_paged_swa_c8,
    prepare_shared_swa_c8,
)
from vllm_ascend.models.hy_v4_flash.cache import gather_paged_field


@pytest.mark.parametrize("batch", [1, 8])
def test_c8_window_union_preserves_short_long_and_padded_queries(batch):
    if not is_950():
        pytest.skip("Native C8 sparse attention requires Ascend 950.")
    torch.manual_seed(1208)
    page_size, pages, window, queries, heads = 64, 40, 512, 6, 64
    dtype = torch.bfloat16
    latent = torch.randn((pages * page_size, 512), device="npu", dtype=dtype) * 0.1
    rope = torch.randn((pages * page_size, 64), device="npu", dtype=dtype) * 0.1
    codes, scales = torch_npu.npu_dynamic_block_quant(
        latent[:, None], dst_type=torch.float8_e4m3fn, row_block_size=1, col_block_size=128
    )
    raw_c8 = pack_c8_components(codes, rope, scales)
    state = torch.full((raw_c8.shape[0], 344), 0x5A, device=raw_c8.device, dtype=torch.uint8)
    cache = torch.cat((raw_c8, state), dim=-1)
    table = torch.randint(0, pages, (batch, 2050), device="npu", dtype=torch.int32)
    seq_lens = torch.full((batch,), 131043, device="npu", dtype=torch.int64)
    seq_lens[0] = 17
    logical = seq_lens[:, None] - queries + torch.arange(queries, device="npu")
    logical[-1, 2] = -1
    lengths = (logical + 1).clamp(0, window)
    starts = (logical + 1 - window).clamp_min(0)
    lanes = torch.arange(window, device="npu")
    positions = (starts[..., None] + lanes).masked_fill(lanes >= lengths[..., None], -1)
    old_rows = gather_paged_field(cache, table, positions.clamp_min(0).flatten(1), page_size, 0, C8_ROW_BYTES)
    query = torch.randn((batch * queries, heads, 576), device="npu", dtype=dtype) * 0.1
    sink = torch.randn((heads,), device="npu", dtype=torch.float32)
    scale = 576**-0.5
    expected = attend_compact_c8(
        query, old_rows.view(batch * queries, window, -1), positions.flatten(0, 1), sink, scale
    )

    def shared():
        read, offsets, local_table, local_page_size = prepare_shared_swa_c8(starts, lengths, seq_lens, window)
        packed = gather_paged_field(cache, table, read, page_size, 0, C8_ROW_BYTES)
        return attend_paged_swa_c8(
            query, packed.view(-1, C8_ROW_BYTES), local_table, local_page_size, offsets, lengths, window, sink, scale
        )

    got = shared()
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    graph = torch.npu.NPUGraph()
    torch.npu.synchronize()
    with torch.npu.graph(graph):
        replay = shared()
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(replay, expected, rtol=0, atol=0)
