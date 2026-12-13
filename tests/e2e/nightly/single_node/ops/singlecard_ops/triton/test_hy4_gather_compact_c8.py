# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import pack_c8_components
from vllm_ascend.ops.triton.hy_v4_flash import c8_layout as c8_layout_ops
from vllm_ascend.ops.triton.hy_v4_flash import gather_c8_rows as gather_c8_rows_ops
from vllm_ascend.ops.triton.hy_v4_flash import gather_compact_c8 as gather_compact_c8_ops

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize(
    "batch,queries,candidates",
    [
        (1, 0, 32),
        (1, 1, 0),
        (1, 1, 32),
        (8, 6, 512),
        (16, 6, 2048),
        (32, 6, 2048),
        (1, 1, 2049),
        (1, 1, 4096),
        (1, 1, 8192),
        (1, 1, 8193),
    ],
)
@torch.inference_mode()
def test_compact_c8_keeps_request_tables_order_and_graph_buffers(batch, queries, candidates, monkeypatch):
    block_size, blocks = 64, batch * 8
    rows = blocks * block_size
    latent = torch.arange(rows).remainder(32).float()[:, None].expand(-1, 512).contiguous()
    rope = latent[:, :64].bfloat16()
    scales = torch.full((rows, 4), 0.5)
    payload = pack_c8_components(latent.to(torch.float8_e4m3fn).to("npu"), rope.to("npu"), scales.to("npu"))
    cache = torch.zeros(rows, 1000, device="npu", dtype=torch.uint8)
    cache[:, :656] = payload
    table = torch.arange(blocks, dtype=torch.int32).reshape(batch, 8)[:, ::2]
    positions = torch.arange(batch * queries * candidates).reshape(batch * queries, candidates).remainder(256)
    positions[:, ::7] = -1
    if batch > 1:
        positions[0] = -1
    expected = torch.zeros(batch * queries, candidates, 576, dtype=torch.bfloat16)
    invalid = torch.ones(batch * queries, 1, 1, candidates, dtype=torch.bool)
    # Compare against the stored FP8 codes, including their initial rounding.
    decoded = torch.cat((latent.to(torch.float8_e4m3fn).float() * 0.5, rope.float()), -1).bfloat16()
    for row, ids in enumerate(positions):
        ids = ids[ids >= 0]
        physical = table[row // queries, ids // block_size].long() * block_size + ids % block_size
        expected[row, : ids.numel()] = decoded[physical]
        invalid[row, :, :, : ids.numel()] = False
    storage = torch.full((batch * queries + 1, candidates, 576), float("nan"), device="npu", dtype=torch.bfloat16)
    mask = torch.empty_like(invalid, device="npu")
    output = c8_layout_ops.PackedC8KV(storage[:-1], mask)

    def reject_fallback(*args, **kwargs):
        raise AssertionError("Supported C8 layouts must retain the fused gather")

    if candidates <= 8192:
        monkeypatch.setattr(gather_c8_rows_ops, "gather_c8_rows_torch", reject_fallback)
    if batch == 1:
        actual = gather_compact_c8_ops.gather_compact_c8_packed_rows(
            cache, table[0].contiguous().to("npu"), block_size, positions.to("npu"), output=output
        )
    else:
        tables = torch.arange(blocks, dtype=torch.int32, device="npu").reshape(batch, 8)[:, ::2]
        strided = torch.empty(batch * queries, candidates * 2, dtype=positions.dtype, device="npu")[:, ::2]
        strided.copy_(positions)
        actual = gather_compact_c8_ops.gather_compact_c8_batch(
            cache, tables, block_size, strided, queries, output=output
        )
    assert actual.values is output.values and actual.mask is mask
    assert torch.equal(actual.values.cpu(), expected)
    assert torch.equal(actual.mask.cpu(), invalid)
    assert torch.isnan(storage[-1].cpu()).all()


@pytest.mark.parametrize("batch,candidates", [(8, 512), (32, 512), (2, 8192)])
@torch.inference_mode()
def test_compact_c8_graph_replay_reads_changed_pages_and_masks(batch, candidates):
    queries, block_size = 6, 64
    tokens = batch * 4 * block_size
    rope = torch.arange(tokens).remainder(97).bfloat16()[:, None].expand(-1, 64).contiguous()
    payload = pack_c8_components(torch.ones(tokens, 512).to(torch.float8_e4m3fn), rope, torch.full((tokens, 4), 0.5))
    cache = torch.zeros(tokens, 1000, dtype=torch.uint8)
    cache[:, :656] = payload
    tables = torch.arange(batch * 4, dtype=torch.int32).reshape(batch, 4)
    positions = torch.arange(batch * queries * candidates).reshape(batch * queries, candidates).remainder(256)
    device_cache, device_tables, device_positions = cache.to("npu"), tables.to("npu"), positions.to("npu")
    output = gather_compact_c8_ops.empty_packed_c8_rows(batch * queries, candidates, torch.device("npu"))

    def gather():
        return gather_compact_c8_ops.gather_compact_c8_batch(
            device_cache, device_tables, block_size, device_positions, queries, output=output
        )

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        gather()
        gather()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        gather()
    pointers = output.values.data_ptr(), output.mask.data_ptr()
    for iteration in range(3):
        tables = tables.flip(1)
        positions = (positions.clamp_min(0) + 17).remainder(256)
        positions[:, iteration::7] = -1
        positions[iteration] = -1
        with torch.npu.stream(stream):
            device_tables.copy_(tables)
            device_positions.copy_(positions)
            graph.replay()
        stream.synchronize()
        expected = gather_compact_c8_ops.gather_compact_c8_batch(
            cache,
            tables,
            block_size,
            positions,
            queries,
            output=gather_compact_c8_ops.empty_packed_c8_rows(batch * queries, candidates, torch.device("cpu")),
        )
        assert torch.equal(output.values.cpu(), expected.values)
        assert torch.equal(output.mask.cpu(), expected.mask)
        assert pointers == (output.values.data_ptr(), output.mask.data_ptr())
