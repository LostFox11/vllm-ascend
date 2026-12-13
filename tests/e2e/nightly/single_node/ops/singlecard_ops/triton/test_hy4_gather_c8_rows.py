# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import pack_c8_components
from vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention import gather_c8_rows, read_c8_banded
from vllm_ascend.ops.triton.hy_v4_flash.gather_paged_field import (
    copy_paged_cache_lanes,
    gather_packed_c8_rows,
    gather_paged_field,
)

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("block_size,candidates", [(64, 1), (128, 2048)])
@torch.inference_mode()
def test_native_gather_preserves_pages_fp8_scales_rope_and_padding(block_size, candidates):
    torch.manual_seed(1024)
    count, queries = block_size * 4, 6
    latent = torch.randn(count, 1, 512, device="npu", dtype=torch.bfloat16)
    rope = torch.randn(count, 64, device="npu", dtype=torch.bfloat16)
    payload, scales = torch_npu.npu_dynamic_block_quant(
        latent, dst_type=torch.float8_e4m3fn, row_block_size=1, col_block_size=128
    )
    packed = pack_c8_components(payload, rope, scales)
    cache = torch.zeros(count, 688, device="npu", dtype=torch.uint8)
    cache[:, :656] = packed
    table = torch.tensor([3, 1, 0, 2], device="npu", dtype=torch.int32)
    positions = torch.randint(count, (queries, candidates), device="npu", dtype=torch.int64)
    positions[0] = -1
    positions[:, ::7] = -1
    actual = gather_c8_rows(cache, table, block_size, positions).cpu()
    p = payload.cpu().float().reshape(count, 4, 128)
    dequantized = (p * scales.cpu().reshape(count, 4, 1)).flatten(1)
    rows = torch.cat((dequantized, rope.cpu().float()), dim=-1)
    pos = positions.cpu().clamp_min(0)
    physical = table.cpu()[pos // block_size].long() * block_size + pos % block_size
    expected = rows[physical].masked_fill((positions.cpu() < 0)[..., None], 0)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    key, value = read_c8_banded(cache, table, block_size, count - 1)
    logical = torch.arange(count - 1)
    physical = table.cpu()[logical // block_size].long() * block_size + logical % block_size
    assert torch.equal(key.cpu(), rows[physical].bfloat16())
    assert torch.equal(value.cpu(), rows[physical, :512].bfloat16())


@pytest.mark.parametrize(
    "kind,count",
    [("field", 0), ("field", 17), ("raw", 65), ("range", 63), ("range", 64), ("range", 65)],
)
@torch.inference_mode()
def test_paged_fields_preserve_bytes_strides_and_changed_graph_tables(kind, count):
    block_size, batch = 64, 2
    stride = 2 if kind == "raw" else 1
    generator = torch.Generator().manual_seed(1024)
    source = torch.randint(256, (16 * block_size, 1000 * stride), dtype=torch.uint8, generator=generator)
    device_storage = source.to("npu")
    cache = device_storage[:, ::stride]
    tables = torch.arange(16, dtype=torch.int64).reshape(batch, 8)[:, ::2]
    device_tables = torch.empty(batch, 8, dtype=torch.int64, device="npu")[:, ::2]
    device_tables.copy_(tables)
    positions = torch.arange(batch * count).reshape(batch, count).remainder(256)
    if kind == "raw":
        positions[:, ::7] = -1
        device_positions = torch.empty(batch, count * 2, dtype=torch.int64, device="npu")[:, ::2]
        device_positions.copy_(positions)
    else:
        device_positions = positions.to("npu")
    first, width = (0, 656) if kind == "raw" else (936, 64)

    def gather():
        if kind == "range":
            return copy_paged_cache_lanes(cache, device_tables[0].contiguous(), count, first, width)
        if kind == "raw":
            return gather_packed_c8_rows(cache, device_tables, block_size, device_positions)
        return gather_paged_field(cache, device_tables, device_positions, block_size, first, first + width)

    def expected():
        pos = torch.arange(count)[None] if kind == "range" else positions.clamp_min(0)
        table = tables[:1] if kind == "range" else tables
        physical = table.gather(1, pos // block_size) * block_size + pos % block_size
        result = cache.cpu()[physical, first : first + width]
        return result[0] if kind == "range" else result

    gather()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = gather()
    previous = None
    for _ in range(2):
        tables = tables.flip(1)
        device_tables.copy_(tables)
        graph.replay()
        torch.npu.synchronize()
        actual = output.cpu()
        assert torch.equal(actual, expected())
        if count and previous is not None:
            assert not torch.equal(actual, previous)
        previous = actual
