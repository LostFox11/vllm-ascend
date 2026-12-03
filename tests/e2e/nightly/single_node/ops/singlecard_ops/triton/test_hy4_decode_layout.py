# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bitwise and graph-replay checks for Decode data preparation, not attention math."""

import pytest
import torch
from vllm_ascend.device.device_config import is_950

from vllm_ascend.models.hy_v4_flash.attention_ops import _indexpool_selection_geometry
from vllm_ascend.models.hy_v4_flash.rope_layout import pack_decode_rotary_inputs

pytestmark = pytest.mark.skipif(not is_950(), reason="HY4 Decode targets Ascend 950")


@pytest.mark.parametrize(
    "rows,heads", [(6, 1), (6, 32), (8, 64), (18, 64), (48, 64), (96, 128), (97, 64), (192, 64), (384, 64)]
)
def test_decode_rotary_pack_preserves_bf16_bits_and_replay(rows, heads):
    # Include raw BF16 bit patterns in the larger cases: NaNs, infinities,
    # subnormals and signed zero must be copied without FP32 conversion.
    query_storage = torch.arange(rows * heads * 256, dtype=torch.int64).to(torch.int16).view(torch.bfloat16)
    key_storage = torch.arange(rows * 576, dtype=torch.int64).to(torch.int16).view(torch.bfloat16)
    query_storage = query_storage.reshape(rows, heads, 256).to("npu")
    key_storage = key_storage.reshape(rows, 576).to("npu")
    query, key = query_storage[..., -64:], key_storage[..., -64:]
    initial = pack_decode_rotary_inputs(query, key)
    assert initial is not None
    for actual, reference in zip(initial, (query.reshape(rows, -1).contiguous(), key.contiguous())):
        assert torch.equal(actual.view(torch.int16).cpu(), reference.view(torch.int16).cpu())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = pack_decode_rotary_inputs(query, key)
    for bits in [0x0000, 0x8000, 0x7FC1, 0xFFFF]:
        query_storage.view(torch.int16).fill_(bits if bits < 0x8000 else bits - 0x10000)
        key_storage.view(torch.int16).copy_(query_storage.view(torch.int16).flatten()[:1].expand_as(key_storage))
        graph.replay()
        expected = query.reshape(rows, -1).contiguous(), key.contiguous()
        for actual, reference in zip(outputs, expected):
            assert actual.is_contiguous()
            assert torch.equal(actual.view(torch.int16).cpu(), reference.view(torch.int16).cpu())


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("rows,stride", [(1, 1), (6, 2), (8, 1), (48, 3), (128, 1)])
def test_selection_integer_geometry_matches_original_and_replays(dtype, rows, stride):
    storage = torch.zeros(rows * stride, device="npu", dtype=dtype)
    visible = storage[::stride]
    _indexpool_selection_geometry(visible)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = _indexpool_selection_geometry(visible)
    boundaries = [-5, -4, -1, 0, 3, 2047, 2048, 131071, torch.iinfo(dtype).max]
    if dtype == torch.int64:
        boundaries += [2**33 - 1, 2**33, 2**33 + 2048]
    for boundary in boundaries:
        visible.fill_(boundary)
        graph.replay()
        cutoff = visible // 4
        expected = cutoff[-1:].int().clamp_min(512), (visible[-1:] % 4).int(), cutoff, torch.arange(4, device="npu")
        for output, reference in zip(actual, expected):
            assert output.dtype == reference.dtype
            assert torch.equal(output.cpu(), reference.cpu())


def test_decode_rotary_pack_unsupported_shape_retains_fallback():
    for rows, width, dtype in [
        (0, 64, torch.bfloat16),
        (1, 64, torch.bfloat16),
        (8, 32, torch.bfloat16),
        (8, 64, torch.float32),
    ]:
        # Keep the projection strides used by the Decode caller.
        query = torch.empty(rows, 64, width * 2, device="npu", dtype=dtype)[..., -width:]
        key = torch.empty(rows, width * 2, device="npu", dtype=dtype)[..., -width:]
        assert pack_decode_rotary_inputs(query, key) is None
