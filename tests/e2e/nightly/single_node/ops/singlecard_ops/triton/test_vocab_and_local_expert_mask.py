# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared fused masking: exact indices, conversion, empty input and graph replay."""

# ruff: noqa: E402 -- skip unavailable backends before importing operator modules.
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.local_expert_mask import mask_local_experts
from vllm_ascend.ops.triton.vocab_parallel_embedding import vocab_indices


@pytest.fixture(autouse=True)
def require_950():
    if not torch.npu.is_available() or not is_950():
        pytest.skip("requires Ascend 950; other devices are not qualified here")
    torch.npu.set_device(0)
    torch.manual_seed(1024)


@pytest.mark.parametrize("rows", [0, 1, 512, 1025])
@pytest.mark.parametrize("padding_index", [None, 48])
def test_vocab_shards_match_index_reference_across_replays(rows, padding_index):
    shard = SimpleNamespace(
        org_vocab_start_index=16,
        org_vocab_end_index=48,
        num_org_vocab_padding=8,
        added_vocab_start_index=64,
        added_vocab_end_index=72,
    )
    tokens = torch.randint(-5, 88, (rows,), device="npu", dtype=torch.int32)
    vocab_indices(tokens, shard, padding_index=padding_index)
    if rows:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            indices, padding = vocab_indices(tokens, shard, padding_index=padding_index)
    else:
        indices, padding = vocab_indices(tokens, shard, padding_index=padding_index)
    for _ in range(2):
        tokens.copy_(tokens.roll(1))
        if rows:
            graph.replay()
        valid_original = (tokens >= 16) & (tokens < 48)
        valid_added = (tokens >= 64) & (tokens < 72)
        valid = valid_original | valid_added
        expected = torch.where(valid_original, tokens - 16, tokens - 64 + 40)
        expected = torch.where(valid, expected, 0 if padding_index is None else padding_index)
        assert torch.equal(indices, expected.to(indices.dtype))
        assert indices.dtype == (torch.int64 if padding_index is None else torch.int32)
        if padding_index is None:
            assert torch.equal(padding, ~valid)
        else:
            assert padding is None


@pytest.mark.parametrize("rows", [0, 1, 512, 1025])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_local_expert_mask_matches_torch_negative_indices_and_conversion(rows, dtype):
    expert_map = torch.arange(512, device="npu", dtype=torch.int32)
    expert_map[::3] = -1
    ids = torch.randint(-512, 512, (rows, 16), device="npu", dtype=torch.int32)
    weights = torch.randn(rows, 16, device="npu")
    original_ids = ids.clone()
    mask_local_experts(expert_map, ids, weights, dtype=dtype)
    if rows:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = mask_local_experts(expert_map, ids, weights, dtype=dtype)
    else:
        output = mask_local_experts(expert_map, ids, weights, dtype=dtype)
    for factor in (1.0, 0.5):
        weights.mul_(factor)
        original_weights = weights.clone()
        expected = (weights * (expert_map[ids.long()] != -1)).to(dtype)
        if rows:
            graph.replay()
        assert torch.equal(output, expected)
        assert torch.equal(ids, original_ids)
        assert torch.equal(weights, original_weights)
        assert output.dtype == dtype
