# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contracts for packed C8 and layout-only fusion fallbacks."""

import pickle
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from vllm_ascend.models.hy_v4_flash import attention
from vllm_ascend.models.hy_v4_flash import cache as cache_ops
from vllm_ascend.models.hy_v4_flash.attention_ops import native_mla_context
from vllm_ascend.models.hy_v4_flash.fia_lengths import CompactFIAKV, PackedC8KV
from vllm_ascend.models.hy_v4_flash.rope_layout import pack_rope_inputs


@pytest.mark.parametrize("layout", ["dense", "compact", "packed"])
def test_native_fia_adapter_accepts_shared_compaction_layout(layout):
    from vllm_ascend.models.hy_v4_flash.attention_ops import _fia_kv_inputs
    from vllm_ascend.models.hy_v4_flash.cache import CompactKV, compact_kv_rows

    selected = torch.tensor([[-1, 3, -1, 7]])
    values = torch.arange(4 * 576).reshape(1, 4, 576).float()
    query = torch.zeros(1, 2, 576, dtype=torch.bfloat16)
    nope, rope = compact_kv_rows(selected, values[:, :, None, :512], values[:, :, None, 512:])
    mask = torch.tensor([[[[False, False, True, True]]]])
    if layout == "compact":
        rows = CompactKV(nope, rope, mask)
    elif layout == "packed":
        rows = PackedC8KV(torch.cat((nope[:, :, 0], rope[:, :, 0]), -1).bfloat16(), mask)
    else:
        rows = values
    actual_nope, actual_rope = _fia_kv_inputs(query, selected, rows)
    torch.testing.assert_close(actual_nope, nope.bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(actual_rope, rope.bfloat16(), rtol=0, atol=0)
    assert actual_nope.is_contiguous() and actual_rope.is_contiguous()


def test_restored_native_attention_dispatches_to_cann_with_host_lengths(monkeypatch):
    from types import SimpleNamespace

    from vllm_ascend.models.hy_v4_flash import attention_ops
    from vllm_ascend.models.hy_v4_flash.fia_lengths import FIALengthProvider

    tensor = torch.zeros(1, 2, 576, dtype=torch.bfloat16)

    class NativeQuery:
        device = SimpleNamespace(type="npu")
        dtype = tensor.dtype
        shape = tensor.shape

        def __getitem__(self, index):
            return tensor[index]

    selected = torch.tensor([[-1, 0, 1, 2]])
    kv = torch.zeros(1, 4, 576, dtype=torch.float32)
    metadata = SimpleNamespace(seq_lens=[3], query_start_loc=[0, 1])
    provider = FIALengthProvider("layer", 0, 1, 4, 512)
    calls = []

    def native_op(**kwargs):
        calls.append(kwargs)
        return torch.ones(1, 1, 2, 512, dtype=torch.bfloat16), torch.zeros(1, 2, 1, 1)

    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(attention_ops.torch_npu, "npu_fused_infer_attention_score_v2", native_op)
    monkeypatch.setattr(attention_ops, "fused_sink_context", lambda context, *args: context)
    result = native_mla_context(
        NativeQuery(), selected, kv, torch.zeros(2), 1.0, length_provider=provider, metadata=metadata
    )
    assert result.shape == (1, 2, 512)
    assert len(calls) == 1
    assert calls[0]["actual_seq_kvlen"] == [3]
    assert calls[0]["key"].dtype == torch.bfloat16
    assert calls[0]["return_softmax_lse"] is True


@pytest.mark.parametrize("values_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("query_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_scores", [False, True])
@pytest.mark.parametrize("empty_row", [False, True])
def test_packed_c8_keeps_mask_and_precomputed_score_permutation(with_scores, empty_row, values_dtype, query_dtype):
    generator = torch.Generator().manual_seed(1024)
    selected = torch.tensor([[-1, 3, -1, 7]])
    if empty_row:
        selected.fill_(-1)
    values = torch.randn(1, 4, 576, generator=generator).to(values_dtype)
    mask = torch.tensor([[[[False, False, True, True]]]])
    if empty_row:
        mask.fill_(True)
    values.masked_fill_(mask.reshape(1, 4, 1), 0)
    old = CompactFIAKV(values[:, :, None, :512].contiguous(), values[:, :, None, 512:].contiguous(), mask)
    packed = PackedC8KV(values, mask)
    query = torch.randn(1, 2, 576, generator=generator).to(query_dtype)
    sink = torch.randn(2, generator=generator)
    scores = torch.randn(1, 2, 4, generator=generator) if with_scores else None
    kwargs = dict(length_provider=None, metadata=None, scores=scores)
    expected = native_mla_context(query, selected, old, sink, 576**-0.5, **kwargs)
    actual = native_mla_context(query, selected, packed, sink, 576**-0.5, **kwargs)
    assert actual.dtype == query_dtype
    assert packed.values is values and values.dtype == values_dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("enabled", [False, True])
def test_attention_reader_selection_keeps_original_fallback(enabled):
    layer = attention.AscendHYV4FlashAttention.__new__(attention.AscendHYV4FlashAttention)
    torch.nn.Module.__init__(layer)
    layer.fuse_decode_c8_layout = enabled
    allocate, read = layer._decode_c8_reader()
    assert allocate is (cache_ops.empty_packed_c8_rows if enabled else cache_ops.empty_compact_c8_rows)
    assert read is (cache_ops.gather_compact_c8_packed_rows if enabled else cache_ops.gather_compact_c8_rows)


def test_packed_c8_rejects_invalid_output_without_launching():
    cache = torch.empty(1, 656, dtype=torch.uint8)
    table = torch.zeros(1, dtype=torch.int32)
    selected = torch.zeros(1, 8, dtype=torch.int32)
    output = (torch.empty(1, 8, 576, dtype=torch.float64), torch.empty(1, 1, 1, 8, dtype=torch.bool))
    with pytest.raises(ValueError, match="contiguous BF16 KV"):
        cache_ops.gather_compact_c8_packed_rows(cache, table, 64, selected, output=output)


def test_rope_cpu_inputs_select_original_cat_path():
    value = torch.zeros(6, 16, 64)
    phase = torch.zeros(6, 1, 32)
    assert pack_rope_inputs(value[..., ::2], value[..., 1::2], phase, phase) is None


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("token_start", [0, 3])
@pytest.mark.parametrize("graph_queries", [None, 3])
def test_fia_provider_builder_retains_request_slice_and_layer_contract(sparse, token_start, graph_queries):
    from types import SimpleNamespace

    layer = SimpleNamespace(
        layer_name="attn",
        window=128,
        max_model_len=64,
        indexer=SimpleNamespace(ratio=3, budget=7) if sparse else None,
    )
    selected = torch.empty(3, 128, dtype=torch.int64)
    build = attention.AscendHYV4FlashAttention._fia_length_provider
    provider = build(layer, selected, token_start, graph_queries)
    assert provider != build(layer, selected, token_start, graph_queries)
    meta = SimpleNamespace(seq_lens=[127, 129], query_start_loc=[0, 3, 6])
    expected = ([23, 24, 22] if token_start == 0 else [22, 23, 24]) if sparse else [64, 64, 64]
    assert provider.resolve({"attn": meta}) == {"actual_seq_kvlen": expected}


def test_kv_types_keep_public_identity_and_pickle_path():
    from vllm_ascend.models.hy_v4_flash import fia_lengths

    assert fia_lengths.CompactFIAKV is cache_ops.CompactKV
    assert fia_lengths.PackedC8KV is cache_ops.PackedC8KV
    for cls, fields in [
        (fia_lengths.CompactFIAKV, ("nope", "rope", "mask")),
        (fia_lengths.PackedC8KV, ("values", "mask")),
    ]:
        assert cls._fields == fields
        rows = cls(*(torch.zeros(1) for _ in fields))
        restored = pickle.loads(pickle.dumps(rows))
        assert type(restored) is cls
        for actual, expected in zip(restored, rows, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert fia_lengths.CompactFIAKV.__module__ == cache_ops.__name__
    assert fia_lengths.PackedC8KV.__module__ == fia_lengths.__name__


@pytest.mark.parametrize("first", ["cache", "fia_lengths"])
def test_kv_modules_import_in_either_order(first):
    root = Path(__file__).resolve().parents[3]
    code = f"""
import importlib
import runpy
runpy.run_path('tests/ut/conftest.py')
prefix = 'vllm_ascend.models.hy_v4_flash.'
importlib.import_module(prefix + {first!r})
cache = importlib.import_module(prefix + 'cache')
fia = importlib.import_module(prefix + 'fia_lengths')
assert cache.PackedC8KV is fia.PackedC8KV
assert cache.CompactKV is fia.CompactFIAKV
"""
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True, capture_output=True, text=True)


@pytest.mark.parametrize("supplied_output", [False, True])
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_packed_fallback_preserves_padding_and_output_storage(monkeypatch, supplied_output, noncontiguous):
    selected = torch.tensor([[-1, 3, -1, 7], [-1, -1, -1, -1]], dtype=torch.int32)
    if noncontiguous:
        storage = torch.full((2, 8), -1, dtype=selected.dtype)
        storage[:, ::2].copy_(selected)
        selected = storage[:, ::2]
        assert not selected.is_contiguous()
    before = selected.clone()
    cache = torch.zeros(1, 656, dtype=torch.uint8)
    table = torch.zeros(1, dtype=torch.int32)
    nope = torch.zeros(2, 4, 1, 512)
    rope = torch.zeros(2, 4, 1, 64)
    nope[0, 0].fill_(3)
    nope[0, 1].fill_(7)
    rope[0, 0].fill_(13)
    rope[0, 1].fill_(17)
    mask = torch.tensor([[[[False, False, True, True]]], [[[True, True, True, True]]]])
    calls = []

    def legacy(actual_cache, actual_table, block_size, positions):
        assert actual_cache is cache and actual_table is table
        assert block_size == 64 and positions is selected
        calls.append("legacy")
        return cache_ops.CompactKV(nope, rope, mask)

    monkeypatch.setattr(cache_ops, "gather_compact_c8_rows", legacy)
    output = cache_ops.empty_packed_c8_rows(2, 4, "cpu") if supplied_output else None
    actual = cache_ops.gather_compact_c8_packed_rows(cache, table, 64, selected, output=output)
    assert type(actual) is PackedC8KV
    assert calls == ["legacy"]
    torch.testing.assert_close(actual.values, torch.cat((nope[:, :, 0], rope[:, :, 0]), -1).bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(actual.mask, mask)
    torch.testing.assert_close(selected, before)
    if output is not None:
        assert actual.values is output.values and actual.mask is output.mask
