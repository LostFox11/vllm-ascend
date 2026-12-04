"""CPU coverage for tiled C8 metadata ownership and fallback dispatch."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def load_contract():
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/hy_v4_flash/attention_decode.py"
    tree = ast.parse(path.read_text())
    tile = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_request_tiles")
    method = next(
        n
        for c in tree.body
        if isinstance(c, ast.ClassDef) and c.name == "DecodeAttentionMixin"
        for n in c.body
        if isinstance(n, ast.FunctionDef) and n.name == "_compact_c8_context"
    )
    for node in ast.walk(method):
        for field, values in ast.iter_fields(node):
            if isinstance(values, list):
                setattr(node, field, [v for v in values if not isinstance(v, ast.ImportFrom)])
    namespace = {"torch": torch, "_DECODE_REQUEST_TILE": 8, "C8_ROW_BYTES": 656}
    exec(compile(ast.Module(body=[tile, method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("batch", [0, 1, 7, 8, 9, 16])
def test_tiles_cover_requests_once_with_bounded_cann_batches(batch):
    namespace = load_contract()
    slices = list(namespace["_request_tiles"](batch))
    assert [i for s in slices for i in range(s.start, s.stop)] == list(range(batch))
    assert all(0 < s.stop - s.start <= 8 for s in slices)


@pytest.mark.parametrize("batch", [1, 8, 9, 16])
@pytest.mark.parametrize("fused", [False, True])
def test_tiled_context_uses_current_query_metadata_and_preserves_order(batch, fused):
    namespace = load_contract()
    queries, width = 6, 5
    query = torch.arange(batch * queries).reshape(-1, 1, 1)
    selected = torch.arange(batch * queries * width).reshape(batch, queries, width)
    selected[:, :, -1] = -1
    table = torch.arange(batch * 3).reshape(batch, 3)
    metadata = (
        torch.arange(batch * queries),
        torch.arange(batch * queries) + 1,
        torch.arange(batch * queries * width).reshape(batch * queries, 1, 1, width),
    )
    read_calls, attention_calls = [], []

    def read(cache, tables, block_size, positions):
        read_calls.append((tables.clone(), positions.clone()))
        return torch.empty((*positions.shape, 656), dtype=torch.uint8)

    def attend(q, packed, ids, sink, scale, **kwargs):
        start = sum(attention_calls)
        count = q.shape[0]
        assert kwargs["fuse_metadata"] == fused
        assert count <= 8 * queries
        assert torch.equal(ids, selected.reshape(-1, width)[start : start + count])
        for actual, expected in zip(kwargs["prepared_metadata"], metadata):
            assert torch.equal(actual, expected[start : start + count])
        attention_calls.append(count)
        return q.clone()

    namespace.update(gather_packed_c8_rows=read, attend_compact_c8=attend)
    state = SimpleNamespace(
        decode_data_fusions=fused,
        learnable_sink_param=None,
        scale=1,
        _gather=lambda c, t, b, p, fields: read(c, t, b, p),
    )
    actual = namespace["_compact_c8_context"](state, query, None, table, 16, selected, metadata)
    assert torch.equal(actual, query)
    assert torch.equal(torch.cat([t for t, _ in read_calls]), table)
    expected_ids = selected.reshape(batch, -1)
    if not fused:
        expected_ids = expected_ids.clamp_min(0)
    assert torch.equal(torch.cat([p for _, p in read_calls]), expected_ids)
