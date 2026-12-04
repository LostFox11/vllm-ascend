# SPDX-License-Identifier: Apache-2.0
"""Execute production integer kernel bodies with CPU arrays against eager math."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]


class Pointer:
    def __init__(self, array, offset=0):
        self.array, self.offset = array.reshape(-1), offset

    def __add__(self, offset):
        return Pointer(self.array, self.offset + offset)


class Casts(ast.NodeTransformer):
    def visit_Attribute(self, node):
        self.generic_visit(node)
        if node.attr == "to":
            node.attr = "astype"
        return node


def kernel(name, program=0):
    source = ROOT / "vllm_ascend/models/hy_v4_flash/indexer.py"
    node = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []

    def load(pointer, mask=True, other=0):
        offset, mask = np.broadcast_arrays(np.asarray(pointer.offset), mask)
        safe = np.where(mask, offset, 0)
        return np.where(mask, pointer.array[safe], other)

    def store(pointer, values, mask=True):
        offset, values, mask = np.broadcast_arrays(pointer.offset, values, mask)
        pointer.array[offset[mask]] = values[mask]

    tl = SimpleNamespace(
        constexpr=object,
        program_id=lambda axis: program,
        arange=np.arange,
        load=load,
        store=store,
        maximum=np.maximum,
        max=np.max,
        where=np.where,
        int32=np.int32,
        int64=np.int64,
    )
    namespace = {"tl": tl}
    tree = ast.fix_missing_locations(Casts().visit(ast.Module(body=[node], type_ignores=[])))
    exec(compile(tree, str(source), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("batch", [1, 7, 129])
@pytest.mark.parametrize("queries", [1, 6])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_lengths_use_captured_right_edge_including_padding(batch, queries, dtype):
    rng = np.random.default_rng(19)
    visible = rng.integers(0, 16000, size=(batch, queries), dtype=dtype)
    visible[:, -1] = -1
    visible[0] = -1
    if batch > 1:
        visible[1, 0] = np.iinfo(dtype).max - queries
    lengths = np.zeros(batch, dtype=np.int32)
    residual = np.zeros(batch, dtype=np.int32)
    block = min(1 << (batch - 1).bit_length(), 128)
    for pid in range((batch + block - 1) // block):
        kernel("_paged_indexer_lengths", pid)(
            Pointer(visible),
            Pointer(lengths),
            Pointer(residual),
            batch,
            queries,
            queries,
            1,
            4,
            2,
            512,
            block,
            1 << (queries - 1).bit_length(),
        )
    right = np.where(visible >= 0, visible.astype(np.int64) + np.arange(queries - 1, -1, -1), 0).max(1)
    np.testing.assert_array_equal(lengths, np.maximum((right // 4).astype(np.int32), 512))
    np.testing.assert_array_equal(residual, (right % 4).astype(np.int32))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_candidates_match_eager_masks_dense_sparse_and_integer_overflow(dtype):
    visible = np.array([[0, 2044, 2048, -1, 8193, -1], [2**33 - 8, -1, 2**33 - 1, 7, -1, -1]], np.int64)
    batch, queries = visible.shape
    budget, width, sentinel = 511, 2048, 2**30
    rng = np.random.default_rng(7)
    groups = rng.integers(-3, 900, size=(batch, queries, budget), dtype=dtype)
    groups[1, 0, :3] = [2**29, 2**29 + 1, sentinel]
    groups[0, 0, :3] = [0, -1, 0]
    masked = np.empty_like(groups)
    for row in range(batch * queries):
        kernel("_mask_paged_indexer_groups", row)(
            Pointer(groups),
            Pointer(visible),
            Pointer(masked),
            batch * queries,
            queries,
            queries,
            1,
            budget,
            2,
            sentinel,
            512,
        )
    ordered = np.sort(masked, axis=-1)
    output = np.zeros((batch, queries, width), np.int64)
    for row in range(batch * queries):
        kernel("_expand_paged_indexer_groups", row)(
            Pointer(ordered),
            Pointer(visible),
            Pointer(output),
            queries,
            queries,
            1,
            budget,
            4,
            2,
            sentinel,
            width,
            width,
        )
    cutoff = visible // 4
    expected_ordered = np.sort(np.where((groups < 0) | (groups >= cutoff[..., None]), sentinel, groups), axis=-1)
    np.testing.assert_array_equal(ordered, expected_ordered)
    offsets = np.arange(4, dtype=np.int64)
    history = expected_ordered[..., None] * 4 + offsets
    history = np.where(expected_ordered[..., None] == sentinel, -1, history)
    tail = cutoff[..., None] * 4 + offsets
    tail = np.where(tail > visible[..., None], -1, tail)
    sparse = np.concatenate((history.reshape(batch, queries, -1), tail), axis=-1)
    dense = np.broadcast_to(np.arange(width), output.shape)
    dense = np.where(dense > visible[..., None], -1, dense)
    np.testing.assert_array_equal(output, np.where((cutoff > budget)[..., None], sparse, dense))
