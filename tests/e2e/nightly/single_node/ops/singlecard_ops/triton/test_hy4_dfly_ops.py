# SPDX-License-Identifier: Apache-2.0
"""DFly operator accuracy. CPU interpreter is supplemental to real-device tests.

TRITON_INTERPRET=1 pytest -q <this-file> runs without allocating an NPU.
Otherwise run on each applicable NPU family before declaring support verified.
"""

import json
import os
import sys
from types import SimpleNamespace as NS

import pytest
import torch
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.models.hy_v4_flash import dfly_ops as ops
from vllm_ascend.ops.triton.spec_decode import prepare_dfly_inputs as preparation

_PRECISION = {
    torch.float16: (2**-9, 2**-9, 0.1),
    torch.bfloat16: (2**-6, 2**-6, 1.0),
    torch.float32: (2**-10, 2**-16, 0.01),
}


@pytest.fixture
def device(monkeypatch):
    if os.getenv("TRITON_INTERPRET") == "1":
        # Change device selection only; the public wrapper, checks, launch,
        # rounding and real JIT body still run on the CPU interpreter.
        monkeypatch.setattr(ops, "_use_triton", lambda *tensors: True)
        return torch.device("cpu")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires an NPU or TRITON_INTERPRET=1")
    return torch.device("npu:0")


def assert_precision(actual, golden, *, operator="floating"):
    actual, golden = actual.detach().cpu(), golden.detach().cpu()
    assert actual.dtype == golden.dtype
    if not actual.numel():
        return {"operator": operator, "dtype": str(actual.dtype), "elements": 0}
    actual64, golden64 = actual.double(), golden.double()
    error = (actual64 - golden64).abs()
    rtol, atol, maximum = _PRECISION[actual.dtype]
    assert torch.isfinite(actual64).all()
    ratio = (error <= atol + rtol * golden64.abs()).double().mean().item()
    max_abs_error = error.max().item()
    assert ratio >= 0.99
    assert max_abs_error <= maximum
    return {
        "operator": operator,
        "dtype": str(actual.dtype),
        "elements": actual.numel(),
        "passing_fraction": ratio,
        "max_abs_error": max_abs_error,
    }


@pytest.fixture(autouse=True)
def precision_evidence(request, monkeypatch):
    original = assert_precision
    checks = []

    def checked(actual, golden, **kwargs):
        result = original(actual, golden, **kwargs)
        checks.append(result)
        return result

    monkeypatch.setattr(sys.modules[__name__], "assert_precision", checked)
    yield
    request.node.user_properties.append(("precision_checks", json.dumps(checks)))


def rms_reference(value, weight, epsilon):
    value64 = value.double()
    result = value64 * torch.rsqrt(value64.square().mean(-1, keepdim=True) + epsilon)
    return (result * weight.double()).to(value.dtype)


class Norm:
    def __init__(self, weight, epsilon=1e-6):
        self.weight = weight
        self.variance_epsilon = epsilon

    def __call__(self, value):
        return rms_reference(value, self.weight, self.variance_epsilon)


def matrix(rows, width, dtype, device, strided=False):
    # Generate independently on CPU; the benchmark does not time this work.
    storage = torch.randn(rows, width * 2 + 1 if strided else width, dtype=dtype).to(device)
    return storage[:, 1::2] if strided else storage


@pytest.mark.parametrize("dtype", list(_PRECISION))
@pytest.mark.parametrize("rows,width,strided", [(0, 3072, False), (1, 19, True), (6, 3072, False), (24, 3072, True)])
def test_float_operators_match_independent_reference_and_preserve_inputs(device, dtype, rows, width, strided):
    torch.manual_seed(20261201)
    left, right = (matrix(rows, width, dtype, device, strided) for _ in range(2))
    weight_a, weight_b, gate = (torch.randn(width, dtype=dtype).to(device) for _ in range(3))
    if strided:
        gate = torch.randn(width * 2 + 1, dtype=dtype).to(device)[1::2]
    norm_a, norm_b = Norm(weight_a), Norm(weight_b, 1e-5)
    originals = [t.clone() for t in (left, right, weight_a, weight_b, gate)]
    joined = ops.dual_rms_concat(left, right, norm_a, norm_b)
    expected = torch.cat((norm_a(left), norm_b(right)), dim=-1)
    assert_precision(joined, expected, operator="dual_rms_concat")
    actual_gate = ops.gated_residual(left, right, gate)
    rounded_product = (right.double() * gate.double()).to(dtype)
    assert_precision(actual_gate, (left.double() + rounded_product.double()).to(dtype), operator="gated_residual")
    normalized, updated = ops.rounded_add_rms_norm(left, right, norm_a)
    expected_update = (left.double() + right.double()).to(dtype)
    # This output includes floating addition/casting, so it uses the numeric
    # acceptance rule. Byte copies, indices and input preservation stay exact.
    assert_precision(updated, expected_update, operator="rounded_add_rms_norm.updated")
    assert_precision(normalized, norm_a(expected_update), operator="rounded_add_rms_norm")
    for actual, original in zip((left, right, weight_a, weight_b, gate), originals):
        torch.testing.assert_close(actual, original, rtol=0, atol=0)
    assert joined.shape == (rows, width * 2)
    for output in (joined, actual_gate, normalized, updated):
        assert output.is_contiguous() and output.dtype == dtype
        if rows:
            assert output.untyped_storage().data_ptr() not in (
                left.untyped_storage().data_ptr(),
                right.untyped_storage().data_ptr(),
            )


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("queries", [1, 3])
def test_c8_integer_pack_is_stable_and_empty_placeholder_is_zero(device, dtype, queries):
    torch.manual_seed(1024)
    rows = torch.randint(0, 256, (2, 7, C8_ROW_BYTES), dtype=torch.uint8).to(device)
    selected = torch.tensor([[2, -1, 2, -2, 5, 0, -1], [-1] * 7], dtype=dtype, device=device)
    if queries > 1:
        selected = selected[:, None].expand(-1, queries, -1)
    original = rows.clone()
    packed, indices, lengths, active = ops.compact_draft_c8_rows(rows, selected)
    for query in range(queries):
        torch.testing.assert_close(packed[query, :4], rows[0, [0, 2, 4, 5]], rtol=0, atol=0)
    assert packed[queries:, 0].eq(0).all()
    torch.testing.assert_close(
        lengths.cpu(), torch.tensor([4] * queries + [1] * queries, dtype=torch.int32), rtol=0, atol=0
    )
    torch.testing.assert_close(active.cpu(), torch.tensor([True] * queries + [False] * queries), rtol=0, atol=0)
    torch.testing.assert_close(
        indices[0].flatten().cpu(), torch.tensor([0, 1, 2, 3, -1, -1, -1], dtype=torch.int32), rtol=0, atol=0
    )
    torch.testing.assert_close(rows, original, rtol=0, atol=0)


@pytest.mark.parametrize(
    "candidates,index_dtype,anchor_dtype,table_dtype",
    [
        (7, torch.int32, torch.int32, torch.int64),
        (19, torch.int64, torch.int64, torch.int32),
        (2048, torch.int64, torch.int32, torch.int32),
    ],
)
def test_c8_pool_copies_physical_pages_and_initializes_empty_history(
    device, candidates, index_dtype, anchor_dtype, table_dtype
):
    block_size, row_bytes = 16, C8_ROW_BYTES
    rows_per_request = (candidates + ops.SPLIT_PAGE - 1) // ops.SPLIT_PAGE * ops.SPLIT_PAGE
    cache = torch.arange(4 * block_size * (row_bytes + 32), dtype=torch.int64).remainder(256).to(torch.uint8)
    cache = cache.reshape(-1, row_bytes + 32).to(device)
    selected = torch.full((3, 6, candidates), -1, dtype=index_dtype, device=device)
    selected[0, :, :5] = torch.tensor([17, -1, 3, 17, 20], device=device)
    selected[1, :, :2] = torch.tensor([100, 101], device=device)  # local-only, history count zero
    anchors = torch.tensor([20, 100, 0], dtype=anchor_dtype, device=device)
    table = torch.tensor([[1, 0, 3, 2]] * 3, dtype=table_dtype, device=device)
    before = [t.clone() for t in (cache, selected, table, anchors)]
    ranks, counts, lengths, active = ops.count_history_candidates(selected, anchors)
    torch.testing.assert_close(counts.cpu(), torch.tensor([3, 0, 0], dtype=torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(lengths.cpu(), torch.tensor([3, 1, 1], dtype=torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(active.cpu(), torch.tensor([True, True, False]), rtol=0, atol=0)
    expected_ranks = torch.full((3, candidates), -1, dtype=torch.int32)
    expected_ranks[0, [0, 2, 3]] = torch.tensor([0, 1, 2], dtype=torch.int32)
    torch.testing.assert_close(ranks.cpu(), expected_ranks, rtol=0, atol=0)
    pool = ops.pack_c8_history_pool(
        cache, table, block_size, selected, anchors, ranks, rows_per_request, row_bytes, counts=counts
    )
    # Logical 17 -> physical row 1; logical 3 -> row 19, duplicate 17 retained.
    torch.testing.assert_close(pool[:3], cache[[1, 19, 1], :row_bytes], rtol=0, atol=0)
    assert pool[rows_per_request].eq(0).all() and pool[2 * rows_per_request].eq(0).all()
    for tensor, original in zip((cache, selected, table, anchors), before):
        torch.testing.assert_close(tensor, original, rtol=0, atol=0)


@pytest.mark.parametrize("payload", [float("nan"), float("inf"), 1e20])
@pytest.mark.parametrize("width,heads,value_dim", [(1, 4, 19), (6, 4, 512), (17, 32, 512)])
def test_empty_history_and_inactive_partitions_do_not_pollute_local_output(device, payload, width, heads, value_dim):
    # Request 0: active with empty history; request 1: inactive, all payloads arbitrary.
    local = torch.randn(2 * width, heads, value_dim, dtype=torch.bfloat16).to(device)
    history = torch.full_like(local, payload)
    hm = torch.full((2 * width, heads), payload, device=device)
    hs = torch.full_like(hm, payload)
    lm, ls = torch.zeros_like(hm), torch.ones_like(hm)
    local[width:] = float("nan")
    counts = torch.tensor([0, 0], dtype=torch.int32, device=device)
    active = torch.tensor([True, False], device=device)
    actual = ops.merge_c8_partitions(history, local, (hm, hs), (lm, ls), counts, active, width)
    torch.testing.assert_close(actual[:width], local[:width], rtol=0, atol=0)
    assert actual[width:].eq(0).all()


@pytest.mark.parametrize("dtype", list(_PRECISION))
def test_nonempty_partition_merge_matches_joint_dense_softmax(device, dtype):
    torch.manual_seed(73)
    tokens, heads, value_dim = 6, 4, 512
    scores = torch.randn(tokens, heads, 9, dtype=torch.float64)
    values = torch.randn(tokens, heads, 9, value_dim, dtype=torch.float64)
    partition_outputs, maxima, sums = [], [], []
    for part in (slice(0, 5), slice(5, 9)):
        logits = scores[..., part]
        maximum = logits.amax(-1)
        weights = (logits - maximum[..., None]).exp()
        result = (weights[..., None] * values[..., part, :]).sum(-2) / weights.sum(-1)[..., None]
        partition_outputs.append(result.to(dtype).to(device))
        maxima.append(maximum.float().to(device))
        sums.append(weights.sum(-1).float().to(device))
    actual = ops.merge_c8_partitions(
        *partition_outputs,
        (maxima[0], sums[0]),
        (maxima[1], sums[1]),
        torch.tensor([5], dtype=torch.int32, device=device),
        torch.tensor([True], device=device),
        tokens,
    )
    golden = (scores.softmax(-1)[..., None] * values).sum(-2).to(dtype)
    assert_precision(actual, golden, operator="merge_c8_partitions")


@pytest.mark.parametrize("case", ["shape", "dtype", "gate", "epsilon", "pool_capacity"])
def test_invalid_metadata_fails_before_launch(device, case):
    left = torch.ones(1, 19, device=device)
    right = torch.ones_like(left)
    norm = Norm(torch.ones(19, device=device))
    with pytest.raises(ValueError):
        if case == "shape":
            ops.dual_rms_concat(left, right[:, :3], norm, norm)
        elif case == "dtype":
            ops.gated_residual(left, right.to(torch.int32), norm.weight)
        elif case == "gate":
            ops.gated_residual(left, right, norm.weight[:3])
        elif case == "epsilon":
            ops.rounded_add_rms_norm(left, right, Norm(norm.weight, 0))
        else:
            selected = torch.zeros(1, 1, 7, dtype=torch.int64, device=device)
            ops.pack_c8_history_pool(
                torch.zeros(16, C8_ROW_BYTES, dtype=torch.uint8, device=device),
                torch.zeros(1, 1, dtype=torch.int32, device=device),
                16,
                selected,
                torch.ones(1, dtype=torch.int64, device=device),
                torch.zeros(1, 7, dtype=torch.int32, device=device),
                1,
                C8_ROW_BYTES,
                counts=torch.ones(1, dtype=torch.int32, device=device),
            )


@pytest.mark.parametrize("dtype", list(_PRECISION))
@pytest.mark.parametrize("weight_a_dtype", list(_PRECISION))
@pytest.mark.parametrize("weight_b_dtype", list(_PRECISION))
def test_mixed_norm_weight_dtypes(device, dtype, weight_a_dtype, weight_b_dtype):
    torch.manual_seed(53)
    left, right = (matrix(1, 19, dtype, device, True) for _ in range(2))
    norm_a = Norm(torch.randn(19, dtype=weight_a_dtype).to(device))
    norm_b = Norm(torch.randn(19, dtype=weight_b_dtype).to(device), 1e-5)
    actual = ops.dual_rms_concat(left, right, norm_a, norm_b)
    assert_precision(actual, torch.cat((norm_a(left), norm_b(right)), dim=-1), operator="dual_rms_concat")
    normalized, updated = ops.rounded_add_rms_norm(left, right, norm_a)
    expected = (left.double() + right.double()).to(dtype)
    assert_precision(updated, expected, operator="rounded_add_rms_norm.updated")
    assert_precision(normalized, norm_a(expected), operator="rounded_add_rms_norm")


@pytest.mark.parametrize("dtype", list(_PRECISION))
@pytest.mark.parametrize("gate_dtype", list(_PRECISION))
def test_mixed_gate_dtype_and_offset_view(device, dtype, gate_dtype):
    torch.manual_seed(54)
    left, right = (matrix(1, 19, dtype, device, True) for _ in range(2))
    gate = torch.randn(39, dtype=gate_dtype).to(device)[1::2]
    expected = (left.double() + (right.double() * gate.double()).to(dtype).double()).to(dtype)
    assert_precision(ops.gated_residual(left, right, gate), expected, operator="gated_residual")


@pytest.mark.parametrize(
    "integer_field", ["query_start_loc", "positions", "idx_mapping", "num_sampled", "num_rejected", "last_sampled"]
)
def test_query_input_integer_type_variants(device, monkeypatch, integer_field):
    if device.type == "cpu":
        monkeypatch.setattr(preparation, "_supported_device", lambda _: True)
    buffers = NS(
        input_ids=torch.full((6,), -7, dtype=torch.int32, device=device),
        positions=torch.full((6,), -7, dtype=torch.int64, device=device),
        is_padding=torch.ones(6, dtype=torch.bool, device=device),
        query_start_loc=torch.full((2,), -7, dtype=torch.int32, device=device),
        seq_lens=torch.full((1,), -7, dtype=torch.int32, device=device),
    )
    hidden = torch.arange(6 * 19, dtype=torch.float32, device=device).reshape(6, 19).to(torch.bfloat16)
    inputs = NS(
        query_start_loc=torch.tensor([0, 6], dtype=torch.int32, device=device),
        positions=torch.arange(100, 106, dtype=torch.int64, device=device),
        idx_mapping=torch.zeros(1, dtype=torch.int64, device=device),
        num_sampled=torch.ones(1, dtype=torch.int32, device=device),
        num_rejected=torch.zeros(1, dtype=torch.int32, device=device),
        last_sampled=torch.full((1, 1), 7, dtype=torch.int64, device=device),
        last_hidden_states=hidden,
    )
    value = getattr(inputs, integer_field)
    setattr(inputs, integer_field, value.to(torch.int64 if value.dtype == torch.int32 else torch.int32))
    originals = {name: value.clone() for name, value in vars(inputs).items()}
    spec = NS(
        device=device,
        num_query_per_req=6,
        max_model_len=256,
        input_buffers=buffers,
        model=NS(config=NS(mask_token_id=99)),
        mrope_positions=None,
        target_hidden_states=torch.empty(1, 19, dtype=torch.bfloat16, device=device),
        active_requests=torch.zeros(1, dtype=torch.bool, device=device),
        source_rows=torch.zeros(1, dtype=torch.int64, device=device),
        anchors=torch.zeros(1, dtype=torch.int64, device=device),
    )
    assert preparation.try_prepare_query(spec, inputs, 1, 1)
    torch.testing.assert_close(
        buffers.input_ids.cpu(), torch.tensor([7, 99, 99, 99, 99, 99], dtype=torch.int32), rtol=0, atol=0
    )
    torch.testing.assert_close(buffers.positions.cpu(), torch.arange(106, 112), rtol=0, atol=0)
    torch.testing.assert_close(spec.target_hidden_states, hidden[5:6], rtol=0, atol=0)
    torch.testing.assert_close(buffers.query_start_loc.cpu(), torch.tensor([0, 6], dtype=torch.int32), rtol=0, atol=0)
    assert buffers.seq_lens.item() == 112 and spec.source_rows.item() == 5 and spec.anchors.item() == 106
    assert spec.active_requests.all() and not buffers.is_padding.any()
    for name, original in originals.items():
        torch.testing.assert_close(getattr(inputs, name), original, rtol=0, atol=0)


@pytest.mark.parametrize("snapshot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("table_dtype", [torch.int32, torch.int64])
def test_c8_preparation_integer_type_variants(device, monkeypatch, snapshot_dtype, table_dtype):
    if device.type == "cpu":
        monkeypatch.setattr(preparation, "_supported_device", lambda _: True)
    snapshot = torch.tensor([[1, 103, 104, 120]] * 6, dtype=snapshot_dtype, device=device)
    current = torch.tensor([[9, 10]], dtype=table_dtype, device=device)
    table = torch.empty(1, 2, dtype=torch.int32, device=device)
    indices = torch.empty(1, 6, 12, dtype=torch.int64, device=device)
    active = torch.tensor([True], device=device)
    sources, anchors = torch.tensor([5], device=device), torch.tensor([106], device=device)
    assert preparation.try_prepare_c8_metadata(snapshot, current, table, indices, active, sources, anchors, 1, 1, 2)
    expected = torch.tensor([[1, 103, -1, -1, 104, 105] + list(range(106, 107 + q)) + [-1] * (5 - q) for q in range(6)])
    torch.testing.assert_close(indices[0].cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(table.cpu(), torch.tensor([[9, 10]], dtype=torch.int32), rtol=0, atol=0)
