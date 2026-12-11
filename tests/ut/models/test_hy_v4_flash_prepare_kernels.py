# SPDX-License-Identifier: Apache-2.0
"""CPU interpreter checks; TRITON_INTERPRET=1, no NPU or model workload."""

import os

import pytest
import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.engram_hash import bucket_ngram_hash, update_ngram_hash
from vllm_ascend.ops.triton.engram_lookup import gather_bf16_row
from vllm_ascend.ops.triton.hy_v4_flash import attention_ops as attention_ops
from vllm_ascend.ops.triton.hy_v4_flash import cache as cache_ops
from vllm_ascend.ops.triton.hy_v4_flash import prepare as prepare_ops
from vllm_ascend.ops.triton.hy_v4_flash.cache import PackedC8KV
from vllm_ascend.ops.triton.rms_norm import rms_inverse
from vllm_ascend.ops.triton.rope import rotate_pair_component
from vllm_ascend.worker.v2.spec_decode.dfly import speculator as dfly_speculator

pytestmark = pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="requires CPU Triton interpreter")


@triton.jit
def _shared_hash_reference_kernel(
    previous_ptr, token_ptr, multiplier_ptr, prime_ptr, offset_ptr, output_ptr, FLOOR: tl.constexpr
):
    lane = tl.arange(0, 8)
    previous = tl.load(previous_ptr + lane)
    token = tl.load(token_ptr + lane)
    multiplier = tl.load(multiplier_ptr + lane)
    prime = tl.load(prime_ptr + lane)
    offset = tl.load(offset_ptr + lane)
    rolling = update_ngram_hash(previous, token, multiplier)
    hashed = bucket_ngram_hash(rolling, prime, offset, FLOOR_REMAINDER=FLOOR)
    tl.store(output_ptr + lane, hashed)


@pytest.mark.parametrize("floor_remainder", [False, True])
def test_shared_engram_hash_keeps_signed_overflow_and_remainder_policy(floor_remainder):
    previous = torch.tensor([0, -1, 17, -91, 2**62, -(2**62), 2**63 - 1, -(2**63)])
    token = torch.tensor([1, 2, -3, 7, 11, -13, 17, 19])
    multiplier = torch.tensor([2**62 + 1, -(2**62) + 1, 31, -37, 41, 43, -47, 53])
    prime = torch.tensor([3, 5, 7, 11, 13, 17, 19, 23])
    offset = torch.arange(8, dtype=torch.int64) * 100
    actual = torch.empty_like(previous)
    _shared_hash_reference_kernel[(1,)](previous, token, multiplier, prime, offset, actual, floor_remainder)
    rolling = previous ^ (token * multiplier)
    remainder = torch.remainder(rolling, prime) if floor_remainder else torch.fmod(rolling, prime)
    torch.testing.assert_close(actual, remainder + offset, rtol=0, atol=0)


@triton.jit
def _shared_numeric_reference_kernel(
    first_ptr,
    second_ptr,
    cosine_ptr,
    sine_ptr,
    even_ptr,
    odd_ptr,
    inverse_ptr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    CORRECT: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    offset = row * WIDTH + col
    first = tl.load(first_ptr + offset, col < WIDTH, other=0).to(tl.float32)
    second = tl.load(second_ptr + offset, col < WIDTH, other=0).to(tl.float32)
    cosine = tl.load(cosine_ptr + col, col < WIDTH, other=0)
    sine = tl.load(sine_ptr + col, col < WIDTH, other=0)
    even = rotate_pair_component(first, second, cosine, sine)
    odd = rotate_pair_component(first, second, cosine, sine, SECOND=True)
    inverse = rms_inverse(first, 1.0e-6, WIDTH, AXIS=0, SCALE_MEAN=CORRECT, CORRECT_RECIPROCAL=CORRECT)
    tl.store(even_ptr + offset, even, col < WIDTH)
    tl.store(odd_ptr + offset, odd, col < WIDTH)
    tl.store(inverse_ptr + row, inverse)


@pytest.mark.parametrize("width", [96, 128, 256])
@pytest.mark.parametrize("correct_reciprocal", [False, True])
def test_shared_rotary_and_rms_helpers_match_independent_reference(width, correct_reciprocal):
    generator = torch.Generator().manual_seed(1024)
    first = torch.randn(3, width, generator=generator).bfloat16()
    first[0].zero_()
    second = torch.randn(3, width, generator=generator).bfloat16()
    angle = torch.linspace(-3, 3, width)
    cosine, sine = angle.cos(), angle.sin()
    even, odd = torch.empty_like(first, dtype=torch.float32), torch.empty_like(first, dtype=torch.float32)
    inverse = torch.empty(3)
    _shared_numeric_reference_kernel[(3,)](
        first,
        second,
        cosine,
        sine,
        even,
        odd,
        inverse,
        width,
        triton.next_power_of_2(width),
        correct_reciprocal,
        enable_fp_fusion=False,
    )
    torch.testing.assert_close(even, first.float() * cosine - second.float() * sine, rtol=0, atol=0)
    torch.testing.assert_close(odd, second.float() * cosine + first.float() * sine, rtol=0, atol=0)
    expected = torch.rsqrt(first.float().square().mean(-1) + 1.0e-6)
    torch.testing.assert_close(inverse, expected, rtol=2.0e-6, atol=1.0e-7)


@triton.jit
def _shared_row_reference_kernel(weight_ptr, rows_ptr, output_ptr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    source = tl.load(rows_ptr + row)
    col = tl.arange(0, BLOCK)
    value = gather_bf16_row(weight_ptr, tl.maximum(source, 0), col, (source >= 0) & (col < WIDTH), WIDTH)
    tl.store(output_ptr + row * WIDTH + col, value.to(tl.float32), col < WIDTH)


def test_shared_bf16_row_load_preserves_invalid_mask_and_fp32_output():
    weight = (torch.arange(5 * 96).reshape(5, 96) / 17).bfloat16()
    rows = torch.tensor([4, -1, 0, 4, 2])
    actual = torch.empty(5, 96)
    _shared_row_reference_kernel[(5,)](weight, rows, actual, 96, 128)
    expected = weight[rows.clamp_min(0)].float().masked_fill(rows[:, None] < 0, 0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("candidates", [1, 7, 128, 2048, 2054])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_compact_integer_indices_matches_stable_partition(candidates, dtype):
    rng = torch.Generator().manual_seed(1024)
    values = torch.randint(-2, 97, (7, candidates), generator=rng, dtype=dtype)
    values[0].fill_(-1)
    values[1].fill_(17)
    values[2, ::2] = -1
    values[3, candidates // 2 :] = -1
    values[4, : candidates // 2] = -1
    # Exercise a non-contiguous row stride, plus repeated values and holes.
    storage = torch.full((7, candidates + 3), -33, dtype=dtype)
    storage[:, :candidates].copy_(values)
    actual = torch.empty_like(values)
    mask = torch.empty_like(values, dtype=torch.bool)
    cache_ops._compact_c8_positions_and_mask[(values.size(0),)](
        storage, actual, mask, candidates, storage.stride(0), 1 << (candidates - 1).bit_length()
    )
    expected = torch.full_like(values, -1)
    for i, row in enumerate(values):
        valid = row[row >= 0]
        expected[i, : valid.numel()] = valid
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(mask, expected < 0)


@pytest.mark.parametrize("batch,padded", [(1, 3), (3, 3), (9, 16), (33, 64)])
@pytest.mark.parametrize("window,topk", [(0, 4), (7, 19), (128, 1024)])
def test_fused_c8_metadata_overwrites_padding_and_matches_reference(batch, padded, window, topk):
    width, columns = 6, 17
    rng = torch.Generator().manual_seed(1024)
    snapshot = torch.randint(-2, 260, (batch * 3, topk * 2), generator=rng)[:, ::2]
    current = torch.arange(batch * columns * 2).reshape(batch, columns * 2)[:, ::2]
    active = torch.arange(padded) < batch
    active[::3] = False
    sources = torch.arange(padded).clamp_max(batch - 1) * 3
    anchors = torch.arange(padded) + 5
    shape = (padded, width, topk + window + width)
    actual = torch.full(shape, -77, dtype=torch.int64)
    table = torch.full((padded, columns), -77, dtype=torch.int32)
    prepare_ops._prepare_c8_metadata_kernel[(padded, width)](
        actual,
        table,
        snapshot,
        current,
        active,
        sources,
        anchors,
        batch,
        width,
        topk,
        window,
        snapshot.stride(0),
        snapshot.stride(1),
        current.stride(0),
        current.stride(1),
        table.stride(0),
        columns,
        shape[-1],
        prepare_ops.PREPARE_BLOCK,
    )
    expected = dfly_speculator.build_reuse_indices(snapshot[sources], anchors, width, window, active)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(table[:batch], current.to(torch.int32), rtol=0, atol=0)
    assert table[batch:].eq(0).all()


@pytest.mark.parametrize("prepacked", [False, True])
def test_native_context_respects_packed_reader_mask(prepacked):
    selected = torch.tensor([[1, -1, 2], [-1, -1, -1]])
    torch.manual_seed(1024)
    kv = torch.randn(2, 3, 576, dtype=torch.float32)
    query = torch.randn(2, 2, 576, dtype=torch.bfloat16)
    sink = torch.zeros(2)
    nope, rope = kv[..., :512].unsqueeze(2), kv[..., 512:].unsqueeze(2)
    if prepacked:
        nope, rope = cache_ops.compact_kv_rows(selected, nope, rope)
        mask = torch.tensor([[False, False, True], [True, True, True]])[:, None, None]
        rows = PackedC8KV(torch.cat((nope, rope), -1).squeeze(2), mask)
    else:
        rows = (nope, rope, selected.lt(0)[:, None, None])
    actual = attention_ops.mla_context(
        query,
        selected,
        rows,
        sink,
        0.04,
    )
    expected = attention_ops.mla_context(
        query,
        selected,
        kv,
        sink,
        0.04,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("queries", [1, 6])
def test_compact_draft_c8_rows_preserves_request_order(queries):
    from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
    from vllm_ascend.ops.triton.hy_v4_flash.dfly import compact_draft_c8_rows

    batch, candidates = 3, 7
    generator = torch.Generator().manual_seed(1024)
    rows = torch.randint(256, (batch, candidates, C8_ROW_BYTES), dtype=torch.uint8, generator=generator)
    columns = torch.arange(candidates).expand(batch * queries, -1)
    query_ids = torch.arange(batch * queries)[:, None]
    selected = columns.masked_fill((columns + query_ids) % 3 == 0, -1)
    selected[0] = -1
    selected[-1] = columns[-1]

    query_indices = selected if queries == 1 else selected.reshape(batch, queries, candidates)
    packed, indices, lengths, active = compact_draft_c8_rows(rows, query_indices)

    for query, valid in enumerate(selected >= 0):
        source = rows[query // queries]
        count = int(valid.sum())
        expected = source[:1].expand(candidates, -1).clone()
        expected[:count] = source[valid]
        assert torch.equal(packed[query], expected)
        assert lengths[query] == max(count, 1)
        assert active[query] == (count > 0)
        expected_indices = torch.arange(candidates, dtype=torch.int32)
        expected_indices[max(count, 1) :] = -1
        assert torch.equal(indices[query, 0, 0], expected_indices)


@pytest.mark.parametrize("queries", [1, 6])
def test_compact_draft_c8_rows_shares_causal_history(queries):
    from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
    from vllm_ascend.ops.triton.hy_v4_flash.dfly import compact_draft_c8_rows

    batch, history = 3, 9
    candidates = history + queries
    generator = torch.Generator().manual_seed(1024)
    rows = torch.randint(256, (batch, candidates, C8_ROW_BYTES), dtype=torch.uint8, generator=generator)
    selected = torch.arange(candidates).expand(batch, queries, -1).clone()
    selected[0, :, :history] = -1
    selected[1, :, :history:2] = -1
    selected[2].fill_(-1)
    offsets = torch.arange(queries)
    selected[..., -queries:].masked_fill_(offsets[None, :] > offsets[:, None], -1)

    expected, expected_indices, expected_lengths, expected_active = compact_draft_c8_rows(rows, selected)
    packed, indices, lengths, active = compact_draft_c8_rows(rows, selected, share_history=True)
    assert packed.shape == rows.shape
    torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)
    torch.testing.assert_close(lengths, expected_lengths, rtol=0, atol=0)
    torch.testing.assert_close(active, expected_active, rtol=0, atol=0)
    for query, is_active in enumerate(active):
        if is_active:
            count = int(lengths[query])
            assert torch.equal(packed[query // queries, :count], expected[query, :count])
