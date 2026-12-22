# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.hy_v4_flash.attention import pack_c8_li_rows, prepare_tail, select_many_c8
from vllm_ascend.ops.hy4_keypool import pool_complete_groups, pool_key_indices
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(not is_950(), reason="HY4 native pooling kernels require A5")


@pytest.mark.parametrize("groups", [128, 512, 1024])
@torch.inference_mode()
def test_native_keypool_matches_fp32_reference(groups):
    assert enable_custom_op()
    torch.manual_seed(1024)
    raw = torch.randn(groups, 4, 128, device="npu", dtype=torch.bfloat16)
    wk = torch.randn(128, 128, device="npu") * 0.02
    gate = torch.randn_like(wk) * 0.02
    ape = torch.randn(4, 128, device="npu") * 0.1
    values = torch.nn.functional.linear(raw.float(), wk)
    weights = (torch.nn.functional.linear(raw.float(), gate) + ape).softmax(dim=1)
    expected = (values * weights).sum(dim=1)
    torch.testing.assert_close(pool_complete_groups(raw, wk, gate, ape), expected, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("rows,visible", [(1, 2048), (11, 133129), (15, 133140), (17, 133121), (603, 133140)])
@torch.inference_mode()
def test_native_pki_matches_qli(rows, visible):
    assert enable_custom_op()
    torch.manual_seed(1024)
    query = torch.randn(rows, 16, 128, device="npu", dtype=torch.bfloat16)
    key = torch.randn(visible // 4, 128, device="npu", dtype=torch.bfloat16)
    weights = torch.randn(rows, 16, device="npu")
    packed_key = pack_c8_li_rows(key)
    actual = pool_key_indices(pack_c8_li_rows(query), weights, packed_key, visible, 4, 2048)
    positions = torch.arange(visible - rows, visible, device=query.device)
    expected = select_many_c8(
        query, weights, packed_key, visible - rows + 16,
        tail=prepare_tail(positions, 4), ratio=4, budget=511,
    )
    # Order is not relevant to the candidate-set comparison.
    torch.testing.assert_close(actual.sort(dim=-1).values, expected.sort(dim=-1).values, rtol=0, atol=0)
    assert ((actual == -1) | ((actual >= 0) & (actual <= positions[:, None]))).all().item()


@pytest.mark.parametrize("batch,queries,history,block", [(9, 1, 4099, 64), (16, 6, 131072, 512), (17, 6, 133120, 512)])
@torch.inference_mode()
def test_tiled_bf16_decode_matches_serial_indexpool(batch, queries, history, block):
    from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import native_indexpool_select, select_bf16_decode_tile
    from vllm_ascend.ops.triton.hy_v4_flash.indexpool_cache import copy_pool_keys, read_active_bf16_pool

    assert enable_custom_op()
    device = "npu"
    torch.manual_seed(36)
    num_blocks = (history + block - 1) // block
    cap = num_blocks * block // 4 + 512
    cache = torch.randn((num_blocks + 2) * block, 64, dtype=torch.bfloat16, device=device)
    table = torch.arange(num_blocks, device=device, dtype=torch.int32)
    lengths = torch.tensor(
        [0, 1, 2047, 2048, 2053] + [history - i for i in range(batch - 5)], device=device, dtype=torch.long
    )
    visible = (lengths[:, None] - queries + torch.arange(queries, device=device)).clamp_min(-1)
    # Match masked tail slots as well as fully padded rows.
    visible[6, -1] = -1
    query = torch.randn(batch, queries, 16, 128, device=device)
    weights = torch.randn(batch, queries, 16, device=device)
    weights[-1] = 0
    for start in range(0, batch, 8):
        count = min(8, batch - start)
        dest = torch.full((count, cap, 1, 128), float("nan"), device=device, dtype=torch.bfloat16)
        refs = []
        for row in range(count):
            i = start + row
            ref = torch.empty(cap, 128, device=device, dtype=torch.bfloat16)
            copy_pool_keys(cache, table, ref, 0, block, 4, write=False, end_group=lengths[i] // 4)
            read_active_bf16_pool(cache, table, dest[row], lengths[i], block)
            used = max(512, int(lengths[i].item()) // 4)
            assert torch.equal(ref[:used], dest[row, :used, 0])
            ids = native_indexpool_select(query[i], weights[i], ref, visible[i], fuse_postprocess=True)
            dense = torch.arange(2048, device=device).expand(queries, -1)
            refs.append(
                torch.where(visible[i, :, None] // 4 > 511, ids, dense.masked_fill(dense > visible[i, :, None], -1))
            )
        sl = slice(start, start + count)
        got = select_bf16_decode_tile(query[sl], weights[sl], dest, visible[sl], {}, start)
        assert torch.equal(got, torch.stack(refs))
