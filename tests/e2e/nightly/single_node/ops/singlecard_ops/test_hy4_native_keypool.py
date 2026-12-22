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
