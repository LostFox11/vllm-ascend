# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.hy_v4_flash.attention import pack_c8_li_rows, prepare_tail, select_many_c8
from vllm_ascend.ops.hy4_keypool import pool_complete_groups, pool_key_indices

pytestmark = pytest.mark.skipif(not is_950(), reason="HY4 FlashInfer pooling kernels require A5")


@pytest.fixture(scope="module", autouse=True)
def require_flashinfer_hy4():
    pytest.importorskip("flashinfer.hy_v4", reason="Install FlashInfer-Ascend A5 with HY4 operators")


@pytest.mark.parametrize("groups", [128, 512, 1024])
@torch.inference_mode()
def test_flashinfer_keypool_matches_fp32_reference(groups):
    torch.manual_seed(1024)
    raw = torch.randn(groups, 4, 128, device="npu", dtype=torch.bfloat16)
    wk = torch.randn(128, 128, device="npu") * 0.02
    gate = torch.randn_like(wk) * 0.02
    ape = torch.randn(4, 128, device="npu") * 0.1
    values = torch.nn.functional.linear(raw.float(), wk)
    weights = (torch.nn.functional.linear(raw.float(), gate) + ape).softmax(dim=1)
    expected = (values * weights).sum(dim=1)
    torch.testing.assert_close(pool_complete_groups(raw, wk, gate, ape), expected, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("groups", [16, 32])
@torch.inference_mode()
def test_decode_keypool_norm_rope(groups):
    torch.manual_seed(161)
    raw = torch.randn(groups, 4, 128, dtype=torch.bfloat16)
    wk, gate = torch.randn(2, 128, 128) * 0.02
    ape = torch.randn(4, 128) * 0.1
    gamma = torch.rand(128)
    phase = torch.randn(groups, 32)
    cos, sin = phase.cos(), phase.sin()
    actual = pool_complete_groups(
        raw.npu(), wk.npu(), gate.npu(), ape.npu(), gamma=gamma.npu(), rope=(cos.npu(), sin.npu())
    )
    # The fused kernel rounds to BF16 only after rotating the last 64 channels.
    weights = (raw.double() @ gate.double().T + ape).softmax(dim=1)
    pooled = ((raw.double() @ wk.double().T) * weights).sum(dim=1)
    normalized = pooled * (pooled.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt() * gamma
    even, odd = normalized[:, 64::2], normalized[:, 65::2]
    expected = torch.cat((normalized[:, :64], even * cos - odd * sin, odd * cos + even * sin), dim=-1)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.cpu().double(), expected, rtol=0.008, atol=1e-5)


@pytest.mark.parametrize("rows,visible", [(1, 2048), (11, 133129), (15, 133140), (17, 133121), (603, 133140)])
@torch.inference_mode()
def test_flashinfer_pki_matches_qli(rows, visible):
    torch.manual_seed(1024)
    query = torch.randn(rows, 16, 128, device="npu", dtype=torch.bfloat16)
    key = torch.randn(visible // 4, 128, device="npu", dtype=torch.bfloat16)
    weights = torch.randn(rows, 16, device="npu")
    packed_key = pack_c8_li_rows(key)
    actual = pool_key_indices(pack_c8_li_rows(query), weights, packed_key, visible, 4, 2048)
    positions = torch.arange(visible - rows, visible, device=query.device)
    expected = select_many_c8(
        query,
        weights,
        packed_key,
        visible - rows + 16,
        tail=prepare_tail(positions, 4),
        ratio=4,
        budget=511,
    )
    # Order is not relevant to the candidate-set comparison.
    torch.testing.assert_close(actual.sort(dim=-1).values, expected.sort(dim=-1).values, rtol=0, atol=0)
    assert ((actual == -1) | ((actual >= 0) & (actual <= positions[:, None]))).all().item()


@pytest.mark.parametrize("batch,queries,history", [(9, 1, 8192), (16, 6, 131072), (17, 6, 133120), (32, 6, 131072)])
@torch.inference_mode()
def test_full_decode_pool_matches_eight_request_tiles(batch, queries, history):
    from vllm_ascend.ops.triton.hy_v4_flash.select_indexpool import select_pages

    torch.manual_seed(1024)
    device = "npu"
    block = 512
    columns = (history + block - 1) // block
    pages = 24
    tables = torch.randint(pages, (batch, columns), dtype=torch.int32, device=device)
    tables[:, :1] = 1
    vals = torch.randn(pages, block // 4, 1, 128, dtype=torch.bfloat16, device=device)
    k, ks = pack_c8_li_rows(vals)
    q = torch.randn(batch, queries, 16, 128, dtype=torch.bfloat16, device=device)
    w = torch.randn(batch, queries, 16, device=device)
    w[-1] = 0
    lens = history - torch.arange(batch, device=device)
    lens[:3] = torch.tensor([0, 2047, 2057], device=device)
    v = (lens[:, None] - queries + torch.arange(queries, device=device)).clamp_min(-1)
    v[4, -1] = -1

    def native(sl, out=None):
        return select_pages(
            q[sl].flatten(0, 1),
            w[sl].flatten(0, 1),
            k,
            tables[sl],
            v[sl],
            columns * (block // 4),
            scales=ks,
            use_pki=True,
            pki_out=out,
        )

    ref = torch.cat([native(slice(i, min(i + 8, batch))) for i in range(0, batch, 8)])
    snapshot = torch.full((batch, queries, 2048), -2, device=device, dtype=torch.int32)
    assert native(slice(None), snapshot).data_ptr() == snapshot.data_ptr()
    assert torch.equal(snapshot, ref)
    hidden = torch.randn(batch * 2, 4, 128, device=device, dtype=torch.bfloat16)
    wk = torch.randn(128, 128, device=device)
    gate = torch.randn_like(wk)
    ape = torch.randn(4, 128, device=device)
    gamma = torch.rand(128, device=device)
    serial = torch.cat([pool_complete_groups(x, wk, gate, ape, gamma=gamma) for x in hidden.split(16)])
    batched = pool_complete_groups(hidden, wk, gate, ape, gamma=gamma)
    assert torch.equal(serial, batched)
