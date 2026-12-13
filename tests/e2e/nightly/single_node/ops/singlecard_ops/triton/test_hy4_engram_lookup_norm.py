# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash import engram_lookup_norm as engram_lookup_norm_ops

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize(
    "kind,tokens",
    [
        ("decode", 0),
        ("decode", 1),
        ("decode", 32),
        ("decode", 512),
        ("prefill", 512),
        ("prefill", 4096),
        ("inverse", 512),
        ("inverse", 4096),
    ],
)
@torch.inference_mode()
def test_lookup_norm_matches_reference(kind, tokens):
    generator = torch.Generator().manual_seed(1024)
    heads, head_dim = 16, 96
    source = torch.randn(tokens, heads, head_dim, generator=generator)
    hashes = torch.arange(tokens * heads).reshape(tokens, heads).int()
    hashes[:, ::7] = -1
    gamma = torch.rand(heads, head_dim, generator=generator) + 0.5
    eps = torch.finfo(torch.float32).eps
    expected_lookup = ((source * (source.square().mean(-1, keepdim=True) + eps).rsqrt()) * gamma).bfloat16()
    expected_lookup.masked_fill_((hashes < 0)[..., None], 0)
    rows, ids, weights = source.to("npu"), hashes.to("npu"), gamma.to("npu")
    if kind == "decode":
        # TP-local head columns need not be contiguous.
        strided = torch.empty(tokens, heads * 2, dtype=ids.dtype, device="npu")
        strided[:, ::2] = ids
        actual_lookup = engram_lookup_norm_ops.fused_lookup_norm(rows, strided[:, ::2], weights, eps, torch.bfloat16)
    else:
        rows.masked_fill_(ids[..., None] < 0, 0)
        inverse = (rows.square().mean(-1, keepdim=True) + eps).rsqrt() if kind == "inverse" else None
        actual_lookup = engram_lookup_norm_ops.apply_lookup_norm(rows, weights, torch.bfloat16, eps, inverse=inverse)
    torch.testing.assert_close(actual_lookup.cpu(), expected_lookup, rtol=2**-6, atol=2**-6)
