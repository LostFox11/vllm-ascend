# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash import engram_lookup_norm as engram_lookup_norm_ops

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("tokens", [1, 32, 512])
@torch.inference_mode()
def test_lookup_norm_matches_reference(tokens):
    generator = torch.Generator().manual_seed(1024)
    heads, head_dim = 16, 96
    source = torch.randn(tokens, heads, head_dim, generator=generator)
    hashes = torch.arange(tokens * heads).reshape(tokens, heads).int()
    hashes[:, ::7] = -1
    gamma = torch.rand(heads, head_dim, generator=generator) + 0.5
    eps = torch.finfo(torch.float32).eps
    expected_lookup = ((source * (source.square().mean(-1, keepdim=True) + eps).rsqrt()) * gamma).bfloat16()
    expected_lookup.masked_fill_((hashes < 0)[..., None], 0)
    actual_lookup = engram_lookup_norm_ops.fused_lookup_norm(
        source.to("npu"), hashes.to("npu"), gamma.to("npu"), eps, torch.bfloat16
    )
    torch.testing.assert_close(actual_lookup.cpu(), expected_lookup, rtol=2**-6, atol=2**-6)
