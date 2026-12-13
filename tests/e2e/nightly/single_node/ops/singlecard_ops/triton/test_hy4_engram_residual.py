# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash import engram_residual as engram_residual_ops

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("tokens", [1, 32, 512])
@torch.inference_mode()
def test_residual_matches_reference(tokens):
    generator = torch.Generator().manual_seed(1024)
    width, channels, heads = 3072, 4, 16
    eps = torch.finfo(torch.float32).eps
    value = torch.randn(tokens, width, generator=generator).bfloat16().float()
    expected_gate = torch.rand(tokens, channels, generator=generator)
    gate = expected_gate.to("npu")
    hidden = torch.randn(tokens, channels, width, generator=generator).bfloat16() * 0.1
    hashes = torch.zeros(tokens, heads, dtype=torch.int32)
    inverse = (value.square().mean(-1) + eps).rsqrt()
    gamma = torch.rand(width, generator=generator) + 0.5
    scales = torch.rand(channels, width, generator=generator) * 0.1
    hashes[0] = -1
    residual = ((expected_gate.float()[..., None] + scales) * ((gamma * value) * inverse[:, None])[:, None]).bfloat16()
    residual.masked_fill_((hashes < 0).all(-1)[:, None, None], 0)
    expected = hidden + residual
    actual = engram_residual_ops.engram_residual(
        hidden.to("npu"),
        hashes.to("npu"),
        gate,
        scales.to("npu"),
        value.to("npu"),
        gamma=gamma.to("npu"),
        inverse=inverse.to("npu"),
    ).cpu()
    torch.testing.assert_close(actual, expected, rtol=2**-6, atol=2**-6)
    assert (actual.float() - expected.float()).abs().max() <= 1
