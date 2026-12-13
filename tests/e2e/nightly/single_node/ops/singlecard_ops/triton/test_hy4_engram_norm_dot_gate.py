# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash import engram_norm_dot_gate as engram_norm_dot_gate_ops

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("tokens", [1, 32, 512])
@torch.inference_mode()
def test_norm_dot_gate_matches_reference(tokens):
    generator = torch.Generator().manual_seed(1024)
    width, channels = 3072, 4
    eps = torch.finfo(torch.float32).eps
    packed = torch.randn(tokens, channels + 1, width, generator=generator).bfloat16()
    query = torch.randn(tokens, channels, width, generator=generator).bfloat16()
    key_gamma = (torch.rand(channels, width, generator=generator) + 0.5).bfloat16()
    query_gamma = (torch.rand(channels, width, generator=generator) + 0.5).bfloat16()
    key = packed[:, :channels].float()
    normalized_key = ((key * (key.square().mean(-1, keepdim=True) + eps).rsqrt()) * key_gamma.float()).bfloat16()
    q = query.float()
    normalized_query = ((q * (q.square().mean(-1, keepdim=True) + eps).rsqrt()) * query_gamma.float()).bfloat16()
    dots = (normalized_key * normalized_query).sum(-1)
    scaled = dots * width**-0.5
    expected_gate = (scaled.abs().clamp_min(1e-6).sqrt() * scaled.sign()).sigmoid()
    packed_npu, query_npu = packed.to("npu"), query.to("npu")
    gate = engram_norm_dot_gate_ops.fused_norm_dot_gates(
        packed_npu[:, 0], query_npu, key_gamma.to("npu"), query_gamma.to("npu"), eps, eps
    )
    torch.testing.assert_close(gate.cpu(), expected_gate, rtol=2**-6, atol=2**-6)
