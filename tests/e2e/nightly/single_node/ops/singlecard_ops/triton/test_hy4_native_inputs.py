# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 native executor-owned target embedding preparation against independent CPU references."""

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash import native_inputs

pytestmark = [
    pytest.mark.skipif(
        not HAS_TRITON or get_ascend_device_type() != AscendDeviceType.A5,
        reason="requires Ascend A5 Triton support",
    ),
    pytest.mark.e2e_coverage(
        arch="moe", feature="sfa_dsa", parallel="", deploy="", hardware="A5", quantization="BF16", graph_mode="eager"
    ),
]


@pytest.mark.parametrize(
    "tokens,weight_dtype,output_dtype",
    [
        (0, torch.bfloat16, torch.bfloat16),
        (1, torch.bfloat16, torch.bfloat16),
        (48, torch.bfloat16, torch.bfloat16),
        (96, torch.bfloat16, torch.bfloat16),
        (48, torch.float16, torch.float16),
        (48, torch.float32, torch.bfloat16),
        (48, torch.bfloat16, torch.float32),
    ],
)
@torch.inference_mode()
def test_target_embedding_preserves_padding_and_strided_outputs(tokens, weight_dtype, output_dtype):
    torch.manual_seed(1024)
    weight = torch.randn(9, 6144).to(weight_dtype)[:, ::2]
    ids = torch.tensor([-1, 0, 3, 8])[torch.arange(tokens) % 4]
    storage = torch.full((tokens + 2, 6144), 7, device="npu", dtype=output_dtype)
    output = storage[:, ::2]
    device_weight = weight.repeat_interleave(2, dim=1).npu()[:, ::2]
    device_ids = ids.repeat_interleave(2).npu()[::2]
    native_inputs.prepare_target_embeddings(device_ids, device_weight, output)
    assert torch.equal(output[:tokens].cpu(), weight[ids.clamp_min(0)].to(output_dtype))
    assert output[tokens:].eq(7).all()
    assert storage[:, 1::2].eq(7).all()
