# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 native local-expert mask against independent CPU references."""

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash import moe

pytestmark = [
    pytest.mark.skipif(
        not HAS_TRITON or get_ascend_device_type() != AscendDeviceType.A5,
        reason="requires Ascend A5 Triton support",
    ),
    pytest.mark.e2e_coverage(
        arch="moe", feature="sfa_dsa", parallel="", deploy="", hardware="A5", quantization="BF16", graph_mode="eager"
    ),
]


@pytest.mark.parametrize("rows", [1, 48, 96, 511, 512, 513, 4096, 16384])
@torch.inference_mode()
def test_local_expert_masks_match_local_map(rows):
    expert_map = torch.arange(512, dtype=torch.int32)
    expert_map[1::2] = -1
    experts = (torch.arange(rows * 16).reshape(rows, 16) % 1024 - 512).int()
    weights = torch.linspace(-1, 1, rows * 16).reshape(rows, 16)
    expected_weights = weights * (expert_map[experts.remainder(512)] != -1)
    actual = moe.mask_local_experts(expert_map.npu(), experts.npu(), weights.npu(), dtype=torch.bfloat16)
    assert torch.equal(actual.cpu(), expected_weights.bfloat16())
