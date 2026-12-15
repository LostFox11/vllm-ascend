# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 native rank-local vocabulary mapping against independent CPU references."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash import vocab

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
def test_vocab_indices_match_shard_boundaries(rows):
    shard = SimpleNamespace(
        org_vocab_start_index=60416,
        org_vocab_end_index=90624,
        num_org_vocab_padding=128,
        added_vocab_start_index=120832,
        added_vocab_end_index=120840,
    )
    ids = torch.tensor([-1, 60415, 60416, 90623, 90624, 120831, 120832, 120839, 120840], dtype=torch.int64)
    ids = ids[torch.arange(rows) % ids.numel()]
    valid_org, valid_added = (ids >= 60416) & (ids < 90624), (ids >= 120832) & (ids < 120840)
    for padding in (None, 30344):
        index, mask = vocab.vocab_indices(ids.npu(), shard, padding_index=padding)
        expected = torch.where(valid_org, ids - 60416, ids - 120832 + 30336)
        expected[~(valid_org | valid_added)] = 0 if padding is None else padding
        assert torch.equal(index.cpu().long(), expected)
        assert index.dtype == (torch.int64 if padding is None else torch.int32)
        if padding is None:
            assert torch.equal(mask.cpu(), ~(valid_org | valid_added))
        else:
            assert mask is None
