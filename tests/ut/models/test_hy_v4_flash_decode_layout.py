# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.models.hy_v4_flash.attention_ops import _indexpool_selection_geometry
from vllm_ascend.models.hy_v4_flash.rope_layout import pack_decode_rotary_inputs


@pytest.mark.parametrize("rows", [0, 1, 6, 8, 48, 96, 97])
def test_rotary_pack_cpu_keeps_original_path(rows):
    query = torch.empty(rows, 64, 256, dtype=torch.bfloat16)[..., -64:]
    key = torch.empty(rows, 576, dtype=torch.bfloat16)[..., -64:]
    assert pack_decode_rotary_inputs(query, key) is None


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_selection_cpu_preserves_signed_floor_and_int32_cast_order(dtype, stride):
    limits = torch.iinfo(dtype)
    values = [limits.min, -5, -4, -3, -1, 0, 1, 3, 4, 2047, 2048, 131071, limits.max]
    if dtype == torch.int64:
        values += [2**33 - 1, 2**33, 2**33 + 2048]
    storage = torch.zeros(len(values) * stride, dtype=dtype)
    visible = storage[::stride]
    visible.copy_(torch.tensor(values, dtype=dtype))
    actual = _indexpool_selection_geometry(visible)
    expected_cutoff = torch.div(visible, 4, rounding_mode="floor")
    expected = (
        expected_cutoff[-1:].to(torch.int32).clamp_min(512),
        torch.remainder(visible[-1:], 4).to(torch.int32),
        expected_cutoff,
        torch.arange(4),
    )
    for result, reference in zip(actual, expected):
        assert result.dtype == reference.dtype
        assert torch.equal(result, reference)
    assert torch.equal(visible, torch.tensor(values, dtype=dtype))
