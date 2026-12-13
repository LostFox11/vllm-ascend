# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch
import torch_npu

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, pack_c8_components
from vllm_ascend.ops.triton.hy_v4_flash.draft_paged_c8_attention import draft_paged_c8_attention
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@torch.inference_mode()
def test_paged_qsfa_matches_dense_attention_with_one_sink():
    """Write across nonadjacent target pages and compare with dense attention."""
    enable_custom_op()
    torch.manual_seed(1024)
    history, queries, heads, block_size = 61, 6, 32, 64
    latent = torch.randn(history + queries, 512, device="npu", dtype=torch.bfloat16)
    rope = torch.randn(history + queries, 64, device="npu", dtype=torch.bfloat16)
    payload, scales = torch_npu.npu_dynamic_block_quant(
        latent.unsqueeze(1), dst_type=torch.float8_e4m3fn, row_block_size=1, col_block_size=SFA_QSFA_TILE_SIZE
    )
    rows = pack_c8_components(payload, rope, scales)
    cache = torch.full((4 * block_size, C8_ROW_BYTES + 64), 0xA5, dtype=torch.uint8, device="npu")
    table = torch.tensor([[3, 1]], dtype=torch.int32, device="npu")
    logical = torch.arange(history + queries, device="npu")
    slots = table[0, logical // block_size].long() * block_size + logical % block_size
    cache[slots[:history], :C8_ROW_BYTES] = rows[:history]
    original = cache.clone()
    selected = torch.full((1, queries, 128 + queries), -1, dtype=torch.int32, device="npu")
    recalled = torch.tensor([1, 3, 58, 60], device="npu")
    selected[:, :, :4] = recalled
    for step in range(queries):
        selected[0, step, 128 : 128 + step + 1] = torch.arange(history, history + step + 1, device="npu")
    positions = torch.arange(history, history + queries, dtype=torch.int32, device="npu")[None]
    query = torch.randn(queries, heads, 576, dtype=torch.bfloat16, device="npu")
    sinks = torch.linspace(-2, 2, heads, device="npu")
    scale = 576**-0.5

    def attend(q, draft_payload, draft_rope):
        return draft_paged_c8_attention(
            q,
            cache,
            table,
            block_size,
            pack_c8_components(draft_payload, draft_rope.contiguous(), scales[history:]),
            slots[history:][None],
            positions,
            selected,
            sinks,
            scale,
        )

    actual = attend(query, payload[history:], rope[history:])
    # Reconstruct quantized KV on CPU independently of the DFly decoder.
    dense_latent = (payload.cpu().float().reshape(-1, 4, 128) * scales.cpu().reshape(-1, 4, 1)).flatten(1)
    dense_rows = torch.cat((dense_latent, rope.cpu().float()), dim=-1)
    cpu_query, cpu_sinks = query.cpu().float(), sinks.cpu()
    reference = []
    for step in range(queries):
        ids = torch.cat((recalled.cpu(), torch.arange(history, history + step + 1)))
        kv = dense_rows[ids]
        scores = cpu_query[step] @ kv.T * scale
        probability = torch.cat((scores, cpu_sinks[:, None]), dim=-1).softmax(-1)[:, :-1]
        reference.append(probability @ kv[:, :512])
    expected = torch.stack(reference)
    torch.testing.assert_close(actual.cpu().float(), expected, atol=2**-6, rtol=2**-6)
    assert (actual.cpu().float() - expected).abs().max() <= 1
    original[slots[history:], :C8_ROW_BYTES] = rows[history:]
    torch.testing.assert_close(cache, original, rtol=0, atol=0)
    # Rewrite the same draft slots with different KV. Zero query logits
    # give an independent sum/(count + exp(sink)) reference for the second step.
    next_payload = (-payload[history:].float()).to(payload.dtype)
    next_rope = -rope[history:]
    updated = attend(torch.zeros_like(query), next_payload, next_rope)
    numerator = dense_latent[recalled.cpu()].sum(0) - dense_latent[history:].cumsum(0)
    counts = recalled.numel() + torch.arange(1, queries + 1)
    expected_update = numerator[:, None] / (counts[:, None, None] + cpu_sinks.exp()[None, :, None])
    torch.testing.assert_close(updated.cpu().float(), expected_update, atol=2**-6, rtol=2**-6)
    assert (updated.cpu().float() - expected_update).abs().max() <= 1
    original[slots[history:], :C8_ROW_BYTES] = pack_c8_components(next_payload, next_rope, scales[history:])
    torch.testing.assert_close(cache, original, rtol=0, atol=0)
