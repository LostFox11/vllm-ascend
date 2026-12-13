# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import pack_c8_components
from vllm_ascend.ops.triton.hy_v4_flash import attention_ops
from vllm_ascend.ops.triton.hy_v4_flash import c8_sparse_attention as c8_ops

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("rows,candidates", [(1, 128), (16, 512), (32, 2048)])
@torch.inference_mode()
def test_cann_sparse_attention_matches_fp32_sink_reference(rows, candidates):
    generator = torch.Generator().manual_seed(1024)
    heads = 64
    latent = torch.randint(-8, 9, (rows, candidates, 512), generator=generator).float() / 8
    rope = torch.randn(rows, candidates, 64, generator=generator).mul_(0.125).bfloat16()
    scales = torch.full((rows * candidates, 4), 0.5, device="npu")
    packed = pack_c8_components(
        latent.reshape(-1, 512).to(torch.float8_e4m3fn).to("npu"), rope.reshape(-1, 64).to("npu"), scales
    ).reshape(rows, candidates, -1)
    query = torch.randn(rows, heads, 576, generator=generator).mul_(0.125).bfloat16()
    selected = torch.arange(candidates).expand(rows, -1).clone()
    selected[torch.arange(rows)[:, None] % 17 + candidates - 17 <= torch.arange(candidates)] = -1
    if rows > 1:
        selected[0] = -1
    sink = torch.linspace(-1, 1, heads)
    kv = torch.cat((latent * 0.5, rope.float()), -1)
    scores = torch.einsum("qhd,qkd->qhk", query.float(), kv) * 576**-0.5
    scores.masked_fill_(selected[:, None] < 0, -torch.inf)
    probabilities = torch.cat((scores, sink.float()[None, :, None].expand(rows, -1, -1)), -1).softmax(-1)[..., :-1]
    expected = torch.einsum("qhk,qkd->qhd", probabilities, latent * 0.5).bfloat16()
    actual = attention_ops.attend_compact_c8(
        query.to("npu"), packed, selected.to("npu"), sink.to("npu"), 576**-0.5, fuse_metadata=True
    ).cpu()
    torch.testing.assert_close(actual, expected, rtol=2**-6, atol=2**-6)
    assert (actual.float() - expected.float()).abs().max() <= 1


@pytest.mark.parametrize(
    "window,batch,queries,width",
    [
        (True, 1, 6, 512),
        (True, 16, 6, 512),
        (True, 32, 6, 512),
        (False, 1, 1, 128),
        (False, 32, 6, 2048),
        (False, 1, 1, 8192),
    ],
)
@torch.inference_mode()
def test_c8_candidate_metadata_reads_strides_and_replayed_visibility(window, batch, queries, width):
    shape = (batch, queries) if window else (batch * queries, width)
    source = torch.empty((*shape[:-1], shape[-1] * 2), dtype=torch.int64, device="npu")[:, ::2]
    cpu = torch.arange(source.numel()).reshape(shape)

    def prepare():
        return c8_ops.window_c8_selection(source, width) if window else (source, c8_ops.compact_c8_metadata(source))

    def check(actual):
        selected, (lengths, used_lengths, indices) = actual
        if window:
            count = (cpu + 1).clamp(0, width)
            lanes = torch.arange(width)
            expected = (cpu + 1 - width).clamp_min(0)[..., None] + lanes
            expected.masked_fill_(lanes >= count[..., None], -1)
        else:
            count = (cpu >= 0).sum(-1)
            expected = cpu
        assert torch.equal(selected.cpu(), expected)
        assert torch.equal(lengths.cpu(), count.flatten().int())
        assert torch.equal(used_lengths.cpu(), count.flatten().clamp_min(1).int())
        assert torch.equal(indices.cpu().flatten(1), torch.arange(width, dtype=torch.int32).expand(batch * queries, -1))

    source.copy_(cpu)
    check(prepare())
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        prepare()
        prepare()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        actual = prepare()
    for step in range(2):
        cpu = cpu + width + 17 if window else cpu.flip(-1).clone()
        cpu[0] = -1
        if not window:
            cpu[:, step::7] = -1
        with torch.npu.stream(stream):
            source.copy_(cpu)
            graph.replay()
        stream.synchronize()
        check(actual)
