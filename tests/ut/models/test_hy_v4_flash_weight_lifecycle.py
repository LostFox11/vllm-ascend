# SPDX-License-Identifier: Apache-2.0

from importlib.util import find_spec
from types import SimpleNamespace

import pytest

if find_spec("vllm_ascend.models.hy_v4_flash.engram") is None:
    pytest.skip("requires the minimal target PR #25711", allow_module_level=True)

import torch

from vllm_ascend.models.hy_v4_flash import ihc


def _native_head():
    head = object.__new__(ihc.FlashHCHeadLayer)
    torch.nn.Module.__init__(head)
    head.register_buffer("_native_head_phi", None, persistent=False)
    head.register_buffer("_native_head_alpha", None, persistent=False)
    head.register_buffer("_native_head_bias", None, persistent=False)
    head.hc_head_fn = SimpleNamespace(weight=torch.arange(8, dtype=torch.float32).reshape(2, 4))
    head.hc_head_scale = torch.nn.Parameter(torch.tensor([0.5]))
    head.hc_head_base = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    return head


def test_native_head_weights_repack_after_weight_reload():
    head = _native_head()
    assert head._native_head_phi is None

    head.pack_native_head_weights()
    weight = head.hc_head_fn.weight
    torch.testing.assert_close(head._native_head_phi, torch.cat((weight, torch.zeros_like(weight)), 0))
    torch.testing.assert_close(head._native_head_alpha, torch.tensor([0.5, 0.0]))
    torch.testing.assert_close(head._native_head_bias, torch.tensor([1.0, 2.0, 0.0, 0.0]))

    with torch.no_grad():
        head.hc_head_fn.weight.fill_(3.0)
        head.hc_head_scale.fill_(0.25)
        head.hc_head_base.fill_(-1.0)
    head.pack_native_head_weights()
    torch.testing.assert_close(head._native_head_phi, torch.cat((torch.full((2, 4), 3.0), torch.zeros(2, 4)), 0))
    torch.testing.assert_close(head._native_head_alpha, torch.tensor([0.25, 0.0]))
    torch.testing.assert_close(head._native_head_bias, torch.tensor([-1.0, -1.0, 0.0, 0.0]))


def test_prefill_broadcast_buffers_rebuild_after_weight_reload(monkeypatch):
    layer = object.__new__(ihc.FlashHCLayer)
    torch.nn.Module.__init__(layer)
    layer.enable_ihc = True
    layer.config = SimpleNamespace(hidden_size=16)
    layer._prefill_broadcast_source = None

    pre = torch.nn.Module()
    pre.cann_pre_op = object()
    pre.magnitude = 2.0
    pre.hc_mult = 4
    pre.hc_fn = SimpleNamespace(weight=torch.zeros(8, 64))
    pre.hc_scale = torch.zeros(2)
    pre.hc_base = torch.zeros(8)
    pre.layernorm_epsilon = 1e-6
    pre.hc_eps = 1e-6
    pre.broadcast_gate_buffers = {}
    layer.hc_pre = pre

    embedding = SimpleNamespace(
        num_embeddings=32,
        tp_rank=0,
        weight=torch.zeros(16, 16, dtype=torch.bfloat16),
        sharded_lookup=SimpleNamespace(shard_parameters=lambda layer: (0, 16, 0, 0, 0, 16)),
        _reduce_standard_embedding=lambda table: table,
    )
    writes = []
    layer._write_broadcast_gates = lambda pre, scratch, destination: writes.append(destination.shape[0])

    layer.configure_prefill_broadcast(embedding, 256)
    assert pre.broadcast_gate_buffers == {256: "_broadcast_gates_256", 128: "_broadcast_gates_128"}
    source = layer._prefill_broadcast_source
    assert source is not None and source[0] is embedding and source[1] == 256
    initial_writes = len(writes)

    layer.refresh_prefill_broadcast()
    assert pre.broadcast_gate_buffers == {256: "_broadcast_gates_256", 128: "_broadcast_gates_128"}
    assert len(writes) > initial_writes

    layer.clear_prefill_broadcast()
    assert layer._prefill_broadcast_source is None
    assert not pre.broadcast_gate_buffers
    assert "_broadcast_gates_256" not in pre._buffers
    assert not hasattr(pre, "_broadcast_gates_256")
