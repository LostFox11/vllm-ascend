# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.models.hy_v4_flash import attention_ops, quant_mla_prolog


@pytest.mark.parametrize("width", [127, 130])
@pytest.mark.parametrize("heads", [32, 64])
def test_flashmla_compact_pages_preserve_values_and_empty_queries(width, heads):
    query = torch.zeros(2, heads, 576, dtype=torch.bfloat16)
    keys = torch.arange(2 * width * 576, dtype=torch.float32).reshape(2, width, 576).to(torch.bfloat16)
    lengths = torch.tensor([width, 0], dtype=torch.int32)
    sink = torch.zeros(heads)
    pages = (width + 127) // 128
    calls = []

    def metadata(used, nheads, kvheads, **kwargs):
        assert nheads == heads and kvheads == 1
        assert used.tolist() == [width, 1]
        return torch.empty(0)

    def flash(query_arg, paged, **kwargs):
        calls.append(True)
        assert query_arg.shape == (2, 1, heads, 576)
        assert paged.shape == (2 * pages, 128, 1, 576)
        restored = paged.reshape(2, pages * 128, 576)
        torch.testing.assert_close(restored[:, :width], keys)
        assert restored[:, width:].count_nonzero() == 0
        assert kwargs["block_table"].tolist() == torch.arange(2 * pages).reshape(2, pages).tolist()
        assert kwargs["sinks"] is sink
        assert kwargs["layout_kv"] == "PA_BBND"
        return torch.ones(2, 1, heads, 512), None

    module = SimpleNamespace(flash_mla=flash, flash_mla_metadata=metadata)
    with patch.dict(sys.modules, {"cann_ops_transformer.ops": module}):
        output = attention_ops.flash_mla_context(query, keys, lengths, sink, 0.1)
    assert calls == [True]
    assert output[0].eq(1).all()
    assert output[1].count_nonzero() == 0


def make_prolog_layer(rank=1024):
    scheme = object.__new__(quant_mla_prolog.AscendW8A8MXFP8DynamicLinearMethod)
    scheme.group_size = 32
    scheme.dynamic_mx_quant_scale_alg = 0

    def projection(inputs, outputs):
        return SimpleNamespace(
            weight=torch.zeros(inputs, outputs, dtype=torch.float8_e4m3fn),
            weight_scale=torch.full((inputs // 64, outputs, 2), 127, dtype=torch.uint8),
            quant_method=SimpleNamespace(quant_method=scheme),
        )

    return SimpleNamespace(
        q_a_proj=projection(1024, rank),
        q_b_proj=projection(rank, 256),
        kv_a_proj_with_mqa=projection(1024, 576),
        q_a_layernorm=SimpleNamespace(weight=torch.ones(rank, dtype=torch.bfloat16), variance_epsilon=1e-5),
        latent_dim=512,
        rope_dim=64,
    )


@pytest.mark.parametrize("rank", [1024, 1536, 2048])
def test_prolog_padding_preserves_rmsnorm_and_reload_addresses(monkeypatch, rank):
    monkeypatch.setattr(quant_mla_prolog.torch_npu, "npu_format_cast", lambda value, fmt: value)
    layer = make_prolog_layer(rank)
    torch.manual_seed(31)
    layer.q_a_layernorm.weight.copy_(torch.randn(rank).bfloat16())
    layer.q_a_proj.weight.fill_(1)
    layer.q_b_proj.weight.fill_(1)
    layer.q_a_proj.weight_scale.copy_(torch.randint(110, 140, layer.q_a_proj.weight_scale.shape, dtype=torch.uint8))
    state = quant_mla_prolog.prepare(layer)
    padded_rank = 2048 if rank == 1024 else rank
    repeats = padded_rank // rank
    assert state["weights"][0].shape == (1024, padded_rank)
    assert state["weights"][1].shape == (padded_rank, 256)
    assert state["epsilon"] == layer.q_a_layernorm.variance_epsilon
    torch.testing.assert_close(state["gamma"], layer.q_a_layernorm.weight.repeat(repeats), rtol=0, atol=0)
    if repeats > 1:
        weights = state["weights"][0].view(torch.uint8)
        assert torch.equal(weights[:, :rank], weights[:, rank:])
        assert torch.equal(state["scales"][0].view(torch.uint8)[:rank], state["scales"][0].view(torch.uint8)[rank:])
        assert state["weights"][1].view(torch.uint8)[rank:].count_nonzero() == 0
    # Repeating Q-A leaves its mean square unchanged. In particular, gamma
    # stays bit-identical instead of incurring a second BF16 rounding.
    query = torch.randn(4, rank)
    padded = query.repeat(1, repeats)
    expected = query * torch.rsqrt(query.square().mean(-1, keepdim=True) + 1e-5)
    expected *= layer.q_a_layernorm.weight.float()
    actual = padded * torch.rsqrt(padded.square().mean(-1, keepdim=True) + state["epsilon"]) * state["gamma"].float()
    torch.testing.assert_close(actual[:, :rank], expected, rtol=1e-6, atol=1e-6)
    tensors = [*state["weights"], *state["scales"], state["gamma"], state["slots"], state["kv"], state["kr"]]
    addresses = [t.data_ptr() for t in tensors]
    layer.q_a_layernorm.weight.fill_(2)
    refreshed = quant_mla_prolog.prepare(layer, previous=state)
    assert refreshed is state
    assert addresses == [t.data_ptr() for t in tensors]
    assert state["gamma"][:1024].float().mean() > 1


def test_prolog_keeps_non_mxfp8_layer_on_native_path():
    projection = SimpleNamespace(quant_method=None)
    layer = SimpleNamespace(q_a_proj=projection, q_b_proj=projection, kv_a_proj_with_mqa=projection)
    assert quant_mla_prolog.prepare(layer) is None


def test_prolog_runtime_preserves_bf16_projection_boundaries(monkeypatch):
    hidden = torch.randn(3, 8, dtype=torch.bfloat16)
    q = torch.randn(3, 2 * (192 + 64), dtype=torch.bfloat16)
    qc = torch.randn(3, 1024, dtype=torch.bfloat16)
    kv = torch.randn(3, 576, dtype=torch.bfloat16)
    gamma = torch.randn(512, dtype=torch.bfloat16)

    def project_query(x):
        assert x is hidden
        return q, qc

    def kv_projection(x):
        assert x is hidden
        return kv, None

    def norm(x):
        return (x.float() * gamma.float()).bfloat16()

    layer = SimpleNamespace(
        q_a_layernorm=SimpleNamespace(weight=torch.ones(1024, dtype=torch.bfloat16)),
        _project_query=project_query,
        kv_a_proj_with_mqa=kv_projection,
        kv_a_layernorm=norm,
        local_heads=2,
        nope_dim=192,
        rope_dim=64,
        latent_dim=512,
    )

    def forbidden(*args):
        raise AssertionError("FP32-intermediate fused Prolog must not run")

    monkeypatch.setattr(quant_mla_prolog, "_project_fused", forbidden)
    qn, qr, kc, kr, actual_qc = quant_mla_prolog.project(layer, hidden)
    torch.testing.assert_close(qn, q.view(3, 2, 256)[..., :192], rtol=0, atol=0)
    torch.testing.assert_close(qr, q.view(3, 2, 256)[..., 192:], rtol=0, atol=0)
    torch.testing.assert_close(kc, norm(kv[:, :512]), rtol=0, atol=0)
    torch.testing.assert_close(kr, kv[:, 512:], rtol=0, atol=0)
    assert actual_qc is qc

