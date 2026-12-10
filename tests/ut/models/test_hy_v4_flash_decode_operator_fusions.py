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


def make_prolog_layer():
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
        q_a_proj=projection(1024, 1024),
        q_b_proj=projection(1024, 256),
        kv_a_proj_with_mqa=projection(1024, 576),
        q_a_layernorm=SimpleNamespace(weight=torch.ones(1024, dtype=torch.bfloat16), variance_epsilon=1e-5),
        latent_dim=512,
        rope_dim=64,
    )


def test_prolog_padding_preserves_rmsnorm_and_reload_addresses(monkeypatch):
    monkeypatch.setattr(quant_mla_prolog.torch_npu, "npu_format_cast", lambda value, fmt: value)
    layer = make_prolog_layer()
    state = quant_mla_prolog.prepare(layer)
    assert state["weights"][0].shape == (1024, 2048)
    assert state["weights"][1].shape == (2048, 256)
    # Compare the padded norm to the checkpoint norm, including nonzero epsilon.
    torch.manual_seed(31)
    query = torch.randn(4, 1024)
    padded = torch.nn.functional.pad(query, (0, 1024))
    expected = query * torch.rsqrt(query.square().mean(-1, keepdim=True) + 1e-5)
    actual = padded * torch.rsqrt(padded.square().mean(-1, keepdim=True) + state["epsilon"]) * state["gamma"].float()
    torch.testing.assert_close(actual[:, :1024], expected, rtol=0.004, atol=0.004)
    assert actual[:, 1024:].count_nonzero() == 0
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
