# SPDX-License-Identifier: Apache-2.0
"""MegaMHC eligibility, graph-constant lifetime and numerical contracts."""

import sys
from importlib.util import find_spec
from types import ModuleType, SimpleNamespace

import pytest

if find_spec("vllm_ascend.models.hy_v4_flash.engram") is None:
    pytest.skip("requires the minimal target PR #25711", allow_module_level=True)

import torch

from vllm_ascend.models.hy_v4_flash import native_model as model
from vllm_ascend.models.hy_v4_flash.native_model import _mega_mhc_identity_buffer


@pytest.mark.parametrize(
    ("tokens", "mode"),
    [
        (2048, "off"),
        (0, "decode"),
        (1, "decode"),
        (192, "prefill"),
        (2048, "prefill"),
    ],
)
def test_mega_mhc_batch_dispatch(tokens, mode, monkeypatch):
    decode = mode == "decode"
    layer = object.__new__(model.AscendHYV4FlashDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.sequence_parallel = False
    layer._mega_mhc_params = object()
    layer._use_mega_mhc_decode = decode
    layer._use_mega_mhc_prefill = mode == "prefill"
    layer.self_attn = SimpleNamespace(layer_name="layer")
    metadata = SimpleNamespace(prefill_reqs=[not decode], decode_seq_lens=torch.tensor([32]) if decode else None)
    monkeypatch.setattr(model, "get_flash_attention_metadata", lambda name: metadata)
    hidden = torch.empty(tokens, 4, 3072, dtype=torch.bfloat16)
    assert layer._can_use_mega_mhc(hidden) == ((decode and tokens >= 1) or (mode == "prefill" and tokens >= 2048))
    layer.sequence_parallel = True
    assert not layer._can_use_mega_mhc(hidden)


@pytest.mark.parametrize("prefill_reqs,decode_seq_lens", [([True], None), ([True, False], None), ([True], [32])])
def test_mega_mhc_decode_does_not_enable_prefill_or_mixed_batches(monkeypatch, prefill_reqs, decode_seq_lens):
    layer = object.__new__(model.AscendHYV4FlashDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.sequence_parallel = False
    layer._mega_mhc_params = object()
    layer._use_mega_mhc_decode = True
    layer.self_attn = SimpleNamespace(layer_name="layer")
    monkeypatch.setattr(
        model,
        "get_flash_attention_metadata",
        lambda name: SimpleNamespace(prefill_reqs=prefill_reqs, decode_seq_lens=decode_seq_lens),
    )
    assert not layer._can_use_mega_mhc(torch.empty(6, 4, 3072, dtype=torch.bfloat16))


@pytest.mark.parametrize(
    "prefill,decode_enabled,prefill_enabled,expected",
    [
        (False, True, False, True),
        (True, True, False, False),
        (True, False, True, False),
        (False, False, True, False),
    ],
)
def test_mega_mhc_mixed_batch_selection(monkeypatch, prefill, decode_enabled, prefill_enabled, expected):
    cls = model.AscendHYV4FlashDecoderLayer
    layer = SimpleNamespace(
        sequence_parallel=False,
        _mega_mhc_params=object(),
        _use_mega_mhc_decode=decode_enabled,
        _use_mega_mhc_prefill=prefill_enabled,
        self_attn=SimpleNamespace(layer_name="attention"),
    )
    monkeypatch.setattr(model, "get_flash_attention_metadata", lambda _: SimpleNamespace(decode_seq_lens=object()))
    monkeypatch.setattr(model, "is_prefill_batch", lambda _: prefill)
    assert cls._has_mega_mhc_batch(layer) is expected


def test_identity_buffer_is_preallocated_for_all_decode_capture_buckets():
    # Default HY4 capture order: largest first, six verification rows/request.
    requests = (128, 64, 32, 16, 8, 7, 6, 5, 4, 3, 2, 1)
    buffer = _mega_mhc_identity_buffer(requests[0] * 6, torch.device("cpu"))
    assert buffer.shape == (requests[0] * 6, 4, 4)
    for batch in requests:
        tokens = batch * 6
        # Every bucket starts at the same address in the preallocated buffer.
        assert buffer[:tokens].data_ptr() == buffer.data_ptr()
        assert buffer[:tokens].is_contiguous()
    torch.testing.assert_close(buffer[:6], torch.eye(4).expand(6, -1, -1), rtol=0, atol=0)


def test_mega_mhc_identity_buffer_is_shared_across_capture_layers():
    layer = SimpleNamespace(_use_mega_mhc=True)
    other_layer = SimpleNamespace(_use_mega_mhc=True)
    non_mega_layer = SimpleNamespace(_use_mega_mhc=False)
    instance = object.__new__(model.AscendHYV4FlashModel)
    torch.nn.Module.__init__(instance)
    instance.layers = [layer, other_layer, non_mega_layer]
    instance.device = torch.device("cpu")
    instance._init_mega_mhc_identity(64)
    assert layer._mega_mhc_identity is other_layer._mega_mhc_identity
    assert layer._mega_mhc_identity.shape == (64, 4, 4)
    assert not hasattr(non_mega_layer, "_mega_mhc_identity")


def test_mega_mhc_post_gate_keeps_hy4_ihc_epsilon(monkeypatch):
    tokens, channels, width = 2, 4, 3
    hidden = torch.zeros(tokens, width)
    residual = torch.zeros(tokens, channels, width)
    raw_post_gate = torch.full((tokens, channels, 1), 0.5)
    eps = 1e-6
    identity = torch.eye(4, dtype=torch.float32).expand(tokens, -1, -1).contiguous()
    ops = ModuleType("cann_ops_transformer.ops")

    def mega_mhc(*args, **kwargs):
        assert kwargs["hc_pre_eps"] == eps
        assert kwargs["comb_res_mix"].data_ptr() == identity.data_ptr()
        assert kwargs["comb_res_mix"].shape == (tokens, 4, 4)
        return residual, raw_post_gate.clone(), None, None, hidden, None, None

    monkeypatch.setattr(ops, "mega_mhc", mega_mhc, raising=False)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", ops)
    layer = object.__new__(model.AscendHYV4FlashDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer._mega_mhc_identity = identity
    pre = SimpleNamespace(layernorm_epsilon=1e-5, hc_eps=eps, magnitude=2.0)
    norm = SimpleNamespace(variance_epsilon=1e-5)

    result, gates, result_residual = layer._mega_mhc_boundary(
        hidden, residual, raw_post_gate.squeeze(-1), (), pre, norm
    )

    assert result is hidden
    assert result_residual is residual
    torch.testing.assert_close(gates, raw_post_gate.squeeze(-1) + eps, rtol=0, atol=0)
