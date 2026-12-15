# SPDX-License-Identifier: Apache-2.0

from importlib.util import find_spec
from types import SimpleNamespace

import pytest

if find_spec("vllm_ascend.models.hy_v4_flash.engram") is None:
    pytest.skip("requires the minimal target PR #25711", allow_module_level=True)

import torch

from vllm_ascend.models.hy_v4_flash import vocab as hy4_vocab
from vllm_ascend.ops import vocab_parallel_embedding as embedding_ops


@pytest.mark.parametrize(
    ("model_type", "enforce_eager", "role", "expected"),
    [
        ("hy_v4_flash", True, "kv_producer", True),
        ("hy_v4_flash", False, "kv_producer", False),
        ("hy_v4_flash", True, "kv_consumer", False),
        ("other", True, "kv_producer", False),
    ],
)
def test_hy4_prefill_vocab_lookup_reserves_padding_row_up_front(monkeypatch, model_type, enforce_eager, role, expected):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            enforce_eager=enforce_eager,
            hf_text_config=SimpleNamespace(model_type=model_type),
        ),
        kv_transfer_config=SimpleNamespace(kv_role=role),
    )
    monkeypatch.setattr(hy4_vocab, "HAS_TRITON", True)
    monkeypatch.setattr(hy4_vocab, "is_950", lambda: True)
    monkeypatch.setattr(embedding_ops, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=2))
    monkeypatch.setattr(embedding_ops, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(embedding_ops, "get_current_vllm_config", lambda: config)

    layer = embedding_ops.AscendVocabParallelEmbedding(16, 4, padding_size=4, prefix="")
    rows = layer.num_embeddings_per_partition
    assert layer._prefill_lookup_padding_row is expected
    assert layer.weight.shape == (rows, 4)
    assert layer.weight.input_dim == 1 and layer.weight.output_dim == 0
    assert layer.weight.weight_loader.__self__ is layer
    expected_bytes = (rows + int(expected)) * 4 * layer.weight.element_size()
    assert layer.weight.untyped_storage().nbytes() == expected_bytes

    full_weight = torch.arange(16 * 4, dtype=layer.weight.dtype).reshape(16, 4)
    layer.weight_loader(layer.weight, full_weight)
    if expected:
        view = layer.weight.as_strided((rows + 1, 4), (4, 1))
        assert torch.count_nonzero(view[rows]) == 0
