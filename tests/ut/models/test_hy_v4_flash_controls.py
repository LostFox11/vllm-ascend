# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from vllm_ascend.models.hy_v4_flash import config as flash_config
from vllm_ascend.target_prep_masks import _enabled, mask_write_host_scope


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("graph_manager", [False, True])
def test_mask_fusion_is_scoped_to_hy4_decode(enabled, graph_manager):
    runner = SimpleNamespace(model_state=SimpleNamespace(_decode_optimizations=enabled))
    owner = SimpleNamespace(model_runner=runner) if graph_manager else runner

    @mask_write_host_scope
    def call(owner):
        assert _enabled() is enabled
        assert not _enabled(capturing=True)

    assert not _enabled()
    call(owner)
    assert not _enabled()


def test_mask_scope_restores_after_failure_and_excludes_other_models():
    @mask_write_host_scope
    def unrelated(owner):
        assert not _enabled()

    @mask_write_host_scope
    def call(owner):
        assert _enabled()
        unrelated(SimpleNamespace(model_state=object()))
        assert _enabled()
        raise RuntimeError("scope failure")

    owner = SimpleNamespace(model_state=SimpleNamespace(_decode_optimizations=True))
    with pytest.raises(RuntimeError, match="scope failure"):
        call(owner)
    assert not _enabled()


@pytest.mark.parametrize("role", [None, "kv_producer", "kv_consumer", "kv_both"])
@pytest.mark.parametrize("ascend_950", [True, False])
def test_decode_policy_distinguishes_mixed_service_from_kv_consumer(monkeypatch, role, ascend_950):
    config = SimpleNamespace(kv_transfer_config=None if role is None else SimpleNamespace(kv_role=role))
    monkeypatch.setattr(flash_config, "is_950", lambda: ascend_950)
    assert flash_config.is_decode_consumer(config) == (role == "kv_consumer")
    assert flash_config.uses_decode_fusions(config) == (ascend_950 and role != "kv_producer")


def test_dfly_resolves_target_layers_before_building_independent_draft_config():
    sparse = flash_config.SPARSE_ATTENTION
    rope = {"rope_theta": 10000}
    text = SimpleNamespace(
        num_hidden_layers=4,
        layer_types=["sliding_attention", sparse, sparse, sparse],
        index_topk=16,
        vocab_size=64,
        hidden_size=128,
        rope_for_layer=lambda i: rope,
    )
    root = SimpleNamespace(
        dfly_num_hidden_layers=2, dfly_target_index_layer=1, dfly_target_kv_layers=[2, 3], dfly_mask_token_id=63
    )
    target = SimpleNamespace(hf_config=root, hf_text_config=text)
    draft = flash_config._draft_text_config(target, 2)
    assert draft.target_index_layer == [1, 1]
    assert draft.target_kv_layers == [2, 3]
    assert draft.layer_types == [sparse, sparse] and text.num_hidden_layers == 4
    draft.rope_parameters[sparse]["rope_theta"] = 1
    assert rope["rope_theta"] == 10000
    root.dfly_target_kv_layers = [2, 2]
    with pytest.raises(ValueError, match="distinct target KV layers"):
        flash_config._draft_text_config(target, 2)
