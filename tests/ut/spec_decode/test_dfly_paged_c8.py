# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local packed DFly uses the normal target cache pool."""

from types import SimpleNamespace

import pytest

from vllm_ascend.platform import NPUPlatform
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.spec_decode.dfly import attention_metadata


@pytest.mark.parametrize("mode", ["local", "pd", "hisparse", "kvpp", "noncompact"])
def test_shared_kv_requires_local_packed_cache(monkeypatch, mode):
    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype="fp8",
            get_resolved_kv_cache_layout=lambda: SimpleNamespace(
                is_layer_compact=True, is_block_compact=mode != "noncompact"
            ),
        ),
        attention_config=SimpleNamespace(hisparse_config=object() if mode == "hisparse" else None),
        kv_transfer_config=object() if mode == "pd" else None,
    )
    monkeypatch.setattr(attention_metadata, "is_950", lambda: True)
    monkeypatch.setattr(
        attention_metadata.KVPPConfig,
        "from_vllm_config",
        lambda _: SimpleNamespace(size=2 if mode == "kvpp" else 1),
    )
    assert attention_metadata.can_share_target_kv(config, SimpleNamespace(type="npu")) == (mode == "local")


@pytest.mark.skipif(vllm_version_is("0.34.0"), reason="HY4 DFly config requires paired vLLM main")
def test_dfly_uses_target_cache_builder():
    from vllm_ascend.models.hy_v4_flash.dfly_config import AscendFlashDFlyConfig

    config = SimpleNamespace(speculative_config=SimpleNamespace(speculator_config=AscendFlashDFlyConfig))
    assert NPUPlatform.get_kv_cache_config_builder_cls(config) == (
        "vllm_ascend.core.kv_cache_config_builder.AscendKVCacheConfigBuilder"
    )
