# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

if find_spec("vllm_ascend.models.hy_v4_flash.engram") is None:
    pytest.skip("requires the minimal target PR #25711", allow_module_level=True)

import torch

from vllm_ascend.models.hy_v4_flash import ihc


def test_ihc_tail_cpu_preserves_fallback():
    pre = object.__new__(ihc.FlashHCPreLayer)
    pre.fuse_decode_tail = True
    assert not pre._can_fuse_decode_tail(torch.empty(6, 4, 3072, dtype=torch.bfloat16))


@pytest.mark.parametrize("case", ["eligible", "prefill", "imprecise", "padding", "strided", "fp32"])
def test_ihc_tail_checks_live_batch_without_revalidating_owned_parameters(monkeypatch, case):
    class NpuTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("npu:0")

    pre = object.__new__(ihc.FlashHCPreLayer)
    pre.fuse_decode_tail, pre.sequence_parallel_input, pre.hc_mult = True, False, 4
    x = torch.empty(
        6, 4, 6144 if case == "strided" else 3072, dtype=torch.float32 if case == "fp32" else torch.bfloat16
    ).as_subclass(NpuTensor)
    if case == "strided":
        x = x[:, :, ::2]
    batch = SimpleNamespace(
        prefill_reqs=(case == "prefill",),
        precise_decode_reqs=(case != "imprecise",),
        query_start_loc=(0, 5 if case == "padding" else 6),
    )
    monkeypatch.setattr(ihc, "HAS_TRITON", True)
    monkeypatch.setattr(ihc, "is_950", lambda: True)
    monkeypatch.setattr(ihc, "get_flash_attention_metadata", lambda _: batch)
    assert pre._can_fuse_decode_tail(x) == (case == "eligible")


def test_ihc_decode_configuration_is_automatic(monkeypatch):
    wrapper = object.__new__(ihc.FlashHCLayer)
    wrapper.enable_ihc = True
    wrapper.hc_pre = SimpleNamespace()
    monkeypatch.setattr(ihc, "is_950", lambda: False)
    wrapper.configure_decode_post()
    assert wrapper.hc_pre.fuse_decode_tail is True


def test_ihc_rms_uses_global_query_boundaries_on_sequence_shards(monkeypatch):
    metadata = SimpleNamespace(query_start_loc=(0, 7, 11), precise_decode_reqs=(False, True))
    monkeypatch.setattr(ihc, "get_flash_attention_metadata", lambda layer_name=None: metadata)
    rows = torch.arange(16 * 33, dtype=torch.float32).view(16, 33) / 7
    eps = 1e-5
    means = [rows[:7].square().mean(-1, keepdim=True)]
    means.extend(row.square().mean(-1, keepdim=True) for row in rows[7:11].split(1))
    means.append(rows[11:].square().mean(-1, keepdim=True))
    expected = (torch.cat(means) + eps).rsqrt()
    shards = [ihc._inverse_rms(shard, eps, rank * 2) for rank, shard in enumerate(rows.split(2))]
    torch.testing.assert_close(torch.cat(shards), expected, rtol=0, atol=0)
