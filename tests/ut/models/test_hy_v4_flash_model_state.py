# SPDX-License-Identifier: Apache-2.0
"""Model-state inherited runtime policy."""

from importlib.util import find_spec
from types import SimpleNamespace

import pytest

if find_spec("vllm_ascend.models.hy_v4_flash.engram") is None:
    pytest.skip("requires the minimal target PR #25711", allow_module_level=True)


def test_prefill_rope_effective_lengths_reuse_upstream_positions(monkeypatch):
    from vllm_ascend.models.hy_v4_flash.model_state import Hy4PrefillRopeState

    class FakeUva:
        def __init__(self, count, dtype):
            self.np = [0] * count
            self.gpu = SimpleNamespace()
            self.copied = 0

        def copy_to_uva(self):
            self.copied += 1

    monkeypatch.setattr("vllm.v1.worker.gpu.buffer_utils.UvaBackedTensor", FakeUva)

    class Base:
        max_num_reqs = 4

        def __init__(self):
            self.prefill_delta = SimpleNamespace(np=[0] * 4)
            self.prepared = []
            self.init_calls = []

        def init_prefill_positions(self, req_idx, model, prefill_token_ids, mm_features, position_delta=None):
            self.init_calls.append((req_idx, len(prefill_token_ids), position_delta))

        def prepare_positions(self, idx_mapping, query_start_loc, prefill_lens, input_positions):
            self.prepared.append(prefill_lens)

        def apply_staged_writes(self):
            pass

    base = Base()
    state = Hy4PrefillRopeState(base)
    state.init_prefill_positions(1, None, [10, 11, 12], [], None)
    assert state.prefill_linear.np[1] == 1
    assert state.prefill_lens_effective.np[1] == 0
    assert base.init_calls == []
    state.init_prefill_positions(2, None, [1, 2, 3, 4], [object()], None)
    assert state.prefill_linear.np[2] == 0
    assert state.prefill_lens_effective.np[2] == 4
    assert base.init_calls == [(2, 4, None)]
    state.apply_staged_writes()
    assert state.prefill_lens_effective.copied == 1
    effective = state.prefill_lens_effective.gpu
    state.prepare_positions("idx", "starts", "ignored", "positions")
    assert base.prepared == [effective]
