# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from test_hy_v4_flash_dfly_dp_graph import make_speculator
from test_hy_v4_flash_dfly_lmheadtp import _lmheadtp_speculator, _propose, _record_draft_calls
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode
from vllm_ascend.worker.v2.spec_decode.dfly import aclgraph


def _install_graph(spec, sizes=(1, 2, 4)):
    """Keep captured metadata views so replay reads later in-place updates."""
    state = SimpleNamespace(dispatches=[], replays=[])
    metadata = {
        size: spec._query_attention_state(
            BatchExecutionDescriptor(CUDAGraphMode.FULL, size * spec.num_query_per_req, size), 0, None
        )
        for size in sizes
    }

    def dispatch(batch, count, width, loras):
        state.dispatches.append((batch, count, width, loras))
        bucket = next((size for size in sizes if size >= batch), None)
        if bucket is None:
            return BatchExecutionDescriptor(CUDAGraphMode.NONE, count, batch)
        return BatchExecutionDescriptor(CUDAGraphMode.FULL, bucket * width, bucket)

    def replay(desc):
        state.replays.append(desc)
        spec._run_query_model(desc.num_tokens, metadata[desc.num_reqs], CUDAGraphMode.FULL)

    spec.cudagraph_manager = SimpleNamespace(dispatch=dispatch, run_fullgraph=replay)
    return state


@pytest.mark.parametrize("case", ["lmhead", "embedding", "both"])
def test_supported_fine_grained_vocab_groups_can_capture(case, monkeypatch):
    spec = make_speculator(4)
    if case in ("lmhead", "both"):
        spec.target.lm_head.parallel_mode = VocabParallelMode.FINE_GRAINED
        spec.target.lm_head.tp_size = 2
    if case in ("embedding", "both"):
        embedding = spec.target.model.embed_tokens
        embedding.parallel_mode = VocabParallelMode.FINE_GRAINED
        embedding.tp_size = 2
        embedding.token_exchange_group = SimpleNamespace(world_size=2)
    assert aclgraph.DFlyAclGraphManager.dp_graph_supported(spec)
    monkeypatch.setattr(aclgraph.CudaGraphManager, "__init__", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.npu, "graph_pool_handle", lambda: "private-pool")
    spec.init_cudagraph_manager(CUDAGraphMode.FULL_DECODE_ONLY)
    assert isinstance(spec.cudagraph_manager, aclgraph.DFlyAclGraphManager)
    assert spec.cudagraph_manager.speculator is spec


def test_create_filters_buckets_to_the_draft_query_capacity(monkeypatch):
    spec = _lmheadtp_speculator()
    spec.vllm_config.compilation_config.decode_cudagraph_capture_request_sizes = [0, 4, 2, 2, 9, -1]
    observed = []

    def initialize(self, config, device, mode, query_lens, *, decode_request_sizes, speculator):
        observed.append((config, device, mode, query_lens, decode_request_sizes, speculator))

    monkeypatch.setattr(aclgraph.DFlyAclGraphManager, "__init__", initialize)
    manager = aclgraph.DFlyAclGraphManager.create(spec, CUDAGraphMode.FULL_DECODE_ONLY)
    assert isinstance(manager, aclgraph.DFlyAclGraphManager)
    assert observed == [(spec._draft_vllm_config, spec.device, CUDAGraphMode.FULL_DECODE_ONLY, {6: 4}, [2, 4], spec)]


def test_manager_owns_a_private_pool_and_preserves_the_draft_config(monkeypatch):
    spec = _lmheadtp_speculator()
    initialize = Mock(return_value=None)
    monkeypatch.setattr(aclgraph.CudaGraphManager, "__init__", initialize)
    monkeypatch.setattr(torch.npu, "graph_pool_handle", lambda: "draft-private-pool")
    manager = aclgraph.DFlyAclGraphManager(
        spec._draft_vllm_config,
        spec.device,
        CUDAGraphMode.FULL_DECODE_ONLY,
        {6: 4},
        decode_request_sizes=[1, 2, 4],
        speculator=spec,
    )
    assert manager.speculator is spec
    assert manager.pool == "draft-private-pool"
    assert initialize.call_args.args[:4] == (
        spec._draft_vllm_config,
        spec.device,
        CUDAGraphMode.FULL_DECODE_ONLY,
        {6: 4},
    )
    assert initialize.call_args.kwargs["decode_request_sizes"] == [1, 2, 4]


@pytest.mark.parametrize("local_batch", [1, 3])
def test_global_request_bound_selects_the_same_graph_bucket(local_batch):
    spec = _lmheadtp_speculator()
    calls = _record_draft_calls(spec)
    graph = _install_graph(spec)
    result = _propose(spec, local_batch, span=3)
    assert graph.dispatches == [(3, 18, 6, 0)]
    assert [desc.num_reqs for desc in graph.replays] == [4]
    assert calls.execution == [(24, CUDAGraphMode.FULL)]
    assert calls.head == [4] * spec.num_speculative_steps
    assert result.shape == (local_batch, spec.num_speculative_steps)
    assert result.ge(0).all()
    assert spec.draft_tokens[local_batch:4].eq(-1).all()


@pytest.mark.parametrize("case", ["empty", "dummy", "disabled"])
def test_idle_replica_replays_the_common_bucket_with_inactive_rows(case):
    spec = _lmheadtp_speculator()
    calls = _record_draft_calls(spec)
    graph = _install_graph(spec)
    batch = 0 if case == "empty" else 2
    result = _propose(spec, batch, span=3, dummy=case == "dummy", disabled=case == "disabled")
    assert graph.dispatches == [(3, 18, 6, 0)]
    assert [desc.num_reqs for desc in graph.replays] == [4]
    assert calls.head == [4] * spec.num_speculative_steps
    assert result.shape == (batch, spec.num_speculative_steps)
    assert result.eq(-1).all()
    assert not spec.active_requests[:4].any()
    assert spec.query_indices[0][:4].eq(-1).all()


def test_global_skip_bypasses_graph_dispatch_and_replay():
    spec = _lmheadtp_speculator()
    graph = _install_graph(spec)
    spec._prepare_query = Mock(side_effect=AssertionError("global skip must not prepare"))
    result = _propose(spec, 2, span=3, skip=True)
    assert result.eq(-1).all()
    assert graph.dispatches == graph.replays == []
    spec._prepare_query.assert_not_called()


def test_no_compatible_graph_keeps_the_shared_span_for_eager_execution():
    spec = _lmheadtp_speculator()
    calls = _record_draft_calls(spec)
    graph = _install_graph(spec, sizes=(1, 2))
    result = _propose(spec, 1, span=3)
    assert result.ge(0).all()
    assert graph.dispatches == [(3, 18, 6, 0)]
    assert not graph.replays
    assert calls.execution == [(18, CUDAGraphMode.NONE)]
    assert calls.head == [3] * spec.num_speculative_steps


def test_bucket_changes_refresh_inputs_and_clear_padding_in_captured_views():
    spec = _lmheadtp_speculator()
    _record_draft_calls(spec)
    graph = _install_graph(spec)
    _propose(spec, 3, span=3)
    assert spec.active_requests[:3].all()
    assert spec.query_indices[0][:3].ge(0).any()
    _propose(spec, 1, span=3)
    assert not spec.active_requests[1:4].any()
    assert spec.query_indices[0][1:4].eq(-1).all()
    assert spec.query_block_tables[0][1:4].eq(0).all()
    _propose(spec, 1, span=1)
    assert [desc.num_reqs for desc in graph.replays] == [4, 4, 1]
    assert graph.dispatches == [(3, 18, 6, 0), (3, 18, 6, 0), (1, 6, 6, 0)]


def test_speculator_capture_delegates_to_the_method_graph_manager():
    spec = _lmheadtp_speculator()
    manager = SimpleNamespace(capture=Mock())
    spec.cudagraph_manager = manager
    spec.capture()
    manager.capture.assert_called_once_with()


def _capture_manager(spec):
    manager = object.__new__(aclgraph.DFlyAclGraphManager)
    manager.speculator = spec
    manager.device = spec.device
    manager.needs_capture = lambda: True
    return manager


def test_capture_uses_the_current_manager_stream_instead_of_a_cached_stream(monkeypatch):
    manager = _capture_manager(_lmheadtp_speculator())
    stream = object()
    manager.capture_stream = stream
    base = Mock(side_effect=AssertionError("the cached stream must not override this capture stream"))
    monkeypatch.setattr(aclgraph.CudaGraphManager, "_capture_stream", base)
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 24, 4)
    assert manager._capture_stream(desc) is stream
    base.assert_not_called()


@pytest.mark.parametrize("ubatches,capture_stream", [(1, None), (2, object())])
def test_capture_stream_falls_back_for_uninitialized_or_microbatched_capture(monkeypatch, ubatches, capture_stream):
    manager = _capture_manager(_lmheadtp_speculator())
    manager.capture_stream = capture_stream
    fallback = object()
    observed = []

    def base(self, desc):
        observed.append((self, desc))
        return fallback

    monkeypatch.setattr(aclgraph.CudaGraphManager, "_capture_stream", base)
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 24, 4, num_ubatches=ubatches)
    assert manager._capture_stream(desc) is fallback
    assert observed == [(manager, desc)]


@pytest.mark.parametrize("fail", [False, True])
def test_extra_vocab_groups_use_npu_stream_without_cuda_capture_context(monkeypatch, fail):
    spec = _lmheadtp_speculator()
    manager = _capture_manager(spec)
    stream = object()
    groups = [SimpleNamespace(graph_capture=Mock(side_effect=AssertionError("CUDA capture must not run")))]
    manager._extra_capture_groups = lambda: groups
    active = []

    @contextmanager
    def scope(name):
        active.append(name)
        try:
            yield
        finally:
            active.remove(name)

    monkeypatch.setattr(torch.npu, "Stream", lambda **kwargs: stream)
    monkeypatch.setattr(aclgraph, "communicator_switch", lambda: scope("communicator"))
    monkeypatch.setattr(aclgraph, "model_capture_wrapper", lambda *args: scope("model"))

    def capture(self, factory, **kwargs):
        assert active == ["communicator", "model"]
        assert kwargs["stream"] is stream
        if fail:
            raise RuntimeError("capture failed")

    monkeypatch.setattr(aclgraph.CudaGraphManager, "capture", capture)
    if fail:
        with pytest.raises(RuntimeError, match="capture failed"):
            manager.capture()
    else:
        manager.capture()
    assert not active
    groups[0].graph_capture.assert_not_called()


def test_local_capture_does_not_create_an_extra_stream(monkeypatch):
    spec = make_speculator()
    manager = _capture_manager(spec)
    manager._extra_capture_groups = lambda: []
    monkeypatch.setattr(aclgraph, "communicator_switch", lambda: nullcontext())
    monkeypatch.setattr(aclgraph, "model_capture_wrapper", lambda *args: nullcontext())
    monkeypatch.setattr(torch.npu, "Stream", Mock(side_effect=AssertionError("local graph needs no extra stream")))
    capture = Mock()
    monkeypatch.setattr(aclgraph.CudaGraphManager, "capture", capture)
    manager.capture()
    assert "stream" not in capture.call_args.kwargs


def test_extra_capture_groups_are_unique_and_exclude_default_groups(monkeypatch):
    spec = _lmheadtp_speculator()
    manager = _capture_manager(spec)
    default = SimpleNamespace(world_size=4)
    extra = SimpleNamespace(world_size=2)
    spec.target.model.embed_tokens.token_exchange_group = extra
    monkeypatch.setattr(aclgraph, "get_tp_group", lambda: default)
    monkeypatch.setattr(aclgraph, "get_pp_group", lambda: default)
    monkeypatch.setattr(aclgraph, "get_dp_group", lambda: default)
    monkeypatch.setattr(aclgraph, "get_lmhead_tp_group", lambda: extra)
    assert manager._extra_capture_groups() == [extra]
    spec.target.model.embed_tokens.token_exchange_group = default
    monkeypatch.setattr(aclgraph, "get_lmhead_tp_group", lambda: default)
    assert manager._extra_capture_groups() == []


def test_idle_metadata_reuses_empty_prefix_and_refreshes_after_real_work():
    spec = make_speculator(6)
    width = spec.num_query_per_req

    def metadata(batch, real):
        target = (
            {"target.0": SimpleNamespace(block_table=torch.full((real, 16), 7, dtype=torch.int32))} if real else None
        )
        return spec._query_attention_state(
            BatchExecutionDescriptor(CUDAGraphMode.FULL, batch * width, batch), real, target
        )["draft.0"]

    metadata(6, 6)
    cleared = metadata(4, 0)
    assert cleared.indices.eq(-1).all() and cleared.block_table.eq(0).all()
    assert spec.query_block_tables[0][4:].eq(7).all()
    versions = (spec.query_indices[0]._version, spec.query_block_tables[0]._version)
    metadata(4, 0)
    metadata(1, 0)
    assert versions == (spec.query_indices[0]._version, spec.query_block_tables[0]._version)
    expanded = metadata(6, 0)
    assert expanded.indices.eq(-1).all() and expanded.block_table.eq(0).all()
    metadata(1, 1)
    refreshed = metadata(6, 0)
    assert refreshed.indices.eq(-1).all() and refreshed.block_table.eq(0).all()


def test_graph_warmup_and_capture_share_the_model_execution_path(monkeypatch):
    spec = _lmheadtp_speculator()
    manager = _capture_manager(spec)
    manager._extra_capture_groups = lambda: []
    spec._run_query_model = Mock()
    monkeypatch.setattr(aclgraph, "communicator_switch", lambda: nullcontext())
    monkeypatch.setattr(aclgraph, "model_capture_wrapper", lambda *args: nullcontext())
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 24, 4)

    def capture(self, factory, **kwargs):
        factory(desc, True)(CUDAGraphMode.NONE)
        assert spec._run_query_model.call_args.args[::2] == (24, CUDAGraphMode.NONE)
        assert spec._run_query_model.call_args.kwargs == {}
        factory(desc, False)(CUDAGraphMode.FULL)
        assert spec._run_query_model.call_args.kwargs == {}

    monkeypatch.setattr(aclgraph.CudaGraphManager, "capture", capture)
    manager.capture()
