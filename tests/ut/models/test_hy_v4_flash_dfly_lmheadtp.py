# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from test_hy_v4_flash_dfly_dp_graph import make_speculator, target_inputs
from vllm.config import CUDAGraphMode

from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode


def _lmheadtp_speculator(capacity=4):
    spec = make_speculator(capacity)
    spec.target.lm_head.parallel_mode = VocabParallelMode.FINE_GRAINED
    spec.target.lm_head.tp_size = 2
    return spec


def _record_draft_calls(spec):
    """Keep the real DFly draft loop, replacing only large model components."""
    calls = SimpleNamespace(embedding=[], head=[], execution=[])

    def embed(ids):
        calls.embedding.append(ids.shape[0])
        return F.one_hot(ids.long() % spec.hidden_size, spec.hidden_size).to(spec.dtype)

    def logits(head, hidden):
        assert head is spec.target.lm_head
        calls.head.append(hidden.shape[0])
        return hidden.float()

    def execute(count, metadata, mode):
        calls.execution.append((count, mode))
        batch = count // spec.num_query_per_req
        assert metadata["draft.0"].indices.shape[0] == batch
        spec._draft_tokens(
            spec.input_buffers.input_ids[:count].view(batch, spec.num_query_per_req),
            spec.input_buffers.positions[:count],
            spec.target_hidden_states[:batch],
            spec.active_requests[:batch],
            spec.draft_tokens[:batch],
        )

    spec.target.embed_input_ids = embed
    spec.model.forward = lambda embeddings, positions: embeddings + positions.to(spec.dtype).unsqueeze(-1)
    spec.model.mtp_fusion = lambda embedding, target_hidden: embedding + target_hidden
    spec.model.hidden_correction = lambda hidden, previous: hidden + previous
    spec.model.logits_processor = logits
    spec._run_query_model = execute
    return calls


def _propose(spec, batch, span=None, *, dummy=False, disabled=False, skip=False, profile=False):
    if batch > 0 and not (dummy or disabled or skip):
        inputs = target_inputs(spec, batch)
        input_batch = SimpleNamespace(
            num_reqs=batch,
            query_start_loc=inputs.query_start_loc,
            positions=inputs.positions,
            idx_mapping=inputs.idx_mapping,
        )
        metadata = {"target.0": SimpleNamespace(block_table=torch.ones(batch, 16, dtype=torch.int32))}
        last_hidden = inputs.last_hidden_states
        sampled, rejected, previous = inputs.num_sampled, inputs.num_rejected, inputs.last_sampled
    else:
        # No target inputs exist on an idle, disabled, or dummy replica.
        input_batch = SimpleNamespace(num_reqs=batch)
        metadata = last_hidden = sampled = rejected = previous = None
    state = None if span is None else SimpleNamespace(num_reqs=span, skip_drafts=skip)
    return spec.propose(
        input_batch,
        metadata,
        None,
        last_hidden,
        None,
        sampled,
        rejected,
        previous,
        None,
        None,
        None,
        dp_sync_state=state,
        dummy_run=dummy,
        is_profile=profile,
        num_speculative_tokens=0 if disabled else None,
    )


@pytest.mark.parametrize(
    "mode,head_size,exchange_size,dp_size,expected",
    [
        (VocabParallelMode.FINE_GRAINED, 2, None, 4, True),
        (VocabParallelMode.FINE_GRAINED, 1, None, 4, False),
        (VocabParallelMode.STANDARD, 4, None, 4, False),
        (VocabParallelMode.REPLICATED, 1, None, 4, False),
        (None, 4, None, 4, False),
        (VocabParallelMode.REPLICATED, 1, 2, 4, True),
        (VocabParallelMode.REPLICATED, 1, 1, 4, False),
        (VocabParallelMode.FINE_GRAINED, 2, None, 1, False),
    ],
)
def test_dp_vocab_sync_detects_actual_cross_dp_groups(mode, head_size, exchange_size, dp_size, expected):
    spec = _lmheadtp_speculator()
    spec.dp_size = dp_size
    spec.target.lm_head.parallel_mode = mode
    spec.target.lm_head.tp_size = head_size
    if exchange_size is not None:
        spec.target.model.embed_tokens.token_exchange_group = SimpleNamespace(world_size=exchange_size)
    assert spec._requires_dp_vocab_sync() is expected


@pytest.mark.parametrize("local_batch", [1, 3])
def test_nonuniform_replicas_use_the_same_span_for_every_draft_step(local_batch):
    spec = _lmheadtp_speculator()
    calls = _record_draft_calls(spec)
    result = _propose(spec, local_batch, span=3)
    assert result.shape == (local_batch, spec.num_speculative_steps)
    assert result.ge(0).all()
    assert calls.execution == [(18, CUDAGraphMode.NONE)]
    assert calls.head == [3] * spec.num_speculative_steps
    assert calls.embedding == [18] + [3] * spec.num_speculative_steps
    assert spec.draft_tokens[local_batch:3].eq(-1).all()
    assert not spec.active_requests[local_batch:3].any()


@pytest.mark.parametrize("case", ["empty", "dummy", "disabled"])
def test_idle_replica_participates_without_reading_target_inputs(case):
    spec = _lmheadtp_speculator()
    calls = _record_draft_calls(spec)
    batch = 0 if case == "empty" else 2
    result = _propose(spec, batch, span=3, dummy=case == "dummy", disabled=case == "disabled")
    assert result.shape == (batch, spec.num_speculative_steps)
    assert result.eq(-1).all()
    assert calls.head == [3] * spec.num_speculative_steps
    assert calls.embedding == [18] + [3] * spec.num_speculative_steps
    assert spec.draft_tokens[:3].eq(-1).all()
    assert not spec.active_requests[:3].any()
    assert spec.query_indices[0][:3].eq(-1).all()


def test_dummy_batch_ignores_runner_placeholder_request_count():
    spec = _lmheadtp_speculator()
    calls = _record_draft_calls(spec)
    result = _propose(spec, 1000, span=3, dummy=True)
    assert result.eq(-1).all()
    assert calls.execution == [(18, CUDAGraphMode.NONE)]
    assert calls.head == [3] * spec.num_speculative_steps


def test_global_skip_drafts_returns_without_running_any_vocab_collectives():
    spec = _lmheadtp_speculator()
    spec._prepare_query = Mock(side_effect=AssertionError("global skip must not prepare"))
    spec._run_query_model = Mock(side_effect=AssertionError("global skip must not run"))
    result = _propose(spec, 2, span=3, skip=True)
    assert result.shape == (2, spec.num_speculative_steps)
    assert result.eq(-1).all()
    spec._prepare_query.assert_not_called()
    spec._run_query_model.assert_not_called()


@pytest.mark.parametrize("local_batch", [0, 2])
def test_missing_sync_state_uses_common_configured_capacity(local_batch):
    spec = _lmheadtp_speculator()
    calls = _record_draft_calls(spec)
    result = _propose(spec, local_batch)
    assert result.shape == (local_batch, spec.num_speculative_steps)
    assert calls.execution == [(24, CUDAGraphMode.NONE)]
    assert calls.head == [spec.query_capacity] * spec.num_speculative_steps


@pytest.mark.parametrize("span,local_batch", [(5, 2), (1, 2), (0, 2)])
def test_global_request_span_must_cover_real_requests_and_fit_buffers(span, local_batch):
    spec = _lmheadtp_speculator()
    spec._run_query_model = Mock(side_effect=AssertionError("invalid span must not run"))
    with pytest.raises(ValueError):
        _propose(spec, local_batch, span=span)
    spec._run_query_model.assert_not_called()


def test_cross_dp_vocab_path_without_dp_agreement_keeps_capacity_eager():
    spec = _lmheadtp_speculator()
    calls = _record_draft_calls(spec)
    spec.cudagraph_manager = SimpleNamespace(
        dispatch=Mock(side_effect=AssertionError("rank-local graph dispatch is unsafe")),
        run_fullgraph=Mock(side_effect=AssertionError("rank-local graph replay is unsafe")),
    )
    _propose(spec, 1)
    assert calls.execution == [(24, CUDAGraphMode.NONE)]
    spec.cudagraph_manager.dispatch.assert_not_called()
    spec.cudagraph_manager.run_fullgraph.assert_not_called()


def test_shrinking_batch_clears_previous_real_rows_before_collectives():
    spec = _lmheadtp_speculator()
    calls = _record_draft_calls(spec)
    _propose(spec, 3, span=3)
    assert spec.active_requests[:3].all()
    result = _propose(spec, 1, span=3)
    assert result.ge(0).all()
    assert not spec.active_requests[1:3].any()
    assert spec.target_hidden_states[1:3].eq(0).all()
    assert spec.query_indices[0][1:3].eq(-1).all()
    assert spec.draft_tokens[1:3].eq(-1).all()
    assert calls.head == [3] * (2 * spec.num_speculative_steps)


def test_profile_runs_common_embedding_span_without_using_kv_or_head():
    spec = _lmheadtp_speculator()
    observed = []
    spec.vllm_config.model_config.uses_mrope = False
    spec.target.embed_input_ids = lambda ids: (
        observed.append(("embedding", ids.shape[0])) or torch.zeros(ids.numel(), spec.hidden_size)
    )
    spec.model.forward = lambda embeddings, positions: observed.append(("model", embeddings.shape[0]))
    spec._query_attention_state = Mock(side_effect=AssertionError("profile has no KV cache"))
    result = _propose(spec, 1000, span=3, dummy=True, profile=True)
    assert result.eq(-1).all()
    assert observed == [("embedding", 18), ("model", 18)]
    spec._query_attention_state.assert_not_called()


@pytest.mark.parametrize("local_batch,disabled", [(0, False), (2, True)])
def test_standard_tp_head_keeps_independent_dp_early_returns(local_batch, disabled):
    spec = _lmheadtp_speculator()
    spec.target.lm_head.parallel_mode = VocabParallelMode.STANDARD
    spec.target.lm_head.tp_size = 4
    spec._run_query_model = Mock(side_effect=AssertionError("local skip needs no collectives"))
    result = _propose(spec, local_batch, span=3, disabled=disabled)
    assert result.shape == (local_batch, spec.num_speculative_steps)
    assert result.eq(-1).all()
    spec._run_query_model.assert_not_called()


def test_eager_and_graph_execution_use_full_logits_and_preserve_tokens(monkeypatch):
    from contextlib import nullcontext

    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_ascend.worker.v2.spec_decode.dfly import speculator as module

    spec = _lmheadtp_speculator()
    calls = _record_draft_calls(spec)
    spec._run_query_model = module.FlashDFlySpeculator._run_query_model.__get__(spec)
    monkeypatch.setattr(module, "set_forward_context", lambda *args, **kwargs: nullcontext())
    spec._prepare_query_reference(target_inputs(spec, 2), 2, 4)
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 24, 4)
    target = {"target.0": SimpleNamespace(block_table=torch.ones(2, 16, dtype=torch.int32))}
    metadata = spec._query_attention_state(desc, 2, target)
    spec._run_query_model(24, metadata, CUDAGraphMode.NONE)
    expected = spec.draft_tokens.clone()
    spec._run_query_model(24, metadata, CUDAGraphMode.FULL)
    torch.testing.assert_close(spec.draft_tokens, expected, rtol=0, atol=0)
    assert calls.head == [4] * (2 * spec.num_speculative_steps)
    assert all(layer.self_attn.context is None for layer in spec.model.layers)
