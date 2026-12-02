# SPDX-License-Identifier: Apache-2.0
"""Metadata-only rejection checks: no Triton launch or device allocation."""

from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.ops.triton.spec_decode import prepare_dfly_inputs as ops


def query_inputs():
    batch, width, hidden = 1, 6, 19
    buffers = NS(
        input_ids=torch.full((width,), -7, dtype=torch.int32),
        positions=torch.full((width,), -7, dtype=torch.int64),
        is_padding=torch.zeros(width, dtype=torch.bool),
        query_start_loc=torch.full((2,), -7, dtype=torch.int32),
        seq_lens=torch.full((1,), -7, dtype=torch.int32),
    )
    spec = NS(
        device=torch.device("cpu"),
        num_query_per_req=width,
        max_model_len=256,
        model=NS(config=NS(mask_token_id=99)),
        input_buffers=buffers,
        target_hidden_states=torch.full((batch, hidden), -7.0),
        active_requests=torch.zeros(batch, dtype=torch.bool),
        source_rows=torch.full((batch,), -7, dtype=torch.int64),
        anchors=torch.full((batch,), -7, dtype=torch.int64),
        mrope_positions=None,
    )
    inputs = NS(
        query_start_loc=torch.tensor([0, width], dtype=torch.int32),
        positions=torch.arange(width),
        idx_mapping=torch.zeros(batch, dtype=torch.int64),
        num_sampled=torch.ones(batch, dtype=torch.int32),
        num_rejected=torch.zeros(batch, dtype=torch.int32),
        last_sampled=torch.ones(batch, 2, dtype=torch.int64),
        last_hidden_states=torch.ones(width, hidden),
    )
    return spec, inputs


@pytest.mark.parametrize(
    "case",
    [
        "dtype",
        "hidden_shape",
        "capacity",
        "bounds",
        "source_device",
        "hidden_device",
        "mapping_capacity",
        "mrope_dtype",
    ],
)
def test_query_rejection_preserves_all_outputs_and_does_not_launch(monkeypatch, case):
    spec, inputs = query_inputs()
    if case == "dtype":
        inputs.num_sampled = inputs.num_sampled.float()
    elif case == "hidden_shape":
        inputs.last_hidden_states = inputs.last_hidden_states[:, :-1]
    elif case == "capacity":
        spec.input_buffers.input_ids = spec.input_buffers.input_ids[:-1]
    elif case == "bounds":
        spec.num_query_per_req = 0
    elif case == "source_device":
        spec.device = torch.device("meta")
    elif case == "hidden_device":
        # CPU IDs and meta hidden-state pointers must never share one launch.
        spec.target_hidden_states = spec.target_hidden_states.to("meta")
        inputs.last_hidden_states = inputs.last_hidden_states.to("meta")
        inputs.last_sampled = inputs.last_sampled.to("meta")
    elif case == "mapping_capacity":
        inputs.idx_mapping = inputs.idx_mapping[:0]
    elif case == "mrope_dtype":
        spec.mrope_positions = torch.zeros(3, 6, dtype=torch.int64)
        spec.model_state = NS(rope_state=NS(prefill_delta=NS(gpu=torch.zeros(1))))
    outputs = [
        *vars(spec.input_buffers).values(),
        spec.target_hidden_states,
        spec.active_requests,
        spec.source_rows,
        spec.anchors,
    ]
    copies = [t.clone() for t in outputs]
    launch = MagicMock()
    monkeypatch.setattr(ops, "HAS_TRITON", True)
    monkeypatch.setattr(ops, "_supported_device", lambda device: True)
    monkeypatch.setattr(ops, "_prepare_query_kernel", launch)
    assert not ops.try_prepare_query(spec, inputs, 1, 1)
    launch.__getitem__.assert_not_called()
    for actual, expected in zip(outputs, copies):
        if actual.device.type == "meta":
            assert (actual.device, actual.dtype, actual.shape) == (expected.device, expected.dtype, expected.shape)
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "case", ["indices_dtype", "vector_capacity", "batch", "window", "table_dtype", "table_columns"]
)
def test_c8_rejection_preserves_outputs(monkeypatch, case):
    snapshot = torch.ones(1, 4, dtype=torch.int64)
    current = torch.ones(1, 12, dtype=torch.int32)
    table = torch.full((3, 12), -7, dtype=torch.int32)
    indices = torch.full((3, 6, 12), -7, dtype=torch.int64)
    active = torch.tensor([True, False, False])
    sources, anchors = torch.zeros(3, dtype=torch.int64), torch.ones(3, dtype=torch.int64)
    batch, window = 3, 2
    if case == "indices_dtype":
        indices = indices.float()
    elif case == "vector_capacity":
        active = active[:2]
    elif case == "batch":
        batch = 4
    elif case == "window":
        window = -1
    elif case == "table_dtype":
        table = table.long()
    elif case == "table_columns":
        current = current[:, :-1]
    before = indices.clone(), table.clone()
    launch = MagicMock()
    monkeypatch.setattr(ops, "HAS_TRITON", True)
    monkeypatch.setattr(ops, "_supported_device", lambda device: True)
    monkeypatch.setattr(ops, "_prepare_c8_metadata_kernel", launch)
    assert not ops.try_prepare_c8_metadata(
        snapshot, current, table, indices, active, sources, anchors, 1, batch, window
    )
    launch.__getitem__.assert_not_called()
    torch.testing.assert_close(indices, before[0], rtol=0, atol=0)
    torch.testing.assert_close(table, before[1], rtol=0, atol=0)
