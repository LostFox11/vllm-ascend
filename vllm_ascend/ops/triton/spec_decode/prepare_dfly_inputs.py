# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused query and sparse-attention metadata preparation for DFly."""

from types import SimpleNamespace

from vllm.triton_utils import HAS_TRITON, tl, triton

# Preserve the baseline launch geometry: metadata uses bounded 256-element
# tiles, and the model's 3072 hidden columns are copied in three 1024 tiles.
PREPARE_BLOCK = 256
HIDDEN_BLOCK = 1024


def _supported_device(device):
    return device.type == "npu"


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "padded_batch",
        "hidden_in_stride",
        "hidden_out_stride",
        "previous_stride",
        "mrope_stride",
        "mask_token_id",
        "max_model_len",
    ]
)
def _prepare_query_kernel(
    ids_ptr,
    positions_ptr,
    padding_ptr,
    starts_ptr,
    lengths_ptr,
    hidden_out_ptr,
    active_out_ptr,
    sources_ptr,
    anchors_ptr,
    mrope_ptr,
    target_starts_ptr,
    target_positions_ptr,
    mapping_ptr,
    sampled_ptr,
    rejected_ptr,
    previous_ptr,
    hidden_in_ptr,
    delta_ptr,
    num_reqs,
    padded_batch,
    WIDTH: tl.constexpr,
    QUERY_BLOCK: tl.constexpr,
    HIDDEN: tl.constexpr,
    hidden_in_stride,
    hidden_out_stride,
    previous_stride,
    MROPE_DIMS: tl.constexpr,
    mrope_stride,
    mask_token_id,
    max_model_len,
    HIDDEN_BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    real = req < num_reqs
    state = tl.load(mapping_ptr + req, real, 0).to(tl.int64)
    end = tl.load(target_starts_ptr + req + 1, real, 0)
    reject = tl.load(rejected_ptr + req, real, 0)
    source = tl.where(real, end - reject - 1, 0).to(tl.int64)
    anchor = tl.load(target_positions_ptr + source, real, -1).to(tl.int64) + 1
    count = tl.load(sampled_ptr + req, real, 0)
    active = real & (count > 0) & (anchor + WIDTH <= max_model_len)
    bonus = tl.load(previous_ptr + state * previous_stride, active, 0)
    offsets = tl.arange(0, QUERY_BLOCK)
    valid = offsets < WIDTH
    slot = req * WIDTH + offsets
    query = tl.where(active, anchor + offsets, offsets)
    tl.store(ids_ptr + slot, tl.where(offsets == 0, bonus, mask_token_id), valid)
    tl.store(positions_ptr + slot, query, valid)
    tl.store(padding_ptr + slot, ~active, valid)
    tl.store(starts_ptr + req, req * WIDTH)
    if req == padded_batch - 1:
        tl.store(starts_ptr + padded_batch, padded_batch * WIDTH)
    tl.store(lengths_ptr + req, tl.where(active, anchor, 0) + WIDTH)
    tl.store(active_out_ptr + req, active)
    tl.store(sources_ptr + req, source)
    tl.store(anchors_ptr + req, anchor)
    if MROPE_DIMS:
        shift = tl.load(delta_ptr + state, real, 0).to(tl.int64)
        rope = tl.where(active, query + shift, 0)
        for dim in tl.static_range(MROPE_DIMS):
            tl.store(mrope_ptr + dim * mrope_stride + slot, rope, valid)
    for first in range(0, HIDDEN, HIDDEN_BLOCK):
        col = first + tl.arange(0, HIDDEN_BLOCK)
        value = tl.load(hidden_in_ptr + source * hidden_in_stride + col, real & (col < HIDDEN), 0)
        tl.store(hidden_out_ptr + req * hidden_out_stride + col, value, col < HIDDEN)


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "snapshot_stride",
        "snapshot_col_stride",
        "table_in_stride",
        "table_in_col_stride",
        "table_out_stride",
    ]
)
def _prepare_c8_metadata_kernel(
    output_ptr,
    table_out_ptr,
    snapshot_ptr,
    table_in_ptr,
    active_ptr,
    sources_ptr,
    anchors_ptr,
    num_reqs,
    WIDTH: tl.constexpr,
    TOPK: tl.constexpr,
    WINDOW: tl.constexpr,
    snapshot_stride,
    snapshot_col_stride,
    table_in_stride,
    table_in_col_stride,
    table_out_stride,
    TABLE_COLS: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    query_offset = tl.program_id(1)
    real = req < num_reqs
    active = real & tl.load(active_ptr + req, real, False).to(tl.int1)
    source = tl.load(sources_ptr + req, real, 0).to(tl.int64)
    anchor = tl.load(anchors_ptr + req, real, 0)
    start = anchor - WINDOW
    # Each query writes its own complete index row. No fill/cat/copy staging.
    for first in range(0, OUT_WIDTH, BLOCK):
        col = first + tl.arange(0, BLOCK)
        history = tl.load(
            snapshot_ptr + source * snapshot_stride + col * snapshot_col_stride,
            active & (col < TOPK),
            -1,
        )
        history = tl.where((history >= 0) & (history < start), history, -1)
        local_col = col - TOPK
        local = tl.maximum(start + local_col, -1)
        causal_col = local_col - WINDOW
        value = tl.where(
            col < TOPK,
            history,
            tl.where(local_col < WINDOW, local, tl.where(causal_col <= query_offset, anchor + causal_col, -1)),
        )
        value = tl.where(active, value, -1)
        tl.store(output_ptr + (req * WIDTH + query_offset) * OUT_WIDTH + col, value, col < OUT_WIDTH)
    if query_offset == 0:
        for first in range(0, TABLE_COLS, BLOCK):
            col = first + tl.arange(0, BLOCK)
            value = tl.load(
                table_in_ptr + req * table_in_stride + col * table_in_col_stride,
                real & (col < TABLE_COLS),
                0,
            )
            tl.store(table_out_ptr + req * table_out_stride + col, value, col < TABLE_COLS)


def try_prepare_query(spec, inputs, num_reqs, padded_batch):
    """Prepare speculator-owned buffers; use Torch for unsupported input layouts.

    The speculator allocates output buffers and bounds the request count.
    Target indices and hidden rows are copied without dtype conversion.
    """
    if not HAS_TRITON or not _supported_device(spec.device):
        return False
    buffers = spec.input_buffers
    if num_reqs == 0:
        # Every input load is masked for an idle replica. Typed aliases avoid
        # allocating dummy target tensors or reading unavailable target state.
        inputs = SimpleNamespace(
            query_start_loc=buffers.query_start_loc,
            positions=spec.anchors,
            idx_mapping=spec.source_rows,
            num_sampled=buffers.seq_lens,
            num_rejected=buffers.seq_lens,
            last_sampled=spec.source_rows[:, None],
            last_hidden_states=spec.target_hidden_states,
        )
    width = spec.num_query_per_req
    target_vectors = (
        inputs.query_start_loc,
        inputs.positions,
        inputs.idx_mapping,
        inputs.num_sampled,
        inputs.num_rejected,
    )
    if any(not t.is_contiguous() for t in target_vectors):
        return False
    hidden = inputs.last_hidden_states
    previous = inputs.last_sampled
    output = spec.target_hidden_states
    if hidden.stride(1) != 1:
        return False
    mrope = spec.mrope_positions
    delta = spec.model_state.rope_state.prefill_delta.gpu if mrope is not None and num_reqs else buffers.positions
    if mrope is not None and not delta.is_contiguous():
        return False
    _prepare_query_kernel[(padded_batch,)](
        buffers.input_ids,
        buffers.positions,
        buffers.is_padding,
        buffers.query_start_loc,
        buffers.seq_lens,
        output,
        spec.active_requests,
        spec.source_rows,
        spec.anchors,
        mrope if mrope is not None else buffers.positions,
        inputs.query_start_loc,
        inputs.positions,
        inputs.idx_mapping,
        inputs.num_sampled,
        inputs.num_rejected,
        previous,
        hidden,
        delta,
        num_reqs,
        padded_batch,
        width,
        triton.next_power_of_2(width),
        output.shape[1],
        hidden.stride(0),
        output.stride(0),
        previous.stride(0),
        mrope.shape[0] if mrope is not None else 0,
        mrope.stride(0) if mrope is not None else 0,
        spec.model.config.mask_token_id,
        spec.max_model_len,
        HIDDEN_BLOCK,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return True


def try_prepare_c8_metadata(snapshot, current, table, indices, active, sources, anchors, num_reqs, batch, window):
    """Fill speculator-owned index/table prefixes from the target's C8 metadata."""
    if not HAS_TRITON or not _supported_device(indices.device):
        return False
    if num_reqs == 0:
        topk = indices.shape[-1] - window - indices.shape[1]
        # Input reads are masked by num_reqs=0, even with stale activity flags.
        snapshot = indices.view(-1, indices.shape[-1])[:, :topk]
        current = table
    _prepare_c8_metadata_kernel[(batch, indices.shape[1])](
        indices,
        table,
        snapshot,
        current,
        active,
        sources,
        anchors,
        num_reqs,
        indices.shape[1],
        snapshot.shape[1],
        window,
        snapshot.stride(0),
        snapshot.stride(1),
        current.stride(0),
        current.stride(1),
        table.stride(0),
        table.shape[1],
        indices.shape[-1],
        PREPARE_BLOCK,
        num_warps=1,
    )
    return True
