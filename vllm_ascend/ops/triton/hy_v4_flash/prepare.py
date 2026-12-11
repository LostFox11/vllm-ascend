# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.engram_hash import bucket_ngram_hash, update_ngram_hash
from vllm_ascend.ops.triton.hy_v4_flash.rope import has_prefill_rope_row, prefill_rope_position


@triton.jit
def _fused_engram_hash_kernel(
    ids_ptr,
    starts_ptr,
    mapping_ptr,
    computed_ptr,
    all_ids_ptr,
    token_map_ptr,
    multipliers_ptr,
    primes_ptr,
    offsets_ptr,
    output_ptr,
    rope_positions_ptr,
    rope_prefill_ptr,
    rope_delta_ptr,
    rope_linear_ptr,
    prefill_lens_ptr,
    packed_output_ptr,
    ALL_STRIDE: tl.constexpr,
    OUT_LAYER_STRIDE: tl.constexpr,
    OUT_TOKEN_STRIDE: tl.constexpr,
    OUT_HEAD_STRIDE: tl.constexpr,
    NREQ: tl.constexpr,
    NTOK: tl.constexpr,
    VOCAB: tl.constexpr,
    DEPTH: tl.constexpr,
    NHEAD: tl.constexpr,
    TOTAL_HEADS: tl.constexpr,
    MAX_QUERY: tl.constexpr,
    PAD_ID: tl.constexpr,
    PAD_TOKEN: tl.constexpr,
    VISUAL_IDS: tl.constexpr,
    BLOCK: tl.constexpr,
    PAD_BLOCK: tl.constexpr,
    WITH_ROPE: tl.constexpr,
    ROPE_BLOCK: tl.constexpr,
    ROPE_DIMS: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    PREFILL_STRIDE: tl.constexpr,
    WITH_PACKED_OUTPUT: tl.constexpr,
):
    layer = tl.program_id(0)
    req = tl.program_id(1)
    if req == NREQ:
        # Disjoint stores from request programs; covers even an all-empty batch.
        end = tl.load(starts_ptr + NREQ)
        pad_lane = tl.arange(0, PAD_BLOCK)
        token = pad_lane // TOTAL_HEADS
        pad_head = pad_lane % TOTAL_HEADS
        tl.store(
            output_ptr + layer * OUT_LAYER_STRIDE + token * OUT_TOKEN_STRIDE + pad_head * OUT_HEAD_STRIDE,
            -1,
            (token >= end) & (token < NTOK),
        )
        if WITH_PACKED_OUTPUT:
            tl.store(
                packed_output_ptr + (layer * NTOK + token) * TOTAL_HEADS + pad_head, -1, (token >= end) & (token < NTOK)
            )
    else:
        first = tl.load(starts_ptr + req)
        stop = tl.load(starts_ptr + req + 1)
        state = tl.load(mapping_ptr + req)
        num_computed = tl.load(computed_ptr + state)
        lane = tl.arange(0, BLOCK)
        local = lane // TOTAL_HEADS
        head = lane % TOTAL_HEADS
        position = first + local
        live = (local < MAX_QUERY) & (position < stop) & (position < NTOK)
        if WITH_ROPE:
            if layer == 0:
                # Use contiguous token lanes, independent of the hash heads.
                rope_lane = tl.arange(0, ROPE_BLOCK)
                rope_index = first + rope_lane
                rope_live = (rope_lane < MAX_QUERY) & (rope_index < stop) & (rope_index < NTOK)
                prefill_len = tl.load(prefill_lens_ptr + state)
                delta = tl.load(rope_delta_ptr + state)
                orig_pos = num_computed + rope_lane
                use_rope_table = has_prefill_rope_row(rope_linear_ptr, state, num_computed < prefill_len)
                for dim in tl.static_range(ROPE_DIMS):
                    pos = prefill_rope_position(
                        rope_prefill_ptr + (state.to(tl.int64) * ROPE_DIMS + dim) * PREFILL_STRIDE,
                        orig_pos,
                        delta,
                        rope_live,
                        use_rope_table,
                    )
                    tl.store(rope_positions_ptr + dim * ROPE_STRIDE + rope_index, pos, rope_live)
        current = tl.load(ids_ptr + tl.maximum(position, 0), live, other=-1).to(tl.int64)
        invalid = (current < 0) | (current >= VOCAB) | (current == PAD_TOKEN)
        for visual in tl.static_range(len(VISUAL_IDS)):
            invalid = invalid | (current == VISUAL_IDS[visual])
        rolling = tl.full((BLOCK,), 0, tl.int64)
        blocked = tl.full((BLOCK,), False, tl.int1)
        for shift in tl.static_range(DEPTH + 1):
            preceding = local - shift
            in_current = preceding >= 0
            input_pos = tl.maximum(position - shift, 0)
            history_pos = num_computed + preceding
            safe_history_pos = tl.maximum(history_pos, 0)
            current_source = tl.load(ids_ptr + input_pos, live & in_current, other=-1)
            history_source = tl.load(
                all_ids_ptr + state * ALL_STRIDE + safe_history_pos,
                live & ~in_current & (history_pos >= 0),
                other=-1,
            )
            source = tl.where(in_current, current_source, history_source).to(tl.int64)
            blocked = blocked | (source < 0) | (source >= VOCAB)
            safe_source = tl.minimum(tl.maximum(source, 0), VOCAB - 1)
            mapped = tl.load(token_map_ptr + safe_source, live, other=0).to(tl.int64)
            mapped = tl.where(blocked, PAD_ID, mapped).to(tl.int64)
            factor = tl.load(multipliers_ptr + layer * (DEPTH + 1) + shift)
            rolling = update_ngram_hash(rolling, mapped, factor)
            if shift > 0:
                order_head = (shift - 1) * NHEAD + head % NHEAD
                prime = tl.load(primes_ptr + layer * TOTAL_HEADS + order_head)
                offset = tl.load(offsets_ptr + layer * TOTAL_HEADS + order_head)
                # Triton integer remainder is truncating. PyTorch '%' with a
                # positive prime is floor remainder, also for signed overflow.
                hashed = bucket_ngram_hash(rolling, prime, offset, FLOOR_REMAINDER=True)
                value = tl.where(invalid, -1, hashed).to(tl.int32)
                write = live & (head // NHEAD == shift - 1)
                tl.store(
                    output_ptr + layer * OUT_LAYER_STRIDE + position * OUT_TOKEN_STRIDE + head * OUT_HEAD_STRIDE,
                    value,
                    write,
                )
                if WITH_PACKED_OUTPUT:
                    tl.store(packed_output_ptr + (layer * NTOK + position) * TOTAL_HEADS + head, value, write)


@triton.jit
def _target_embedding_prepare_kernel(
    ids_ptr,
    weight_ptr,
    output_ptr,
    ID_STRIDE: tl.constexpr,
    WEIGHT_ROW: tl.constexpr,
    WEIGHT_COL: tl.constexpr,
    OUTPUT_ROW: tl.constexpr,
    OUTPUT_COL: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(ids_ptr + row * ID_STRIDE).to(tl.int64)
    token = tl.maximum(token, 0)
    values = tl.load(weight_ptr + token * WEIGHT_ROW + col * WEIGHT_COL, col < HIDDEN, other=0)
    tl.store(output_ptr + row * OUTPUT_ROW + col * OUTPUT_COL, values, col < HIDDEN)


MAX_FUSED_QUERY_LEN = 6


def fused_engram_hashes(
    input_ids,
    query_start_loc,
    idx_mapping,
    num_computed_tokens,
    all_token_ids,
    token_map,
    multipliers,
    primes,
    offsets,
    pad_id,
    pad_token_id,
    visual_ids,
    output,
    *,
    num_reqs=None,
    max_query_len=MAX_FUSED_QUERY_LEN,
    rope_state=None,
    prefill_lens=None,
    packed_output=None,
):
    """Write integer-exact hashes including -1 padding in one kernel launch.

    All tensor inputs are NPU tensors. max_query_len is a host-side upper bound,
    not a device reduction; caller must ensure it covers the batch's query size.
    Output may be a noncontiguous slice of a larger capacity allocation.
    """
    nreq = idx_mapping.numel() if num_reqs is None else num_reqs
    layers, ntok, total_heads = output.shape
    depth = multipliers.shape[1] - 1
    if depth < 1 or primes.shape != (layers, depth, total_heads // depth):
        raise ValueError("Invalid Engram prime/head shape")
    if total_heads % depth or output.dtype != torch.int32:
        raise ValueError("Expected flattened int32 Engram heads")
    if query_start_loc.numel() < nreq + 1 or idx_mapping.numel() < nreq:
        raise ValueError("Insufficient request metadata")
    if max_query_len < 1 or token_map.numel() < 1:
        raise ValueError("Empty token map or invalid query bound")
    if not all(
        t.is_contiguous()
        for t in (input_ids, query_start_loc, idx_mapping, num_computed_tokens, token_map, multipliers, primes, offsets)
    ):
        raise ValueError("Engram metadata must be contiguous")
    if all_token_ids.stride(1) != 1:
        raise ValueError("Token histories need contiguous rows")
    if packed_output is not None and (
        packed_output.shape != output.shape
        or packed_output.dtype != output.dtype
        or packed_output.device != output.device
        or not packed_output.is_contiguous()
    ):
        raise ValueError("Packed hash destination must match shape/dtype/device and be contiguous")
    if layers == 0 or ntok == 0:
        return output
    linear = None
    if rope_state is not None:
        if prefill_lens is None or not prefill_lens.is_contiguous():
            raise ValueError("RoPE fusion needs contiguous device prefill lengths")
        positions = rope_state.positions
        prefill = rope_state.prefill_positions.gpu
        delta = rope_state.prefill_delta.gpu
        linear = getattr(rope_state, "prefill_linear", None)
        if positions.stride(1) != 1 or not prefill.is_contiguous() or not delta.is_contiguous():
            raise ValueError("Unsupported RoPE buffer strides")
        dims, pos_stride, prefill_stride = rope_state.num_dims, positions.stride(0), rope_state.max_model_len
    else:
        positions = prefill = delta = prefill_lens = input_ids
        dims, pos_stride, prefill_stride = 0, 0, 0
    _fused_engram_hash_kernel[(layers, nreq + 1)](
        input_ids,
        query_start_loc,
        idx_mapping,
        num_computed_tokens,
        all_token_ids,
        token_map,
        multipliers,
        primes,
        offsets,
        output,
        positions,
        prefill,
        delta,
        linear.gpu if linear is not None else None,
        prefill_lens,
        output if packed_output is None else packed_output,
        all_token_ids.stride(0),
        *output.stride(),
        nreq,
        ntok,
        token_map.numel(),
        depth,
        total_heads // depth,
        total_heads,
        max_query_len,
        pad_id,
        pad_token_id,
        tuple(visual_ids),
        triton.next_power_of_2(max_query_len * total_heads),
        triton.next_power_of_2(ntok * total_heads),
        rope_state is not None,
        triton.next_power_of_2(max_query_len),
        dims,
        pos_stride,
        prefill_stride,
        packed_output is not None,
    )
    return output


def prepare_target_embeddings(ids, weight, output):
    """Gather embedding rows into the supplied strided output without allocating."""
    if ids.numel():
        _target_embedding_prepare_kernel[(ids.numel(), triton.cdiv(output.shape[1], 256))](
            ids, weight, output, ids.stride(0), *weight.stride(), *output.stride(), output.shape[1], 256
        )
    return output


PREPARE_BLOCK = 256


@triton.jit(do_not_specialize=["num_reqs"])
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
    SNAPSHOT_STRIDE: tl.constexpr,
    SNAPSHOT_COL_STRIDE: tl.constexpr,
    TABLE_IN_STRIDE: tl.constexpr,
    TABLE_IN_COL_STRIDE: tl.constexpr,
    TABLE_OUT_STRIDE: tl.constexpr,
    TABLE_COLS: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    query_offset = tl.program_id(1)
    real = req < num_reqs
    active = tl.load(active_ptr + req).to(tl.int1)
    source = tl.load(sources_ptr + req).to(tl.int64)
    anchor = tl.load(anchors_ptr + req)
    start = anchor - WINDOW
    # Each query writes its own complete index row. No fill/cat/copy staging.
    for first in range(0, OUT_WIDTH, BLOCK):
        col = first + tl.arange(0, BLOCK)
        history = tl.load(
            snapshot_ptr + source * SNAPSHOT_STRIDE + col * SNAPSHOT_COL_STRIDE,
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
                table_in_ptr + req * TABLE_IN_STRIDE + col * TABLE_IN_COL_STRIDE,
                real & (col < TABLE_COLS),
                0,
            )
            tl.store(table_out_ptr + req * TABLE_OUT_STRIDE + col, value, col < TABLE_COLS)


def try_prepare_c8_metadata(snapshot, current, table, indices, active, sources, anchors, num_reqs, batch, window):
    if not HAS_TRITON or indices.device.type != "npu":
        return False
    if (
        indices.ndim != 3
        or not indices.is_contiguous()
        or snapshot.ndim != 2
        or current.ndim != 2
        or table.ndim != 2
        or not table.is_contiguous()
        or current.shape[0] < num_reqs
        or current.shape[1] < table.shape[1]
        or any(t.device != indices.device for t in (snapshot, current, table, active, sources, anchors))
        or any(t.ndim != 1 or not t.is_contiguous() for t in (active, sources, anchors))
        or indices.shape[-1] != snapshot.shape[1] + window + indices.shape[1]
    ):
        return False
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
