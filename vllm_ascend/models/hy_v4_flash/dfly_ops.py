# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash draft model operators."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

# Retain the baseline 1024-element tile: the model's 3072-wide residual row
# spans three tiles, while request-count changes affect only the launch grid.
RESIDUAL_BLOCK = 1024

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_INDEX_DTYPES = (torch.int32, torch.int64)


def _use_triton(*tensors):
    """Select the portable NPU kernels; CPU/unsupported layouts use Torch."""
    return HAS_TRITON and tensors[0].device.type == "npu"


def _check_float_pair(left, right):
    if left.ndim != 2 or left.shape != right.shape or left.shape[1] == 0:
        raise ValueError("DFly inputs must be two matrices with the same positive hidden width")
    if left.dtype not in _FLOAT_DTYPES or right.dtype != left.dtype or right.device != left.device:
        raise ValueError("DFly matrices must share an FP16/BF16/FP32 dtype and device")


def _check_norm(norm, tensor):
    weight = norm.weight
    if weight.ndim != 1 or weight.numel() != tensor.shape[1] or weight.device != tensor.device:
        raise ValueError("RMSNorm weight must match the hidden width and device")
    if weight.dtype not in _FLOAT_DTYPES or not 0 < norm.variance_epsilon < float("inf"):
        raise ValueError("RMSNorm requires floating weights and finite positive epsilon")


def _check_history(selected, anchors):
    if selected.ndim != 3 or min(selected.shape[1:]) <= 0 or selected.dtype not in _INDEX_DTYPES:
        raise ValueError("selected must be INT32/INT64 [batch, queries, candidates] with positive trailing dimensions")
    if anchors.ndim != 1 or anchors.numel() != selected.shape[0] or anchors.dtype not in _INDEX_DTYPES:
        raise ValueError("anchors must be an INT32/INT64 vector with one entry per request")
    if anchors.device != selected.device:
        raise ValueError("selected and anchors must share a device")


@triton.jit(do_not_specialize=["num_candidates"])
def _compact_c8_indices_kernel(
    selected_ptr, order_ptr, indices_ptr, lengths_ptr, active_ptr, num_candidates, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    live = col < num_candidates
    valid = live & (tl.load(selected_ptr + row * num_candidates + col, live, -1) >= 0)
    rank = tl.cumsum(valid.to(tl.int32), 0) - 1
    count = tl.sum(valid.to(tl.int32), 0)
    # The two store masks address disjoint output ranges.
    tl.store(order_ptr + row * num_candidates + rank, col.to(tl.int64), valid)
    tl.store(order_ptr + row * num_candidates + col, 0, live & (col >= count))
    native_index = tl.where(col < count, col, -1)
    # A fully padded row uses one safe physical KV row and is zeroed below.
    native_index = tl.where((count == 0) & (col == 0), 0, native_index)
    tl.store(indices_ptr + row * num_candidates + col, native_index, live)
    tl.store(lengths_ptr + row, tl.maximum(count, 1))
    tl.store(active_ptr + row, count > 0)


def compact_draft_c8_rows(rows, selected):
    """Stable-pack C8 bytes into new buffers; inputs are never modified.

    ``rows`` is UINT8 [batch, candidates, row_bytes]; selected may have a
    query axis. Negative indices are padding. Empty queries get a zero
    placeholder row, length one, and active=False for the native API.
    """
    if rows.ndim != 3 or rows.dtype != torch.uint8 or min(rows.shape[1:]) <= 0:
        raise ValueError("rows must be UINT8 [batch, candidates, row_bytes]")
    if selected.ndim not in (2, 3) or selected.dtype not in _INDEX_DTYPES:
        raise ValueError("selected must be an INT32/INT64 matrix or three-dimensional tensor")
    batch, candidates, row_bytes = rows.shape
    if selected.shape[0] != batch or selected.shape[-1] != candidates or selected.device != rows.device:
        raise ValueError("selected must match the C8 row batch, candidate count, and device")
    queries = selected.shape[1] if selected.ndim == 3 else 1
    if queries == 0:
        raise ValueError("selected must contain at least one query per request")
    count = batch * queries
    order = torch.empty((count, candidates), device=rows.device, dtype=torch.int64)
    indices = torch.empty((count, candidates), device=rows.device, dtype=torch.int32)
    lengths = torch.empty(count, device=rows.device, dtype=torch.int32)
    active = torch.empty(count, device=rows.device, dtype=torch.bool)
    if count and _use_triton(rows):
        _compact_c8_indices_kernel[(count,)](
            selected.contiguous(), order, indices, lengths, active, candidates, triton.next_power_of_2(candidates)
        )
    else:
        valid = selected.reshape(count, candidates).ge(0)
        counts = valid.sum(-1, dtype=torch.int32)
        columns = torch.arange(candidates, device=rows.device).expand(count, -1)
        order.copy_(torch.argsort((~valid).to(torch.int32), dim=-1, stable=True))
        order.masked_fill_(columns >= counts[:, None], 0)
        indices.copy_(torch.where(columns < counts[:, None], columns, -1))
        indices[:, 0].masked_fill_(counts == 0, 0)
        lengths.copy_(counts.clamp_min(1))
        active.copy_(counts > 0)
    source = rows[:, None].expand(batch, queries, candidates, row_bytes)
    gather = order.view(batch, queries, candidates, 1).expand(-1, -1, -1, row_bytes)
    packed = source.gather(2, gather).reshape(count, candidates, row_bytes)
    # CANN masked_fill supports signed bytes; this zero-fill preserves UINT8 bits.
    packed[:, 0].view(torch.int8).masked_fill_(~active[:, None], 0)
    return packed, indices[:, None, None, :], lengths, active


# The paged sparse-attention API requires 16-aligned page sizes.
SPLIT_PAGE = 16
# One tile covers the native C8 row; retain the baseline launch policy.
PACK_BLOCK = 1024


@triton.jit(do_not_specialize=["candidates", "selected_stride"])
def _history_counts_kernel(
    selected_ptr,
    selected_stride,
    anchors_ptr,
    ranks_ptr,
    counts_ptr,
    lengths_ptr,
    active_ptr,
    candidates,
    BLOCK: tl.constexpr,
):
    # One program per request: compact the history candidates (values in
    # [0, anchor)) shared by every query of that request.
    request = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    live = columns < candidates
    slot = tl.load(selected_ptr + request * selected_stride + columns, live, -1)
    anchor = tl.load(anchors_ptr + request)
    valid = live & (slot >= 0) & (slot < anchor)
    rank = tl.cumsum(valid.to(tl.int32), 0) - 1
    tl.store(ranks_ptr + request * candidates + columns, tl.where(valid, rank, -1), live)
    count = tl.sum(valid.to(tl.int32), 0)
    tl.store(counts_ptr + request, count)
    # An empty history keeps one safe pool row; the merge drops its weight.
    tl.store(lengths_ptr + request, tl.maximum(count, 1))
    tl.store(active_ptr + request, tl.sum(live & (slot >= 0), 0) > 0)


@triton.jit(
    do_not_specialize=[
        "candidates",
        "block_size",
        "cache_width",
        "pool_rows_per_request",
        "table_stride",
        "selected_stride",
    ]
)
def _pack_c8_pool_kernel(
    cache_ptr,
    table_ptr,
    table_stride,
    selected_ptr,
    selected_stride,
    anchors_ptr,
    ranks_ptr,
    counts_ptr,
    pool_ptr,
    candidates,
    block_size,
    cache_width,
    pool_rows_per_request,
    ROW_BYTES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Copy one valid history candidate per program straight from the target's
    # cache pages into the compacted per-request pool.
    request = tl.program_id(0)
    slot = tl.program_id(1)
    # The native API reads one placeholder row for an empty history. Only
    # that request's slot-zero program initializes it; nonempty requests
    # have no zeroing writer racing with the rank-zero gather program.
    if slot == 0:
        if tl.load(counts_ptr + request) == 0:
            for shift in tl.static_range(0, ROW_BYTES, BLOCK):
                columns = shift + tl.arange(0, BLOCK)
                tl.store(pool_ptr + request * pool_rows_per_request * ROW_BYTES + columns, 0, columns < ROW_BYTES)
    slot_id = tl.load(selected_ptr + request * selected_stride + slot)
    anchor = tl.load(anchors_ptr + request)
    if slot_id >= 0:
        if slot_id < anchor:
            rank = tl.load(ranks_ptr + request * candidates + slot)
            page = slot_id // block_size
            block = tl.load(table_ptr + request * table_stride + page)
            source = cache_ptr + (block.to(tl.int64) * block_size + slot_id % block_size) * cache_width
            destination = pool_ptr + (request * pool_rows_per_request + rank) * ROW_BYTES
            for shift in tl.static_range(0, ROW_BYTES, BLOCK):
                columns = shift + tl.arange(0, BLOCK)
                live = columns < ROW_BYTES
                value = tl.load(source + columns, live, 0)
                tl.store(destination + columns, value, live)


@triton.jit(do_not_specialize=["num_query_per_req", "num_heads"])
def _merge_partitions_kernel(
    history_ptr,
    local_ptr,
    history_max_ptr,
    history_sum_ptr,
    local_max_ptr,
    local_sum_ptr,
    counts_ptr,
    active_ptr,
    output_ptr,
    num_query_per_req,
    num_heads,
    VALUE_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Rescale both partition outputs to a shared softmax maximum and merge the
    # numerators and denominators, keeping the exact joint softmax semantics.
    query = tl.program_id(0)
    head = tl.program_id(1)
    row = query * num_heads + head
    request = query // num_query_per_req
    count = tl.load(counts_ptr + request)
    live = tl.load(active_ptr + request).to(tl.int1)
    has_history = live & (count > 0)
    # Mask before max/exp/multiply: zero times NaN and an empty partition's
    # large maximum would otherwise corrupt valid local attention.
    history_maximum = tl.load(history_max_ptr + row, has_history, float("-inf"))
    history_denominator = tl.load(history_sum_ptr + row, has_history, 0.0)
    local_maximum = tl.load(local_max_ptr + row, live, float("-inf"))
    local_denominator = tl.load(local_sum_ptr + row, live, 0.0)
    maximum = tl.maximum(history_maximum, local_maximum)
    maximum = tl.where(maximum == float("-inf"), 0.0, maximum)
    history_weight = tl.where(count > 0, tl.exp(history_maximum - maximum) * history_denominator, 0.0)
    local_weight = tl.exp(local_maximum - maximum) * local_denominator
    # Avoid 0/0 for fully inactive rows. A live normalized softmax partition
    # contributes at least one to this sum, so the floor does not affect it.
    denominator = tl.maximum(history_weight + local_weight, 1e-30)
    for shift in tl.static_range(0, VALUE_DIM, BLOCK):
        columns = shift + tl.arange(0, BLOCK)
        valid = columns < VALUE_DIM
        merged = (
            tl.load(history_ptr + row * VALUE_DIM + columns, valid & has_history, 0).to(tl.float32) * history_weight
        )
        merged += tl.load(local_ptr + row * VALUE_DIM + columns, valid & live, 0).to(tl.float32) * local_weight
        merged = merged / denominator
        tl.store(
            output_ptr + row * VALUE_DIM + columns, tl.where(live, merged, 0.0).to(output_ptr.dtype.element_ty), valid
        )


def merge_c8_partitions(history, local, history_stats, local_stats, counts, active, width):
    """Merge normalized partition outputs using their softmax max and sum.

    Empty history and inactive requests are masked before arithmetic,
    including NaN/Inf payloads in those unused partitions. Inputs are read-only.
    """
    if history.ndim != 3 or history.shape != local.shape or history.dtype not in _FLOAT_DTYPES:
        raise ValueError("attention outputs must have the same floating [tokens, heads, value_dim] shape")
    tokens, heads, value_dim = history.shape
    if width <= 0 or tokens % width or heads <= 0 or value_dim <= 0 or local.dtype != history.dtype:
        raise ValueError("invalid attention geometry or mismatched output dtype")
    stats = (*history_stats, *local_stats)
    if len(stats) != 4 or any(t.numel() != tokens * heads or t.dtype != torch.float32 for t in stats):
        raise ValueError("softmax maxima and sums must be FP32 with one element per token/head")
    if (
        counts.shape != (tokens // width,)
        or counts.dtype != torch.int32
        or active.shape != counts.shape
        or active.dtype != torch.bool
    ):
        raise ValueError("counts/active must be INT32/BOOL vectors with one entry per request")
    tensors = (local, *stats, counts, active)
    if any(t.device != history.device for t in tensors):
        raise ValueError("attention partitions and metadata must share a device")
    output = torch.empty_like(history, memory_format=torch.contiguous_format)
    if tokens and _use_triton(history) and all(t.is_contiguous() for t in (history, *tensors)):
        _merge_partitions_kernel[(tokens, heads)](
            history,
            local,
            *(t.reshape(tokens * heads) for t in stats),
            counts,
            active,
            output,
            width,
            heads,
            value_dim,
            triton.next_power_of_2(value_dim),
            num_warps=1,
        )
    else:
        live = active.repeat_interleave(width)[:, None]
        has_history = live & counts.repeat_interleave(width)[:, None].gt(0)
        hm, hs, lm, ls = (t.reshape(tokens, heads) for t in stats)
        hm = torch.where(has_history, hm, -torch.inf)
        hs = torch.where(has_history, hs, 0)
        lm = torch.where(live, lm, -torch.inf)
        ls = torch.where(live, ls, 0)
        maximum = torch.maximum(hm, lm)
        maximum = torch.where(maximum == -torch.inf, 0, maximum)
        hw, lw = (hm - maximum).exp() * hs, (lm - maximum).exp() * ls
        hv = torch.where(has_history[..., None], history.float(), 0)
        lv = torch.where(live[..., None], local.float(), 0)
        combined = (hv * hw[..., None] + lv * lw[..., None]) / (hw + lw).clamp_min(1e-30)[..., None]
        output.copy_(torch.where(live[..., None], combined, 0).to(history.dtype))
    return output


def count_history_candidates(selected, anchors):
    """Return history ranks/counts, native lengths, and per-request activity.

    Read the query-zero candidate row: history candidates are shared by all
    queries. A history slot is in [0, anchor); all invalid ranks are -1.
    Activity also includes local candidates at/after the anchor.
    """
    _check_history(selected, anchors)
    batch, _, candidates = selected.shape
    ranks = torch.empty((batch, candidates), device=selected.device, dtype=torch.int32)
    counts = torch.empty(batch, device=selected.device, dtype=torch.int32)
    lengths = torch.empty(batch, device=selected.device, dtype=torch.int32)
    active = torch.empty(batch, device=selected.device, dtype=torch.bool)
    if batch and _use_triton(selected) and selected.stride(2) == 1 and anchors.is_contiguous():
        _history_counts_kernel[(batch,)](
            selected,
            selected.stride(0),
            anchors,
            ranks,
            counts,
            lengths,
            active,
            candidates,
            triton.next_power_of_2(candidates),
        )
    else:
        row = selected[:, 0]
        valid = row.ge(0) & row.lt(anchors[:, None])
        ranks.copy_(torch.where(valid, valid.to(torch.int32).cumsum(-1, dtype=torch.int32) - 1, -1))
        counts.copy_(valid.sum(-1, dtype=torch.int32))
        lengths.copy_(counts.clamp_min(1))
        active.copy_(row.ge(0).any(-1))
    return ranks, counts, lengths, active


def pack_c8_history_pool(
    cache, block_table, block_size, selected, anchors, ranks, rows_per_request, row_bytes, *, counts
):
    """Copy valid history bytes and initialize the native empty placeholder.

    Only each request's valid prefix is defined, plus its first zero row
    when counts=0; the native lengths exclude all other scratch rows.
    Source slot/page values must address the supplied cache and table.
    """
    _check_history(selected, anchors)
    batch, _, candidates = selected.shape
    if (
        cache.ndim != 2
        or cache.dtype != torch.uint8
        or block_size <= 0
        or not 0 < row_bytes <= cache.shape[1]
        or rows_per_request < candidates
    ):
        raise ValueError("invalid byte-cache geometry or insufficient pool capacity")
    if (
        block_table.ndim != 2
        or block_table.shape[0] != batch
        or block_table.dtype not in _INDEX_DTYPES
        or ranks.shape != (batch, candidates)
        or ranks.dtype != torch.int32
        or counts.shape != (batch,)
        or counts.dtype != torch.int32
    ):
        raise ValueError("table, ranks, and counts must match the request/candidate dimensions")
    if any(t.device != selected.device for t in (cache, block_table, ranks, counts)):
        raise ValueError("C8 pool inputs must share a device")
    pool = torch.empty((batch * rows_per_request, row_bytes), device=selected.device, dtype=torch.uint8)
    layout_ok = (
        cache.is_contiguous()
        and block_table.stride(1) == 1
        and selected.stride(2) == 1
        and anchors.is_contiguous()
        and ranks.is_contiguous()
        and counts.is_contiguous()
    )
    if batch and _use_triton(cache) and layout_ok:
        _pack_c8_pool_kernel[(batch, candidates)](
            cache,
            block_table,
            block_table.stride(0),
            selected,
            selected.stride(0),
            anchors,
            ranks,
            counts,
            pool,
            candidates,
            block_size,
            cache.shape[-1],
            rows_per_request,
            row_bytes,
            PACK_BLOCK,
            num_warps=1,
        )
    else:
        pool.view(batch, rows_per_request, row_bytes)[:, 0].view(torch.int8).masked_fill_(counts[:, None] == 0, 0)
        slots = selected[:, 0]
        requests, columns = (slots.ge(0) & slots.lt(anchors[:, None])).nonzero(as_tuple=True)
        positions = slots[requests, columns].long()
        pages = block_table[requests, positions // block_size].long()
        physical = pages * block_size + positions % block_size
        destination = requests * rows_per_request + ranks[requests, columns].long()
        pool[destination] = cache[physical, :row_bytes]
    return pool


@triton.jit(do_not_specialize=["a_stride", "b_stride", "a_col", "b_col"])
def _dual_rms_concat_kernel(
    a_ptr,
    b_ptr,
    weight_a_ptr,
    weight_b_ptr,
    output_ptr,
    a_stride,
    b_stride,
    a_col,
    b_col,
    HIDDEN_SIZE: tl.constexpr,
    eps_a,
    eps_b,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    side = tl.program_id(1)
    col = tl.arange(0, BLOCK)
    if side == 0:
        x = tl.load(a_ptr + row * a_stride + col * a_col, col < HIDDEN_SIZE, 0).to(tl.float32)
        weight = tl.load(weight_a_ptr + col, col < HIDDEN_SIZE, 0).to(tl.float32)
        inverse = tl.rsqrt(tl.sum(x * x, 0) / HIDDEN_SIZE + eps_a)
    else:
        x = tl.load(b_ptr + row * b_stride + col * b_col, col < HIDDEN_SIZE, 0).to(tl.float32)
        weight = tl.load(weight_b_ptr + col, col < HIDDEN_SIZE, 0).to(tl.float32)
        inverse = tl.rsqrt(tl.sum(x * x, 0) / HIDDEN_SIZE + eps_b)
    value = (x * inverse) * weight
    tl.store(output_ptr + row * (2 * HIDDEN_SIZE) + side * HIDDEN_SIZE + col, value, col < HIDDEN_SIZE)


@triton.jit(do_not_specialize=["num_elements", "anchor_row", "anchor_col", "branch_row", "branch_col", "gate_stride"])
def _gated_residual_kernel(
    anchor_ptr,
    branch_ptr,
    gate_ptr,
    output_ptr,
    num_elements,
    HIDDEN_SIZE: tl.constexpr,
    anchor_row,
    anchor_col,
    branch_row,
    branch_col,
    gate_stride,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = index < num_elements
    row = index // HIDDEN_SIZE
    col = index % HIDDEN_SIZE
    x = tl.load(anchor_ptr + row * anchor_row + col * anchor_col, live, 0).to(tl.float32)
    y = tl.load(branch_ptr + row * branch_row + col * branch_col, live, 0).to(tl.float32)
    gain = tl.load(gate_ptr + col * gate_stride, live, 0).to(tl.float32)
    update = (gain * y).to(branch_ptr.dtype.element_ty).to(tl.float32)
    tl.store(output_ptr + index, x + update, live)


def dual_rms_concat(a, b, norm_a, norm_b):
    """Return concatenated weighted RMS norms in the inputs' dtype."""
    _check_float_pair(a, b)
    _check_norm(norm_a, a)
    _check_norm(norm_b, b)
    rows, width = a.shape
    if not _use_triton(a) or not norm_a.weight.is_contiguous() or not norm_b.weight.is_contiguous():
        return torch.cat((norm_a(a), norm_b(b)), dim=-1)
    output = torch.empty((rows, 2 * width), device=a.device, dtype=a.dtype)
    if rows:
        _dual_rms_concat_kernel[(rows, 2)](
            a,
            b,
            norm_a.weight,
            norm_b.weight,
            output,
            a.stride(0),
            b.stride(0),
            a.stride(1),
            b.stride(1),
            width,
            norm_a.variance_epsilon,
            norm_b.variance_epsilon,
            triton.next_power_of_2(width),
            enable_fp_fusion=False,
        )
    return output


def gated_residual(anchor, branch, gate):
    """Return anchor + cast(gate * branch), preserving branch rounding."""
    _check_float_pair(anchor, branch)
    if (
        gate.ndim != 1
        or gate.numel() != anchor.shape[1]
        or gate.device != anchor.device
        or gate.dtype not in _FLOAT_DTYPES
    ):
        raise ValueError("gate must be a floating vector on the input device with one entry per hidden column")
    if not _use_triton(anchor):
        update = (branch.float() * gate.float()).to(branch.dtype)
        return (anchor.float() + update.float()).to(anchor.dtype)
    output = torch.empty(anchor.shape, device=anchor.device, dtype=anchor.dtype)
    if anchor.numel():
        _gated_residual_kernel[(triton.cdiv(anchor.numel(), RESIDUAL_BLOCK),)](
            anchor,
            branch,
            gate,
            output,
            anchor.numel(),
            anchor.shape[-1],
            anchor.stride(0),
            anchor.stride(1),
            branch.stride(0),
            branch.stride(1),
            gate.stride(0),
            RESIDUAL_BLOCK,
            enable_fp_fusion=False,
        )
    return output


@triton.jit(do_not_specialize=["hidden_row_stride", "hidden_col_stride", "residual_row_stride", "residual_col_stride"])
def _rounded_add_rms_kernel(
    hidden_ptr,
    residual_ptr,
    gamma_ptr,
    normalized_ptr,
    updated_ptr,
    HIDDEN_SIZE: tl.constexpr,
    hidden_row_stride,
    hidden_col_stride,
    residual_row_stride,
    residual_col_stride,
    epsilon,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    live = col < HIDDEN_SIZE
    h = tl.load(hidden_ptr + row * hidden_row_stride + col * hidden_col_stride, live, 0).to(tl.float32)
    r = tl.load(residual_ptr + row * residual_row_stride + col * residual_col_stride, live, 0).to(tl.float32)
    value = (h + r).to(hidden_ptr.dtype.element_ty).to(tl.float32)
    value = tl.where(live, value, 0.0)
    inverse = tl.rsqrt(tl.sum(value * value, 0) / HIDDEN_SIZE + epsilon)
    weight = tl.load(gamma_ptr + col, live, 0).to(tl.float32)
    tl.store(updated_ptr + row * HIDDEN_SIZE + col, value, live)
    tl.store(normalized_ptr + row * HIDDEN_SIZE + col, value * inverse * weight, live)


def rounded_add_rms_norm(hidden, residual, norm):
    """Return (RMSNorm(updated), updated) without changing either input.

    Addition is rounded to the input dtype before the FP32 reduction.
    """
    _check_float_pair(hidden, residual)
    _check_norm(norm, hidden)
    rows, width = hidden.shape
    if not _use_triton(hidden) or not norm.weight.is_contiguous():
        updated = hidden + residual
        return norm(updated), updated
    normalized = torch.empty((rows, width), device=hidden.device, dtype=hidden.dtype)
    updated = torch.empty_like(normalized)
    if rows:
        _rounded_add_rms_kernel[(rows,)](
            hidden,
            residual,
            norm.weight,
            normalized,
            updated,
            width,
            hidden.stride(0),
            hidden.stride(1),
            residual.stride(0),
            residual.stride(1),
            norm.variance_epsilon,
            triton.next_power_of_2(width),
            enable_fp_fusion=False,
        )
    return normalized, updated
