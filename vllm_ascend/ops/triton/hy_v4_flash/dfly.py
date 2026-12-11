# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
import torch_npu
from torch.nn import functional as F
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import c8_sparse_attention
from vllm_ascend.ops.triton.rms_norm import rms_inverse

FP8 = torch.float8_e4m3fn

ATTENTION_BATCH_CHUNK = 8

RESIDUAL_BLOCK = 1024


@triton.jit
def _compact_c8_indices_kernel(
    selected_ptr,
    order_ptr,
    indices_ptr,
    lengths_ptr,
    active_ptr,
    QUERIES: tl.constexpr,
    CANDIDATES: tl.constexpr,
    BLOCK: tl.constexpr,
    SHARE_HISTORY: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    live = col < CANDIDATES
    selected_row = row * QUERIES + QUERIES - 1 if SHARE_HISTORY else row
    valid = live & (tl.load(selected_ptr + selected_row * CANDIDATES + col, live, -1) >= 0)
    rank = tl.cumsum(valid.to(tl.int32), 0) - 1
    count = tl.sum(valid.to(tl.int32), 0)
    # Select complete C8 rows from flattened [batch, candidates, row_bytes].
    base = (row if SHARE_HISTORY else row // QUERIES) * CANDIDATES
    tl.store(order_ptr + row * CANDIDATES + rank, base + col, valid)
    tl.store(order_ptr + row * CANDIDATES + col, base, live & (col >= count))
    # The final query contains the history followed by the entire causal block.
    # Earlier queries use shorter prefixes of that same packed row.
    first = row * QUERIES if SHARE_HISTORY else row
    NUM_QUERIES: tl.constexpr = QUERIES if SHARE_HISTORY else 1
    history_count = tl.maximum(count - QUERIES, 0) if SHARE_HISTORY else count
    for query in tl.static_range(NUM_QUERIES):
        query_count = tl.minimum(history_count + query + 1, count)
        output = first + query
        native_index = tl.where(col < tl.maximum(query_count, 1), col, -1)
        tl.store(indices_ptr + output * CANDIDATES + col, native_index, live)
        tl.store(lengths_ptr + output, tl.maximum(query_count, 1))
        tl.store(active_ptr + output, query_count > 0)


def compact_draft_c8_rows(rows, selected, *, share_history=False):
    """Pack valid candidate rows before calling the native sparse attention API."""
    batch, candidates, row_bytes = rows.shape
    queries = selected.shape[1] if selected.ndim == 3 else 1
    count = batch * queries
    packed_rows = batch if share_history else count
    order = torch.empty(packed_rows * candidates, device=rows.device, dtype=torch.int32)
    indices = torch.empty((count, candidates), device=rows.device, dtype=torch.int32)
    lengths = torch.empty(count, device=rows.device, dtype=torch.int32)
    active = torch.empty(count, device=rows.device, dtype=torch.bool)
    _compact_c8_indices_kernel[(packed_rows,)](
        selected.contiguous(),
        order,
        indices,
        lengths,
        active,
        queries,
        candidates,
        triton.next_power_of_2(candidates),
        share_history,
    )
    packed = rows.flatten(0, 1).index_select(0, order).view(packed_rows, candidates, row_bytes)
    return packed, indices[:, None, None, :], lengths, active


@triton.jit
def _dual_rms_concat_kernel(
    a_ptr,
    b_ptr,
    wa_ptr,
    wb_ptr,
    out_ptr,
    A_STRIDE: tl.constexpr,
    B_STRIDE: tl.constexpr,
    A_COL: tl.constexpr,
    B_COL: tl.constexpr,
    WIDTH: tl.constexpr,
    EPS_A: tl.constexpr,
    EPS_B: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    side = tl.program_id(1)
    col = tl.arange(0, BLOCK)
    if side == 0:
        x = tl.load(a_ptr + row * A_STRIDE + col * A_COL, col < WIDTH, 0).to(tl.float32)
        weight = tl.load(wa_ptr + col, col < WIDTH, 0).to(tl.float32)
        inverse = rms_inverse(x, EPS_A, WIDTH, AXIS=0)
    else:
        x = tl.load(b_ptr + row * B_STRIDE + col * B_COL, col < WIDTH, 0).to(tl.float32)
        weight = tl.load(wb_ptr + col, col < WIDTH, 0).to(tl.float32)
        inverse = rms_inverse(x, EPS_B, WIDTH, AXIS=0)
    value = (x * inverse) * weight
    tl.store(out_ptr + row * (2 * WIDTH) + side * WIDTH + col, value, col < WIDTH)


@triton.jit
def _gated_residual_kernel(
    anchor_ptr,
    branch_ptr,
    gate_ptr,
    out_ptr,
    COUNT: tl.constexpr,
    WIDTH: tl.constexpr,
    ANCHOR_ROW: tl.constexpr,
    ANCHOR_COL: tl.constexpr,
    BRANCH_ROW: tl.constexpr,
    BRANCH_COL: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = index < COUNT
    row = index // WIDTH
    col = index % WIDTH
    x = tl.load(anchor_ptr + row * ANCHOR_ROW + col * ANCHOR_COL, live, 0).to(tl.float32)
    y = tl.load(branch_ptr + row * BRANCH_ROW + col * BRANCH_COL, live, 0).to(tl.float32)
    gain = tl.load(gate_ptr + col * GATE_STRIDE, live, 0).to(tl.float32)
    update = (gain * y).to(branch_ptr.dtype.element_ty).to(tl.float32)
    tl.store(out_ptr + index, x + update, live)


def dual_rms_concat(a, b, norm_a, norm_b):
    rows, width = a.shape
    output = torch.empty((rows, 2 * width), device=a.device, dtype=a.dtype)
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
    output = torch.empty(anchor.shape, device=anchor.device, dtype=anchor.dtype)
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


@triton.jit
def _rounded_add_rms_kernel(
    hidden_ptr,
    residual_ptr,
    gamma_ptr,
    normalized_ptr,
    updated_ptr,
    WIDTH: tl.constexpr,
    HS0: tl.constexpr,
    HS1: tl.constexpr,
    RS0: tl.constexpr,
    RS1: tl.constexpr,
    EPSILON: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    live = col < WIDTH
    h = tl.load(hidden_ptr + row * HS0 + col * HS1, live, 0).to(tl.float32)
    r = tl.load(residual_ptr + row * RS0 + col * RS1, live, 0).to(tl.float32)
    value = (h + r).to(hidden_ptr.dtype.element_ty).to(tl.float32)
    value = tl.where(live, value, 0.0)
    inverse = tl.rsqrt(tl.sum(value * value, 0) / WIDTH + EPSILON)
    weight = tl.load(gamma_ptr + col, live, 0).to(tl.float32)
    tl.store(updated_ptr + row * WIDTH + col, value, live)
    tl.store(normalized_ptr + row * WIDTH + col, value * inverse * weight, live)


def rounded_add_rms_norm(hidden, residual, norm):
    rows, width = hidden.shape
    normalized = torch.empty((rows, width), device=hidden.device, dtype=hidden.dtype)
    updated = torch.empty_like(normalized)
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


def draft_swiglu_quant(gate_up, scale_alg):
    return torch_npu.npu_swiglu_mx_quant(
        gate_up,
        activate_left=True,
        swiglu_mode=0,
        dst_type=torch.float8_e4m3fn,
        scale_alg=scale_alg,
    )


def draft_c8_attention(query, rows, selected, sink, scale, *, block_size=None):
    """Fuse packed C8 dequantization and attention on gathered draft candidates."""
    rows, indices, lengths, active = compact_draft_c8_rows(rows, selected, share_history=block_size is not None)
    batch, width = rows.shape[:2]
    if block_size is None:
        packed = rows.view(batch, width, 1, C8_ROW_BYTES)
        block_table = None
        layout_kv = "BSND"
    else:
        # The original KV pages include sidecars. Page the compacted staging
        # buffer so every query in the request reads the same physical rows.
        pages_per_req = triton.cdiv(width, block_size)
        rows = F.pad(rows, (0, 0, 0, pages_per_req * block_size - width))
        packed = rows.view(-1, block_size, 1, C8_ROW_BYTES)
        block_table = torch.arange(batch * pages_per_req, dtype=torch.int32, device=rows.device)
        block_table = block_table.view(batch, pages_per_req).repeat_interleave(selected.shape[1], dim=0)
        layout_kv = "PA_BSND"
    result = c8_sparse_attention(
        query[:, None].contiguous(),
        packed.view(FP8),
        indices,
        sink.contiguous(),
        scale,
        actual_seq_lengths_kv=lengths,
        sparse_block_size=1,
        layout_query="BSND",
        layout_kv=layout_kv,
        block_table=block_table,
    )
    return result[:, 0].masked_fill(~active[:, None, None], 0)


def draft_add_rms_norm(hidden, residual, norm):
    """Keep the residual out of place while fusing its addition and norm."""
    if (
        not is_950()
        or hidden.device.type != "npu"
        or hidden.dtype != torch.bfloat16
        or hidden.shape != residual.shape
        or hidden.dtype != residual.dtype
        or norm.weight.dtype != hidden.dtype
    ):
        updated_residual = hidden + residual
        return norm(updated_residual), updated_residual
    return rounded_add_rms_norm(hidden, residual, norm)
