# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Engram row lookup, shared RMSNorm adapters and persistent-buffer writes."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.engram_lookup import host_uva_engram_gather
from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu

# HY4 uses per-row FP8 scales and also supports batched reads from a contiguous BF16 mapping.
_ENGRAM_REUSE_PLAN_ROWS = 128

_ENGRAM_REUSE_SETUP_READ_COST = 4096

_ENGRAM_REUSE_HEAD_TILE = 32

_ENGRAM_REUSE_COLUMN_TILE = 512


@triton.jit
def _read_batched_bf16_rows(
    hashes,
    weight_ptrs,
    output,
    vocab_start,
    vocab_end,
    count,
    HASH_STRIDE: tl.constexpr,
    HEAD_START: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    COLS: tl.constexpr,
    CORES: tl.constexpr,
    ROWS: tl.constexpr,
):
    # The mapped UVA buffer is one allocation. Its first chunk is the base
    # of the whole table. Keep large table offsets in 64-bit arithmetic.
    weight = tl.load(weight_ptrs).to(tl.pointer_type(tl.bfloat16))
    cols = tl.arange(0, COLS)
    tiles = tl.cdiv(count, ROWS)
    span = tl.cdiv(tiles, CORES)
    first_tile = tl.program_id(0) * span
    for tile in range(first_tile, tl.minimum(first_tile + span, tiles)):
        for lane in tl.static_range(ROWS):
            row = tile * ROWS + lane
            hash_at = (row // HEADS) * HASH_STRIDE + HEAD_START + row % HEADS
            index = tl.load(hashes + hash_at, row < count, other=-1).to(tl.int64)
            local = tl.minimum(tl.maximum(index - vocab_start, 0), vocab_end - vocab_start - 1)
            valid_col = cols < WIDTH
            value = tl.load(weight + local * WIDTH + cols, (index >= 0) & valid_col, other=0)
            tl.store(output + row * WIDTH + cols, value.to(tl.float32), (row < count) & valid_col)


@triton.jit(do_not_specialize=["count"])
def _decode_engram_rows_kernel(
    hashes,
    weight0,
    weight1,
    weight2,
    weight3,
    out0,
    out1,
    out2,
    out3,
    count,
    LAYER_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    COLS: tl.constexpr,
    END0: tl.constexpr,
    END1: tl.constexpr,
    END2: tl.constexpr,
    END3: tl.constexpr,
    CORES: tl.constexpr,
    ROWS: tl.constexpr,
):
    layer = tl.program_id(1)
    if layer == 0:
        ptrs, output, end = weight0, out0, END0
    elif layer == 1:
        ptrs, output, end = weight1, out1, END1
    elif layer == 2:
        ptrs, output, end = weight2, out2, END2
    else:
        ptrs, output, end = weight3, out3, END3
    # A token prefix retains the full capture capacity between layers.
    _read_batched_bf16_rows(
        hashes + layer * LAYER_STRIDE, ptrs, output, 0, end, count, HEADS, 0, HEADS, WIDTH, COLS, CORES, ROWS
    )


def try_gather_decode_engram_rows(hashes, weight_ptrs, vocab_ends, outputs):
    """Gather four complete BF16 tables into the existing Decode graph inputs in one launch."""
    layers = 4
    if not (len(weight_ptrs) == len(vocab_ends) == len(outputs) == layers):
        return False
    if hashes.ndim != 3 or hashes.shape[0] != layers or hashes.dtype != torch.int32:
        return False
    _, tokens, heads = hashes.shape
    if hashes.stride(1) != heads or hashes.stride(2) != 1 or not heads or outputs[0].ndim != 3:
        return False
    width = outputs[0].shape[2]
    if not width or any(
        out.shape != (tokens, heads, width)
        or out.dtype != torch.float32
        or out.device != hashes.device
        or not out.is_contiguous()
        or ptrs.dtype != torch.int64
        or ptrs.device != hashes.device
        or not ptrs.numel()
        or end <= 0
        for out, ptrs, end in zip(outputs, weight_ptrs, vocab_ends, strict=True)
    ):
        return False
    if tokens:
        # Match the batched BF16 gather's four-row tiles. Keep the grid fixed
        # across speculative batch sizes so the token count stays dynamic.
        cores, rows_per_tile = 32, 4
        _decode_engram_rows_kernel[(cores, layers)](
            hashes,
            *weight_ptrs,
            *outputs,
            tokens * heads,
            hashes.stride(0),
            heads,
            width,
            triton.next_power_of_2(width),
            *vocab_ends,
            cores,
            rows_per_tile,
        )
    return True


@triton.jit
def _flash_engram_batched_bf16_kernel(
    hashes,
    weight_ptrs,
    output,
    vocab_start,
    vocab_end,
    count,
    HASH_STRIDE: tl.constexpr,
    HEAD_START: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    COLS: tl.constexpr,
    CORES: tl.constexpr,
    ROWS: tl.constexpr,
):
    _read_batched_bf16_rows(
        hashes,
        weight_ptrs,
        output,
        vocab_start,
        vocab_end,
        count,
        HASH_STRIDE,
        HEAD_START,
        HEADS,
        WIDTH,
        COLS,
        CORES,
        ROWS,
    )


@triton.jit
def _plan_mapped_row_reuse(
    hashes,
    keys,
    ordered,
    order,
    representatives,
    saved_reads,
    tokens,
    HASH_STRIDE: tl.constexpr,
    HEAD_START: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    PLAN_ROWS: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    block = tl.program_id(0)
    rows = block * PLAN_ROWS + tl.arange(0, PLAN_ROWS)
    valid_rows = rows < tokens
    key = tl.load(keys + rows, valid_rows, other=0)
    lower = tl.zeros((PLAN_ROWS,), dtype=tl.int32)
    upper = tl.full((PLAN_ROWS,), tokens, dtype=tl.int32)
    for _ in range(SEARCH_STEPS):
        middle = (lower + upper) // 2
        looking = valid_rows & (lower < upper)
        before_key = tl.load(ordered + middle, looking, other=0) < key
        lower = tl.where(looking & before_key, middle + 1, lower)
        upper = tl.where(looking & ~before_key, middle, upper)
    proposed_rows = tl.load(order + lower, valid_rows, other=0).to(tl.int32)
    matches = valid_rows & (proposed_rows != rows)
    positive = tl.zeros((PLAN_ROWS,), dtype=tl.int32)
    for first_head in range(0, HEADS, HEAD_TILE):
        heads = first_head + tl.arange(0, HEAD_TILE)
        active = valid_rows[:, None] & (heads[None, :] < HEADS)
        offsets = HEAD_START + heads[None, :]
        current = tl.load(hashes + rows[:, None] * HASH_STRIDE + offsets, active, other=-1)
        other = tl.load(hashes + proposed_rows[:, None] * HASH_STRIDE + offsets, active, other=-1)
        mismatched = tl.sum((current != other).to(tl.int32), axis=1)
        matches &= mismatched == 0
        positive += tl.sum((current >= 0).to(tl.int32), axis=1)
    tl.store(representatives + rows, tl.where(matches, proposed_rows, rows), valid_rows)
    tl.store(saved_reads + block, tl.sum(tl.where(matches, positive, 0), axis=0))


@triton.jit
def _should_reuse_mapped_rows(saved_reads, plans, min_saved_reads, PLAN_BLOCK: tl.constexpr):
    offsets = tl.arange(0, PLAN_BLOCK)
    return tl.sum(tl.load(saved_reads + offsets, offsets < plans, other=0), 0) >= min_saved_reads


@triton.jit
def _read_adaptive_mapped_rows(
    hashes,
    representatives,
    saved_reads,
    weight_ptrs,
    output,
    vocab_start,
    vocab_end,
    tokens,
    plans,
    min_saved_reads,
    HASH_STRIDE: tl.constexpr,
    HEAD_START: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    REUSE_COLS: tl.constexpr,
    DIRECT_COLS: tl.constexpr,
    CORES: tl.constexpr,
    ROWS_PER_TILE: tl.constexpr,
    PLAN_BLOCK: tl.constexpr,
):
    if _should_reuse_mapped_rows(saved_reads, plans, min_saved_reads, PLAN_BLOCK):
        weight = tl.load(weight_ptrs).to(tl.pointer_type(tl.bfloat16))
        columns = tl.arange(0, REUSE_COLS)
        span = tl.cdiv(tokens, CORES)
        start = tl.program_id(0) * span
        for token in range(start, tl.minimum(start + span, tokens)):
            representative = tl.load(representatives + token)
            if representative == token:
                for first_head in range(0, HEADS, HEAD_TILE):
                    for head_offset in tl.static_range(HEAD_TILE):
                        head = first_head + head_offset
                        if head < HEADS:
                            hash_id = tl.load(hashes + token * HASH_STRIDE + HEAD_START + head)
                            for first_column in range(0, WIDTH, REUSE_COLS):
                                column = first_column + columns
                                local = tl.minimum(
                                    tl.maximum(hash_id.to(tl.int64) - vocab_start, 0), vocab_end - vocab_start - 1
                                )
                                values = tl.load(
                                    weight + local * WIDTH + column,
                                    (hash_id >= 0) & (column < WIDTH),
                                    other=0,
                                )
                                offset = (token * HEADS + head) * WIDTH + column
                                tl.store(output + offset, values, column < WIDTH)
    else:
        _read_batched_bf16_rows(
            hashes,
            weight_ptrs,
            output,
            vocab_start,
            vocab_end,
            tokens * HEADS,
            HASH_STRIDE,
            HEAD_START,
            HEADS,
            WIDTH,
            DIRECT_COLS,
            CORES,
            ROWS_PER_TILE,
        )


@triton.jit
def _expand_mapped_reused_rows(
    output,
    representatives,
    saved_reads,
    tokens,
    plans,
    min_saved_reads,
    ROW_WIDTH: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    CORES: tl.constexpr,
    PLAN_BLOCK: tl.constexpr,
):
    if _should_reuse_mapped_rows(saved_reads, plans, min_saved_reads, PLAN_BLOCK):
        span = tl.cdiv(tokens, CORES)
        begin = tl.program_id(0) * span
        cols = tl.arange(0, BLOCK_WIDTH)
        for token in range(begin, tl.minimum(begin + span, tokens)):
            representative = tl.load(representatives + token)
            # A representative always maps to itself. Only duplicate rows are written here.
            if representative != token:
                for block in range(tl.cdiv(ROW_WIDTH, BLOCK_WIDTH)):
                    offset = block * BLOCK_WIDTH + cols
                    value = tl.load(output + representative * ROW_WIDTH + offset, offset < ROW_WIDTH, other=0)
                    tl.store(output + token * ROW_WIDTH + offset, value, offset < ROW_WIDTH)


def _plan_adaptive_mapped_rows(hashes, head_start, head_end):
    tokens = hashes.size(0)
    local_heads = head_end - head_start
    key = hashes[:, head_end - 1].contiguous()
    ordered, order = torch.sort(key)
    representatives = torch.empty(tokens, dtype=torch.int32, device=hashes.device)
    plans = triton.cdiv(tokens, _ENGRAM_REUSE_PLAN_ROWS)
    saved_reads = torch.empty(plans, dtype=torch.int32, device=hashes.device)
    # Sort one hash to find candidates; validate every local head before sharing
    # rows. Padded heads do not read the host table, so exclude them from savings.
    _plan_mapped_row_reuse[(plans,)](
        hashes,
        key,
        ordered,
        order,
        representatives,
        saved_reads,
        tokens,
        hashes.stride(0),
        head_start,
        local_heads,
        triton.next_power_of_2(min(local_heads, _ENGRAM_REUSE_HEAD_TILE)),
        _ENGRAM_REUSE_PLAN_ROWS,
        tokens.bit_length(),
    )
    return representatives, saved_reads


def _minimum_saved_mapped_reads(tokens, local_heads):
    # Charge fixed planning overhead and an allowance for copying reused rows in device memory.
    return _ENGRAM_REUSE_SETUP_READ_COST + triton.cdiv(3 * tokens * local_heads, 4)


def _gather_adaptive_mapped_rows(
    hashes,
    weight_ptrs,
    output,
    vocab_start,
    vocab_end,
    head_start,
    head_end,
    cores,
    rows_per_tile,
    vector_cores,
):
    tokens, local_heads, width = output.shape
    representatives, saved_reads = _plan_adaptive_mapped_rows(hashes, head_start, head_end)
    plans = saved_reads.numel()
    plan_block = triton.next_power_of_2(plans)
    min_saved_reads = _minimum_saved_mapped_reads(tokens, local_heads)
    _read_adaptive_mapped_rows[(cores,)](
        hashes,
        representatives,
        saved_reads,
        weight_ptrs,
        output,
        vocab_start,
        vocab_end,
        tokens,
        plans,
        min_saved_reads,
        hashes.stride(0),
        head_start,
        local_heads,
        width,
        min(local_heads, _ENGRAM_REUSE_HEAD_TILE),
        triton.next_power_of_2(min(width, _ENGRAM_REUSE_COLUMN_TILE)),
        triton.next_power_of_2(width),
        cores,
        rows_per_tile,
        plan_block,
    )
    expand_cores = min(tokens, vector_cores)
    _expand_mapped_reused_rows[(expand_cores,)](
        output,
        representatives,
        saved_reads,
        tokens,
        plans,
        min_saved_reads,
        local_heads * width,
        min(triton.next_power_of_2(local_heads * width), 4096),
        expand_cores,
        plan_block,
    )
    return output


def gather_flash_engram_rows(
    hashes,
    weight_ptrs,
    scale_ptrs,
    head_start,
    head_end,
    vocab_start,
    vocab_end,
    *,
    width,
    chunk_rows,
    contiguous_bf16,
    out=None,
    int8_group=0,
):
    """Gather BF16/FP8 rows or dequantize grouped INT8 host mappings to FP32."""
    from vllm_ascend.device.device_config import is_950
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    if int8_group is None or int8_group < 0 or (int8_group and width % int8_group):
        raise ValueError("HY4 INT8 Engram group size must divide the row width")
    if int8_group and (scale_ptrs is None or contiguous_bf16):
        raise ValueError("HY4 INT8 Engram requires mapped FP32 group scales and INT8 storage")
    tokens, local_heads = hashes.size(0), head_end - head_start
    shape = (tokens, local_heads, width)
    if out is None:
        out = torch.empty(shape, dtype=torch.float32, device=hashes.device)
    elif out.shape != shape or out.dtype != torch.float32 or out.device != hashes.device or not out.is_contiguous():
        raise ValueError("HY4 mapped Engram output must be a contiguous FP32 tensor on the hash device")
    output = out
    if output.numel():
        # Mapped gather kernels address adjacent hash columns with unit stride.
        if hashes.stride(-1) != 1:
            hashes = hashes.contiguous()
        if scale_ptrs is None and contiguous_bf16:
            init_device_properties_triton()
            count = tokens * local_heads
            rows_per_tile = 4
            vector_cores = get_vectorcore_num()
            cores = min(32, vector_cores, triton.cdiv(count, rows_per_tile))

            # Even ideal reuse leaves one token's host reads. Skip planning
            # when that upper bound cannot cover the estimated cost.
            max_saved_reads = (tokens - 1) * local_heads
            if max_saved_reads >= _minimum_saved_mapped_reads(tokens, local_heads) and is_950():
                return _gather_adaptive_mapped_rows(
                    hashes,
                    weight_ptrs,
                    output,
                    vocab_start,
                    vocab_end,
                    head_start,
                    head_end,
                    cores,
                    rows_per_tile,
                    vector_cores,
                )
            _flash_engram_batched_bf16_kernel[(cores,)](
                hashes,
                weight_ptrs,
                output,
                vocab_start,
                vocab_end,
                count,
                hashes.stride(0),
                head_start,
                local_heads,
                width,
                triton.next_power_of_2(width),
                cores,
                rows_per_tile,
            )
            return output

        host_uva_engram_gather(
            weight_ptrs,
            scale_ptrs,
            hashes,
            output,
            chunk_rows=chunk_rows,
            vocab_start=vocab_start,
            vocab_end=vocab_end,
            head_start=head_start,
            local_heads=local_heads,
            group_size=int8_group or 32,
            row_fp8=scale_ptrs is not None and not int8_group,
            clamp_ids=True,
            mask_shard=bool(int8_group),
        )
    return output


def fused_lookup_norm(source, hashes, gamma, epsilon, output_dtype):
    tokens, heads, width = source.shape
    output = torch.empty(source.shape, device=source.device, dtype=output_dtype)
    if tokens:
        layer_norm_fwd_npu(
            source.flatten(1),
            gamma.flatten(),
            None,
            epsilon,
            out=output.flatten(1),
            group_size=width,
            is_rms_norm=True,
            row_mask=hashes.contiguous(),
            rstd_mode="rsqrt",
            return_rstd=False,
        )
    return output


def apply_lookup_norm(rows, gamma, dtype, eps, *, inverse=None):
    tokens, heads, width = rows.shape
    output = torch.empty_like(rows, dtype=dtype)
    if tokens:
        layer_norm_fwd_npu(
            rows.flatten(1),
            gamma.flatten(),
            None,
            eps,
            out=output.flatten(1),
            group_size=width,
            is_rms_norm=True,
            inverse=None if inverse is None else inverse.reshape(tokens, heads),
            rstd_mode="corrected_reciprocal",
            return_rstd=False,
        )
    return output


@triton.jit
def _scatter_engram_rows(
    source,
    output0,
    output1,
    output2,
    output3,
    strides: tl.constexpr,
    N: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SOURCE_LAYER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    layer = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    value = tl.load(source + layer * SOURCE_LAYER + i, valid, other=0).to(tl.float32)
    token = i // (HEADS * DIM)
    head = (i // DIM) % HEADS
    channel = i % DIM
    if layer == 0:
        offset = token * strides[0][0] + head * strides[0][1] + channel * strides[0][2]
        tl.store(output0 + offset, value, valid)
    elif layer == 1:
        offset = token * strides[1][0] + head * strides[1][1] + channel * strides[1][2]
        tl.store(output1 + offset, value, valid)
    elif layer == 2:
        offset = token * strides[2][0] + head * strides[2][1] + channel * strides[2][2]
        tl.store(output2 + offset, value, valid)
    else:
        offset = token * strides[3][0] + head * strides[3][1] + channel * strides[3][2]
        tl.store(output3 + offset, value, valid)


def scatter_engram_rows(source, outputs):
    """Convert stacked BF16 NPU rows into existing FP32 graph buffers once.

    Returns False for unsupported layouts so callers retain their old copies.
    Performs no allocation, address-table upload, or device-to-host conversion.
    """
    # Ascend launch ABI requires explicit output pointer arguments. The current
    # HY4 model has four Engram layers; other layouts retain the original copies.
    if len(outputs) != 4 or source.ndim != 4 or not source.is_contiguous():
        return False
    if source.dtype != torch.bfloat16 or source.device.type != "npu":
        return False
    if source.shape[0] != len(outputs):
        return False
    shape = tuple(source.shape[1:])
    if any(tuple(out.shape) != shape or out.dtype != torch.float32 or out.device != source.device for out in outputs):
        return False
    # Outputs are distinct, persistent layer buffers owned by model_state.
    size = source[0].numel()
    if size:
        _scatter_engram_rows[(triton.cdiv(size, 256), len(outputs))](
            source,
            outputs[0],
            outputs[1],
            outputs[2],
            outputs[3],
            tuple(tuple(out.stride()) for out in outputs),
            size,
            shape[1],
            shape[2],
            source.stride(0),
            256,
        )
    return True
