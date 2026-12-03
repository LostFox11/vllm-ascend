# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _map_to_physical_kernel(
    topk_ids_ptr,
    routing_table_ptr,
    physical_ids_ptr,
    num_logical_experts,
    numel,
    topk,
    routing_table_rows,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel

    logical_id = tl.load(topk_ids_ptr + offsets, mask=mask, other=-1).to(tl.int64)
    valid_logical_id = (logical_id >= 0) & (logical_id < num_logical_experts)
    safe_logical_id = tl.where(valid_logical_id, logical_id, 0)

    token_idx = offsets // topk
    routing_row = token_idx % routing_table_rows
    routing_index = routing_row * num_logical_experts + safe_logical_id
    physical_id = tl.load(
        routing_table_ptr + routing_index,
        mask=mask & valid_logical_id,
        other=-1,
    )
    tl.store(physical_ids_ptr + offsets, physical_id, mask=mask)


@triton.jit
def _map_single_replica_kernel(ids, table, output, numel, EXPERTS: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    logical = tl.load(ids + offsets, mask=offsets < numel, other=-1)
    valid = (logical >= 0) & (logical < EXPERTS)
    permutation = tl.load(table + tl.arange(0, EXPERTS))
    physical = tl.gather(permutation, tl.where(valid, logical, 0).to(tl.int32), axis=0)
    tl.store(output + offsets, tl.where(valid, physical, -1), mask=offsets < numel)


@triton.jit
def _record_expert_tokens_kernel(
    expert_tokens_ptr,
    expert_load_ptr,
    record_enabled_ptr,
    num_local_experts,
    local_expert_start,
    group_list_type: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK_SIZE)
    if tl.load(record_enabled_ptr) != 0:
        mask = offsets < num_local_experts
        current = tl.load(expert_tokens_ptr + offsets, mask=mask, other=0)
        if group_list_type == 1:
            local_load = current
        else:
            previous_offset = tl.maximum(offsets - 1, 0)
            previous = tl.load(expert_tokens_ptr + previous_offset, mask=mask & (offsets > 0), other=0)
            local_load = current - previous
        load_offsets = local_expert_start + offsets
        previous_load = tl.load(expert_load_ptr + load_offsets, mask=mask, other=0)
        tl.store(expert_load_ptr + load_offsets, previous_load + local_load, mask=mask)


@triton.jit
def _add_layer(counts, loads, start, kind: tl.constexpr, n: tl.constexpr):
    i = tl.arange(0, n)
    value = tl.load(counts + i)
    if kind == 0:
        value -= tl.load(counts + tl.maximum(i - 1, 0), mask=i > 0, other=0)
    target = loads + start + i
    tl.store(target, tl.load(target) + value)


@triton.jit
def _record_layers_kernel(
    c0,
    d0,
    c1,
    d1,
    c2,
    d2,
    c3,
    d3,
    c4,
    d4,
    c5,
    d5,
    c6,
    d6,
    c7,
    d7,
    enabled,
    start,
    kind: tl.constexpr,
    n: tl.constexpr,
    layers: tl.constexpr,
):
    if tl.load(enabled) != 0:
        _add_layer(c0, d0, start, kind, n)
        if layers > 1:
            _add_layer(c1, d1, start, kind, n)
        if layers > 2:
            _add_layer(c2, d2, start, kind, n)
        if layers > 3:
            _add_layer(c3, d3, start, kind, n)
        if layers > 4:
            _add_layer(c4, d4, start, kind, n)
        if layers > 5:
            _add_layer(c5, d5, start, kind, n)
        if layers > 6:
            _add_layer(c6, d6, start, kind, n)
        if layers > 7:
            _add_layer(c7, d7, start, kind, n)


def record_decode_layers(records):
    count, load, enabled, kind, start = records[0]
    pairs = [record[:2] for record in records]
    pairs.extend([(count, load)] * (8 - len(pairs)))
    pointers = [tensor for pair in pairs for tensor in pair]
    _record_layers_kernel[(1,)](*pointers, enabled, start, kind, count.numel(), len(records))


def map_to_physical_triton(
    topk_ids: torch.Tensor,
    expert_replica_routing_table: torch.Tensor,
) -> torch.Tensor:
    """Map logical IDs to physical IDs without collecting expert load."""
    if topk_ids.numel() == 0:
        return topk_ids

    topk_ids = topk_ids.contiguous()
    physical_ids = torch.empty_like(topk_ids)
    numel = topk_ids.numel()
    # HY4's 512-entry permutation fits in vector-local memory.
    if expert_replica_routing_table.shape == (1, 512):
        # Decode graph buckets can contain only a few dozen routed IDs.
        block = min(1024, max(32, triton.next_power_of_2(numel)))
        _map_single_replica_kernel[(triton.cdiv(numel, block),)](
            topk_ids, expert_replica_routing_table, physical_ids, numel, 512, block
        )
        return physical_ids
    grid = lambda meta: (triton.cdiv(numel, meta["BLOCK_SIZE"]),)
    _map_to_physical_kernel[grid](
        topk_ids,
        expert_replica_routing_table,
        physical_ids,
        expert_replica_routing_table.shape[1],
        numel,
        topk_ids.shape[1],
        expert_replica_routing_table.shape[0],
        BLOCK_SIZE=256,
    )
    return physical_ids


def record_expert_tokens_triton(
    expert_tokens: torch.Tensor,
    expert_load_view: torch.Tensor,
    record_enabled: torch.Tensor,
    group_list_type: int,
    local_expert_start: int,
) -> None:
    """Accumulate operator-provided local counts when collection is enabled."""
    num_local_experts = expert_tokens.numel()
    if num_local_experts == 0:
        return
    _record_expert_tokens_kernel[(1,)](
        expert_tokens,
        expert_load_view,
        record_enabled,
        num_local_experts,
        local_expert_start,
        group_list_type=group_list_type,
        BLOCK_SIZE=triton.next_power_of_2(num_local_experts),
    )
