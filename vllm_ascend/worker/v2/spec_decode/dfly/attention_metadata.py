# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent target page tables, sparse indices and optional draft slots."""

from typing import NamedTuple

import torch
from vllm.utils.math_utils import cdiv

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.ops.triton.hy_v4_flash.prepare_draft_c8_metadata import try_prepare_draft_c8_metadata


class DFlyAttentionMetadata(NamedTuple):
    """Target page mapping with writable slots for local packed C8 only."""

    block_size: int
    block_table: torch.Tensor
    indices: torch.Tensor
    query_positions: torch.Tensor
    query_slots: torch.Tensor | None = None


def can_share_target_kv(config, device):
    """Only local packed caches can host speculative writes."""
    if (
        device.type != "npu"
        or not is_950()
        or config.kv_transfer_config is not None
        or config.attention_config.hisparse_config is not None
        or config.cache_config.cache_dtype != "fp8"
    ):
        return False
    layout = config.cache_config.get_resolved_kv_cache_layout()
    return layout.is_layer_compact and layout.is_block_compact and KVPPConfig.from_vllm_config(config).size == 1


def build_reuse_indices(target_rows, anchor, width, window, active):
    """Combine the target's recalled history with the causal draft block."""
    starts = anchor[:, None] - window
    history = target_rows.masked_fill((target_rows < 0) | (target_rows >= starts), -1)
    batch = target_rows.shape[0]
    local = starts + torch.arange(window, device=anchor.device)
    offsets = torch.arange(width, device=anchor.device)
    positions = anchor[:, None] + offsets
    query = positions[:, None, :].expand(batch, width, width)
    query = query.masked_fill(offsets[None, :] > offsets[:, None], -1)
    result = torch.cat(
        (
            history[:, None, :].expand(-1, width, -1),
            local.clamp_min(-1)[:, None, :].expand(-1, width, -1),
            query,
        ),
        dim=-1,
    )
    return result.masked_fill(~active[:, None, None], -1)


class DFlyAttentionMetadataBuilder:
    def __init__(self, draft, kv_layers, capacity, max_model_len, device, *, share_target_kv=False):
        self.config = draft.config
        self.layer_names = tuple(layer.self_attn.layer_name for layer in draft.layers)
        self.kv_layers = kv_layers
        self.query_capacity = capacity
        self.max_model_len = max_model_len
        self.num_query_per_req = draft.query_width
        self.device = device
        self.share_target_kv = share_target_kv
        self.max_model_len_device = (
            torch.tensor(max_model_len, dtype=torch.int32, device=device) if share_target_kv else None
        )
        self.query_slots: tuple[torch.Tensor | None, ...] = ()
        self.query_block_tables: tuple[torch.Tensor, ...] | None = None
        self.query_indices: tuple[torch.Tensor, ...] | None = None

    def _init_attention_buffers(self):
        if self.query_block_tables is not None:
            return
        self.query_block_tables = tuple(
            torch.zeros(
                (self.query_capacity, cdiv(self.max_model_len, source.kv_cache.shape[2])),
                dtype=torch.int32,
                device=self.device,
            )
            for source in self.kv_layers
        )
        candidates = self.config.target_index_topk + (self.config.context_local_window or 0)
        self.query_indices = tuple(
            torch.full(
                (self.query_capacity, self.num_query_per_req, candidates + self.num_query_per_req),
                -1,
                dtype=torch.int64,
                device=self.device,
            )
            for _ in self.kv_layers
        )
        self.query_slots = tuple(
            torch.empty((self.query_capacity, self.num_query_per_req), dtype=torch.int64, device=self.device)
            if self.share_target_kv
            and source.kv_storage_width == C8_ROW_BYTES
            and source.kv_cache.dtype == torch.uint8
            and source.kv_cache.shape[1] == 1
            and source.kv_cache.shape[-1] == source.cache_width
            and source.cache_width >= C8_ROW_BYTES
            and source.cache_width % 4 == 0
            and source.kv_cache.storage_offset() % 4 == 0
            and source.kv_cache.is_contiguous()
            else None
            for source in self.kv_layers
        )

    def build(self, positions, snapshots, target_metadata, active, source_rows, anchors, num_reqs, batch):
        """Update sparse indices and slots before either eager execution or replay."""
        self._init_attention_buffers()
        assert self.query_block_tables is not None and self.query_indices is not None
        positions = positions[: batch * self.num_query_per_req].view(batch, self.num_query_per_req)
        metadata = {}
        for layer_name, snapshot, source, table, indices, slots in zip(
            self.layer_names,
            snapshots,
            self.kv_layers,
            self.query_block_tables,
            self.query_indices,
            self.query_slots,
            strict=True,
        ):
            current = None
            if num_reqs:
                target = target_metadata[source.layer_name]
                current = getattr(target, "block_table_tensor", None)
                if current is None:
                    current = target.block_table
            self._prepare_layer_metadata(
                snapshot, current, table, indices, active, source_rows, anchors, num_reqs, batch
            )
            block_size = source.kv_cache.shape[2]
            query_slots = None
            if slots is not None and self.num_query_per_req <= block_size and batch:
                # The paired vLLM helper masks inactive requests and the null block.
                from vllm.models.hy_v4.common.dfly_inputs import write_dfly_query_slots

                assert self.max_model_len_device is not None
                query_slots = slots[:batch]
                write_dfly_query_slots(
                    query_slots.flatten(),
                    positions.flatten(),
                    active,
                    table[:batch],
                    block_size,
                    self.max_model_len_device,
                    self.num_query_per_req,
                    batch,
                )
            metadata[layer_name] = DFlyAttentionMetadata(
                block_size, table[:batch], indices[:batch], positions, query_slots
            )
        return metadata

    def _prepare_layer_metadata(self, snapshot, current, table, indices, active, source_rows, anchors, num_reqs, batch):
        window = self.config.context_local_window or 0
        if num_reqs and self.device.type == "npu":
            if try_prepare_draft_c8_metadata(
                snapshot,
                current,
                table,
                indices,
                active,
                source_rows,
                anchors,
                num_reqs,
                batch,
                window,
            ):
                return

        # Active request slots are overwritten below. Clear only replay padding
        # so stale rows from a larger preceding batch cannot enter the graph.
        if num_reqs < batch:
            table[num_reqs:batch].zero_()
            indices[num_reqs:batch].fill_(-1)
        if num_reqs:
            table[:num_reqs].copy_(current[:num_reqs, : table.shape[1]])
            selected = build_reuse_indices(
                snapshot[source_rows[:num_reqs]],
                anchors[:num_reqs],
                self.num_query_per_req,
                window,
                active[:num_reqs],
            )
            indices[:num_reqs].copy_(selected)
