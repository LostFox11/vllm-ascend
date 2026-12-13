# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind the draft to target KV and Top-K snapshots through the reuse interface."""

from contextlib import contextmanager

import torch

from vllm_ascend.models.hy_v4_flash.dfly import target_attention_layers

from .attention_metadata import DFlyAttentionMetadataBuilder, prepare_scratch_storage


class AscendDFlyTargetReuse:
    def __init__(self, target_model, draft, config, max_num_tokens, capacity, device):
        self.target, self.index_layers, self.kv_layers = target_attention_layers(target_model, draft.config)
        unique_index_layers = tuple(dict.fromkeys(self.index_layers))
        self._unique_index_layers = unique_index_layers
        self.snapshots = torch.empty(
            (len(unique_index_layers), max_num_tokens, draft.config.target_index_topk),
            dtype=torch.int64,
            device=device,
        )
        slot_by_layer = {}
        for slot, attn in enumerate(unique_index_layers):
            attn.topk_snapshot = self.snapshots[slot]
            slot_by_layer[attn] = slot
        self.layer_snapshot_slots = torch.tensor(
            [slot_by_layer[attn] for attn in self.index_layers], dtype=torch.int32, device=device
        )
        prepare_scratch_storage(config, self.kv_layers, device)
        for layer, source in zip(draft.layers, self.kv_layers, strict=True):
            layer.self_attn.bind_target(source)
        self.builder = DFlyAttentionMetadataBuilder(draft, self.kv_layers, capacity, config.model_config, device)
        self.metadata = {}
        self.target_metadata = None
        self.num_reqs = 0
        self.positions = None

    def bind_target_block_tables(self, block_tables, kv_cache_config=None, target_attn_groups=None) -> None:
        self.builder.bind_target_block_tables(block_tables, kv_cache_config, target_attn_groups)

    @contextmanager
    def use_target_metadata(self, metadata):
        previous = self.target_metadata
        self.target_metadata = metadata
        try:
            yield
        finally:
            self.target_metadata = previous

    def prepare_query(self, num_reqs, positions):
        self.num_reqs = num_reqs
        self.positions = positions

    def validate_storage(self):
        for source in self.kv_layers:
            if source.kv_cache.numel() == 0 or source.kv_cache.ndim != 4:
                raise ValueError("DFly requires allocated paged target KV storage")
        self.builder.init_attention_buffers(self.target_metadata)

    def _sync_snapshots(self) -> torch.Tensor:
        for slot, attn in enumerate(self._unique_index_layers):
            current = attn.topk_snapshot
            assert current is not None
            target_view = self.snapshots[slot]
            if current.data_ptr() != target_view.data_ptr() or current.stride() != target_view.stride():
                target_view.copy_(current)
        return self.snapshots

    def update_indices(self, active, source_rows, anchors, batch):
        self.metadata = self.builder.build(
            self.positions,
            self._sync_snapshots(),
            self.layer_snapshot_slots,
            self.target_metadata,
            active,
            source_rows,
            anchors,
            self.num_reqs,
            batch,
        )
