# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent C8 attention metadata; query K/V never write target storage."""

from typing import NamedTuple

import torch
from vllm.triton_utils import HAS_TRITON
from vllm.utils.math_utils import cdiv

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.models.hy_v4_flash.dfly_attention import ATTENTION_BATCH_CHUNK

from .cache_config import mirror_specs, uses_c8_mirror


class DFlyAttentionMetadata(NamedTuple):
    """C8 gather state; query K/V stay temporary instead of writing target KV."""

    block_size: int
    block_table: torch.Tensor
    indices: torch.Tensor
    query_positions: torch.Tensor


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
    return result.masked_fill(~active[:, None, None], -1).to(torch.int32)


def _extract_group_table_widths(block_tables) -> list[int]:
    if block_tables is None:
        return []
    tables = getattr(block_tables, "block_tables", None)
    if tables is not None:
        return [int(getattr(table, "gpu", table).shape[1]) for table in tables]
    input_tables = getattr(block_tables, "input_block_tables", None)
    if input_tables is not None:
        return [int(table.shape[1]) for table in input_tables]
    return []


class DFlyAttentionMetadataBuilder:
    def __init__(self, draft, kv_layers, capacity, model_config, device):
        self.config = draft.config
        self.layer_names = tuple(layer.self_attn.layer_name for layer in draft.layers)
        self.kv_layers = kv_layers
        self.query_capacity = capacity
        self.model_config = model_config
        self.num_query_per_req = draft.query_width
        self.device = device
        self.target_block_table_widths: dict[str, int] = {}
        self._default_block_table_width: int | None = None
        self.query_block_tables: tuple[torch.Tensor, ...] | None = None
        self.query_indices_buffer: torch.Tensor | None = None
        self.query_indices: tuple[torch.Tensor, ...] | None = None

    def bind_target_block_tables(self, block_tables, kv_cache_config=None, target_attn_groups=None) -> None:
        widths = _extract_group_table_widths(block_tables)
        if not widths:
            return
        self.target_block_table_widths.clear()
        for gid, group in enumerate(getattr(kv_cache_config, "kv_cache_groups", None) or ()):
            if gid < len(widths):
                for name in getattr(group, "layer_names", ()):
                    self.target_block_table_widths[name] = widths[gid]
        for gid, entry in enumerate(target_attn_groups or ()):
            if gid < len(widths):
                groups = (entry,) if hasattr(entry, "layer_names") else entry
                for group in groups:
                    for name in getattr(group, "layer_names", ()):
                        self.target_block_table_widths.setdefault(name, widths[gid])
        self._default_block_table_width = widths[0] if len(widths) == 1 else None
        self.query_block_tables = None

    def _resolve_table_width(self, source, target_metadata=None) -> int:
        width = self.target_block_table_widths.get(source.layer_name, self._default_block_table_width)
        if width is not None:
            return width
        if target_metadata is not None and source.layer_name in target_metadata:
            target = target_metadata[source.layer_name]
            current = getattr(target, "block_table_tensor", None)
            if current is None:
                current = getattr(target, "block_table", None)
            if current is not None:
                return int(current.shape[1])
        max_len = self.model_config if isinstance(self.model_config, int) else self.model_config.max_model_len
        return cdiv(max_len, source.kv_cache.shape[2])

    def init_attention_buffers(self, target_metadata=None) -> None:
        if self.query_block_tables is None:
            self.query_block_tables = tuple(
                torch.zeros(
                    (self.query_capacity, self._resolve_table_width(source, target_metadata)),
                    dtype=torch.int32,
                    device=self.device,
                )
                for source in self.kv_layers
            )
        if self.query_indices_buffer is None:
            candidates = self.config.target_index_topk + (self.config.context_local_window or 0)
            out_width = candidates + self.num_query_per_req
            self.query_indices_buffer = torch.full(
                (len(self.kv_layers), self.query_capacity * self.num_query_per_req, out_width),
                -1,
                dtype=torch.int32,
                device=self.device,
            )
            self.query_indices = tuple(
                layer_buf.view(self.query_capacity, self.num_query_per_req, out_width)
                for layer_buf in self.query_indices_buffer
            )

    def build(
        self,
        positions,
        snapshots,
        layer_snapshot_slots,
        target_metadata,
        active,
        source_rows,
        anchors,
        num_reqs,
        batch,
    ):
        """Update persistent C8 metadata before either eager execution or replay.

        Unlike upstream MLA, DFlyAttention gathers history and concatenates
        temporary query K/V. It must not create writable slots into target KV.
        Native attention lengths are bounded by the fixed candidate width and
        are computed from these indices, not by a captured host max_seq_len.
        """
        self.init_attention_buffers(target_metadata)
        assert (
            self.query_block_tables is not None
            and self.query_indices_buffer is not None
            and self.query_indices is not None
        )
        self._prepare_reuse_indices(snapshots, layer_snapshot_slots, active, source_rows, anchors, num_reqs, batch)
        query_positions = positions[: batch * self.num_query_per_req].view(batch, self.num_query_per_req)
        metadata = {}
        for layer_name, source, table, indices in zip(
            self.layer_names,
            self.kv_layers,
            self.query_block_tables,
            self.query_indices,
            strict=True,
        ):
            current = None
            if num_reqs:
                target = target_metadata[source.layer_name]
                current = getattr(target, "block_table_tensor", None)
                if current is None:
                    current = target.block_table
            self._prepare_block_table(table, current, num_reqs, batch)
            metadata[layer_name] = DFlyAttentionMetadata(
                source.kv_cache.shape[2], table[:batch], indices[:batch], query_positions
            )
        return metadata

    @staticmethod
    def _prepare_block_table(table: torch.Tensor, current: torch.Tensor | None, num_reqs: int, batch: int) -> None:
        # Active request slots are overwritten below. Clear only replay padding
        # so stale rows from a larger preceding batch cannot enter the graph.
        if num_reqs < batch:
            table[num_reqs:batch].zero_()
        if num_reqs:
            assert current is not None
            columns = min(table.shape[1], current.shape[1])
            table[:num_reqs, :columns].copy_(current[:num_reqs, :columns])
            if columns < table.shape[1]:
                table[:num_reqs, columns:].zero_()

    def _prepare_reuse_indices(
        self,
        snapshots: torch.Tensor,
        layer_snapshot_slots: torch.Tensor,
        active: torch.Tensor,
        source_rows: torch.Tensor,
        anchors: torch.Tensor,
        num_reqs: int,
        batch: int,
    ) -> None:
        assert self.query_indices_buffer is not None and self.query_indices is not None
        if not self.layer_names or batch <= 0:
            return
        window = self.config.context_local_window or 0
        width = self.num_query_per_req
        if num_reqs < batch:
            self.query_indices_buffer[:, num_reqs * width : batch * width].fill_(-1)
        if not num_reqs:
            return
        if HAS_TRITON and self.device.type == "npu":
            from vllm.models.hy_v4.common.dfly_inputs import build_dfly_reuse_indices

            build_dfly_reuse_indices(
                self.query_indices_buffer,
                snapshots,
                layer_snapshot_slots,
                active,
                source_rows,
                anchors,
                self.config.target_index_topk,
                window,
                width,
                num_reqs,
            )
            return
        slots = layer_snapshot_slots.tolist()
        for slot, indices in zip(slots, self.query_indices, strict=True):
            selected = build_reuse_indices(
                snapshots[slot, source_rows[:num_reqs]],
                anchors[:num_reqs],
                width,
                window,
                active[:num_reqs],
            )
            indices[:num_reqs].copy_(selected)


def prepare_scratch_storage(config, sources, device):
    """Expose fixed scratch bytes to normal load/profile memory accounting.

    Core's builder models bytes_per_block * num_blocks, not a fixed intercept.
    Allocate only that fixed workspace while the draft loads. The native target
    allocator clears dfly_c8_cache before replacing it with its combined
    [target mirror | scratch] allocation, so these bytes are never double-owned.
    Per-block mirror bytes are accounted by DFlyKVCacheConfigBuilder instead.
    Explicit KV budgets retain Core semantics: fixed workspaces are model memory,
    while the KV budget covers target pages and their per-block mirrors.
    """
    if not uses_c8_mirror(config):
        return
    sources = {source.layer_name: source for source in sources}
    specs = {
        name: layer_config.spec
        for name, source in sources.items()
        if (layer_config := source.get_kv_cache_config(config)) is not None
    }
    mirrors = mirror_specs(config, specs)
    width = config.speculative_config.num_speculative_tokens + 1
    pages = min(
        ATTENTION_BATCH_CHUNK,
        config.scheduler_config.max_num_seqs,
        config.scheduler_config.max_num_batched_tokens // width,
    )
    for name, source in sources.items():
        if name not in mirrors:
            continue
        if not callable(getattr(source, "allocate_dfly_c8_cache", None)):
            raise ValueError("Packed C8 DFly requires a target mirror allocator")
        source.dfly_c8_scratch_pages = pages
        source.dfly_c8_cache = torch.empty(
            (pages * mirrors[name].block_size, C8_ROW_BYTES), dtype=torch.uint8, device=device
        )
