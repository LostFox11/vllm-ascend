# SPDX-License-Identifier: Apache-2.0
"""Host metadata for mask-free, single-query MLA FIA tasks."""

from bisect import bisect_right
from dataclasses import dataclass
from typing import NamedTuple

import torch

from .cache import CompactKV as CompactFIAKV
from .cache import compact_kv_rows as compact_fia_rows

__all__ = ["CompactFIAKV", "FIALengthProvider", "PackedC8KV", "compact_fia_rows"]


class PackedC8KV(NamedTuple):
    """Stable-packed BF16 [query, candidate, 576] KV with its invalid mask."""

    values: torch.Tensor
    mask: torch.Tensor


@dataclass(frozen=True, eq=False)
class FIALengthProvider:
    # Each captured call owns a provider, including repeated calls in one layer.
    layer_name: str
    row_start: int
    rows: int
    capacity: int
    window: int | None
    ratio: int = 4
    budget: int = 511
    graph_queries: int | None = None

    def _visible_positions(self, meta):
        """Yield the last visible KV position for each row; padding has no history."""
        rows = range(self.row_start, self.row_start + self.rows)
        if self.graph_queries is not None:
            for row in rows:
                request, offset = divmod(row, self.graph_queries)
                yield meta.seq_lens[request] - self.graph_queries + offset if request < len(meta.seq_lens) else -1
            return

        starts = meta.query_start_loc
        request = bisect_right(starts, self.row_start) - 1
        for row in rows:
            while request + 1 < len(starts) and row >= starts[request + 1]:
                request += 1
            if 0 <= request < len(meta.seq_lens) and request + 1 < len(starts):
                yield meta.seq_lens[request] - (starts[request + 1] - row)
            else:
                yield -1

    def resolve(self, context):
        meta = context[self.layer_name] if isinstance(context, dict) else context
        lengths = []
        for visible in self._visible_positions(meta):
            if self.window is not None:
                length = min(visible + 1, self.window)
            elif visible // self.ratio > self.budget:
                length = self.budget * self.ratio + visible % self.ratio + 1
            else:
                length = visible + 1
            lengths.append(max(1, min(length, self.capacity)))
        return {"actual_seq_kvlen": lengths}
