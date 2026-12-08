# SPDX-License-Identifier: Apache-2.0
"""Optional direct-paged HY4 C8 prefill; retain the CANN path for other inputs."""

from functools import lru_cache

import torch

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.device_config import is_950


def supports(query, cache, table, block_size, seq_len, sink, compact_prefix=0, *, full_history=False):
    """Shared predicate for skipping the asynchronous pack and selecting attention."""
    return (
        query.device.type == "npu"
        and is_950()
        and get_ascend_config().enable_sparse_prefill_catlass
        and query.dtype == torch.bfloat16
        and full_history
        and query.ndim == 3
        and query.shape[1:] == (32, 576)
        and query.shape[0] >= 2048
        and seq_len - query.shape[0] >= 2048
        and not compact_prefix
        and block_size in (64, 128)
        and cache.dtype == torch.uint8
        and cache.ndim == 2
        and cache.is_contiguous()
        and cache.shape[0] % block_size == 0
        and cache.shape[1] >= 656
        and cache.shape[1] % 4 == 0
        and cache.storage_offset() % 4 == 0
        and cache.device == query.device
        and table.ndim == 1
        and table.dtype == torch.int32
        and table.is_contiguous()
        and table.device == query.device
        and 0 < (seq_len + 63) // 64 <= 4096
        and (seq_len + block_size - 1) // block_size <= table.numel()
        and sink.shape == (32,)
        and sink.dtype == torch.float32
        and sink.device == query.device
    )


@lru_cache(maxsize=32)
def _lengths(device, rows, seq_len):
    return (
        torch.tensor([0, rows], dtype=torch.int32, device=device),
        torch.tensor([seq_len], dtype=torch.int32, device=device),
    )


def attend(query, cache, table, selected, seq_len, sink, scale, block_size=64):
    from .sparse_catlass_kernel import _run_quant_mode2

    pages = (seq_len + 63) // 64
    if block_size == 128:
        physical = table[: (seq_len + 127) // 128]
        table = torch.stack((physical * 2, physical * 2 + 1), dim=-1).flatten()
    offsets, lengths = _lengths(query.device, query.shape[0], seq_len)
    result, _ = _run_quant_mode2(
        query.contiguous(),
        cache.view(-1, 64, 1, cache.shape[-1]),
        selected.to(torch.int32).unsqueeze(1).contiguous(),
        table[:pages].view(1, -1),
        offsets,
        None,
        lengths,
        None,
        sink.contiguous(),
        scale,
        0,
        False,
        host_query_offsets=[0, query.shape[0]],
        full_history=True,
    )
    return result
