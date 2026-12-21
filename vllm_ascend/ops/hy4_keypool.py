
"""HY4 Prefill adapters for the A5 KeyPool and native PKI operators."""
from functools import lru_cache
import os

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)


def keypool_enabled():
    return os.getenv("VLLM_ASCEND_HY4_KEYPOOL", "0") == "1"


def pki_enabled():
    return os.getenv("VLLM_ASCEND_HY4_PKI", "0") == "1"


def pool_complete_groups(raw, wk, gate, ape):
    """Pool complete (already assembled) groups, leaving RMSNorm and RoPE to HY4."""
    groups, ratio, width = raw.shape
    assert ratio == 4 and width == 128
    assert wk.shape == gate.shape == (128, 128)
    hidden = raw.reshape(1, groups * ratio, width).float().contiguous()
    pooled = torch.ops._C_ascend.npu_hy4_key_pool(
        hidden, wk.contiguous(), gate.contiguous(), ape.contiguous()
    )
    logger.info_once("HY4 Prefill uses native cache-free FP32 KeyPool for complete pooled keys.")
    return pooled.reshape(groups, width)


@lru_cache(maxsize=1024)
def _pki_metadata(device, stream_handle, rows, groups, tail):
    tails = torch.full((1,), tail, dtype=torch.int32, device=device)
    return torch.ops._C_ascend.npu_hy4_pool_key_indexer_metadata(tails, rows, groups)


def supports_prefill_pki(query, rows, visible, pool_rows, *, tp_shard, ratio, budget):
    from vllm_ascend.device.device_config import is_950

    return (
        pki_enabled()
        and is_950()
        and not tp_shard
        and ratio == 4
        and budget == 511
        and query.shape[-2:] == (16, 128)
        and 1 <= rows <= 8192
        and rows <= visible
        and 0 <= visible // ratio <= min(65536, pool_rows)
    )


def pool_key_indices(query, weights, packed_pool, visible, ratio, topk):
    import torch_npu

    rows, _, width = query[0].shape
    complete, tail = divmod(visible, ratio)
    q, q_scale = query
    k, k_scale = packed_pool
    stream = torch.npu.current_stream(q.device)
    plan = _pki_metadata(q.device, stream.npu_stream, rows, complete, tail)
    # Preserve the PR #78 dense ABI: the table is unused, and an empty
    # key uses a one-pool placeholder with mode bit 10 set.
    mode = ratio
    q = q.unsqueeze(0)
    q_scale = q_scale.float().contiguous().unsqueeze(0)
    if complete:
        k = k[:complete].reshape(1, complete, 1, width)
        k_scale = k_scale[:complete].float().contiguous().reshape(1, complete, 1)
    else:
        mode |= 1 << 10
        k = q.new_empty((1, 1, 1, width))
        k_scale = q_scale.new_empty((1, 1, 1))
    table = torch.empty((1, 1), dtype=torch.int32, device=q.device)

    def nd(tensor):
        return tensor if torch_npu.get_npu_format(tensor) == 2 else torch_npu.npu_format_cast(tensor, 2)

    indices, _ = torch.ops._C_ascend.npu_hy4_pool_key_indexer(
        nd(q), nd(k), nd(weights.float().contiguous().unsqueeze(0)),
        nd(q_scale), nd(k_scale), table, nd(plan), mode, topk,
    )
    logger.info_once("HY4 Prefill uses native AscendC PoolKeyIndexer and metadata.")
    return indices.reshape(rows, topk)
