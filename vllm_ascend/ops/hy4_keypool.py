"""HY4 Prefill and Decode adapters for the A5 KeyPool and native PKI operators."""

import os
from functools import lru_cache

import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.logger import init_logger_ascend

logger = init_logger_ascend(__name__)


def keypool_enabled():
    return os.getenv("VLLM_ASCEND_HY4_KEYPOOL", "0") == "1"


def pki_enabled():
    return os.getenv("VLLM_ASCEND_HY4_PKI", "0") == "1"


def pool_complete_groups(raw, wk, gate, ape, *, gamma=None, eps=1e-6):
    """Keep FP32 for Prefill's fused RoPE path and fuse RMSNorm for BF16 Decode."""
    groups, ratio, width = raw.shape
    assert ratio == 4 and width == 128
    assert wk.shape == gate.shape == (128, 128)
    hidden = raw.reshape(1, groups * ratio, width).float().contiguous()
    pooled = torch.ops._C_ascend.npu_hy4_key_pool(
        hidden, wk.contiguous(), gate.contiguous(), ape.contiguous(), gamma, eps
    )
    if gamma is None:
        logger.info_once("HY4 Prefill uses native FP32 KeyPool.")
    else:
        logger.info_once("HY4 Decode uses native KeyPool with RMSNorm.")
    return pooled.reshape(groups, width)


@lru_cache(maxsize=1024)
def _pki_metadata(device, stream_handle, rows, groups, tail):
    tails = torch.full((1,), tail, dtype=torch.int32, device=device)
    return torch.ops._C_ascend.npu_hy4_pool_key_indexer_metadata(tails, rows, groups)


def _supports_pki_schedule(device, rows, pools):
    # Split reductions in the general and partial-wave plans synchronize 32
    # core groups. On smaller devices, keep short histories, unsplit batches
    # and complete Prefill waves (32 groups of eight rows).
    if pools < 2048 or 16 < rows <= 256 or rows % 256 == 0:
        return True
    return torch.npu.get_device_properties(device).cube_core_num >= 32


def supports_prefill_pki(query, rows, visible, pool_rows, *, tp_shard, ratio, budget):
    return (
        pki_enabled()
        and is_950()
        and not tp_shard
        and (ratio, budget) == (4, 511)
        and query.shape[-2:] == (16, 128)
        and 1 <= rows <= min(8192, visible)
        and visible // ratio <= min(65536, pool_rows)
        and _supports_pki_schedule(query.device, rows, visible // ratio)
    )


def pki_nd(tensor):
    import torch_npu

    return tensor if torch_npu.get_npu_format(tensor) == 2 else torch_npu.npu_format_cast(tensor, 2)


def pool_key_indices(query, weights, packed_pool, visible, ratio, topk):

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

    indices, _ = torch.ops._C_ascend.npu_hy4_pool_key_indexer(
        pki_nd(q),
        pki_nd(k),
        pki_nd(weights.float().contiguous().unsqueeze(0)),
        pki_nd(q_scale),
        pki_nd(k_scale),
        table,
        pki_nd(plan),
        mode,
        topk,
    )
    logger.info_once("HY4 Prefill uses native AscendC PoolKeyIndexer and metadata.")
    return indices.reshape(rows, topk)


def supports_decode_keypool(raw, projection, ape, gamma):
    return (
        keypool_enabled()
        and 0 < raw.shape[0] <= (2**32 - 1) // (4 * 128)
        and raw.shape[1:] == (4, 128)
        and raw.dtype == torch.bfloat16
        and projection.dtype == ape.dtype == gamma.dtype == torch.float32
        and gamma.is_contiguous()
        and is_950()
    )


def supports_decode_pki(query, pages, table, max_groups, ratio):
    """Check PKI constraints after the batched C8 path has established a 2048-token budget."""
    return (
        pki_enabled()
        and is_950()
        and ratio == 4
        and query.shape[-2:] == (16, 128)
        and pages.dtype == torch.float8_e4m3fn
        and pages.shape[1] in (16, 128)
        and table.dtype == torch.int32
        and table.shape[1] <= 4096
        and max_groups <= 65536
        and _supports_pki_schedule(query.device, query.shape[0], max_groups)
    )
