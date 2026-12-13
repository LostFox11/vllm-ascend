# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash gather c8 qk."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.ops.triton.hy_v4_flash.c8_layout import _LATENT, _ROPE, _decode_e4m3fn

_QK_HEAD_TILE = 16

_QK_CANDIDATE_TILE = 32


@triton.jit
def _read_c8_qk(
    query,
    cache,
    rope_cache,
    scale_cache,
    block_table,
    positions,
    scores,
    values,
    ROW_BYTES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    LATENT: tl.constexpr,
    ROPE: tl.constexpr,
    SCALE_TILE: tl.constexpr,
    HEADS: tl.constexpr,
    TOPK: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    CANDIDATE_TILE: tl.constexpr,
):
    qi = tl.program_id(0)
    row = tl.program_id(1) * CANDIDATE_TILE + tl.arange(0, CANDIDATE_TILE)
    head = tl.arange(0, HEAD_TILE)
    position = tl.load(positions + qi * TOPK + row, row < TOPK, -1)
    live = position >= 0
    page = tl.load(block_table + position // PAGE_SIZE, live, 0).to(tl.int64)
    slot = page * PAGE_SIZE + position % PAGE_SIZE
    q_base = (qi * HEADS + head[:, None]) * (LATENT + ROPE)
    value_base = (qi * TOPK + row[:, None]) * LATENT
    acc = tl.zeros((HEAD_TILE, CANDIDATE_TILE), tl.float32)

    lane = tl.arange(0, SCALE_TILE)
    for group in tl.static_range(LATENT // SCALE_TILE):
        col = group * SCALE_TILE + lane
        q = tl.load(query + q_base + col[None, :], head[:, None] < HEADS, 0).to(tl.float32)
        bits = tl.load(cache + slot[:, None] * ROW_BYTES + col[None, :], live[:, None], 0)
        scale = tl.load(scale_cache + slot * (ROW_BYTES // 4) + (LATENT + 2 * ROPE) // 4 + group, live, 0)
        k = _decode_e4m3fn(bits) * scale[:, None]
        tl.store(values + value_base + col[None, :], k, row[:, None] < TOPK)
        acc = tl.dot(q, tl.trans(k), acc, input_precision="ieee")

    rope = tl.arange(0, ROPE)
    q_rope = tl.load(query + q_base + LATENT + rope[None, :], head[:, None] < HEADS, 0).to(tl.float32)
    k_rope = tl.load(rope_cache + slot[:, None] * (ROW_BYTES // 2) + LATENT // 2 + rope[None, :], live[:, None], 0).to(
        tl.float32
    )
    acc = tl.dot(q_rope, tl.trans(k_rope), acc, input_precision="ieee")
    tl.store(
        scores + (qi * HEADS + head[:, None]) * TOPK + row[None, :],
        acc,
        (head[:, None] < HEADS) & (row[None, :] < TOPK),
    )


def supports_c8_qk_heads(heads: int) -> bool:
    return 0 < heads <= _QK_HEAD_TILE


def gather_c8_qk(query, cache, block_table, block_size, positions):
    """Return FP32 QK and the 512 latent values needed by PV for each candidate."""
    queries, heads, _ = query.shape
    topk = positions.shape[1]
    scores = torch.empty((queries, heads, topk), dtype=torch.float32, device=query.device)
    values = torch.empty((queries, topk, _LATENT), dtype=torch.float32, device=query.device)
    _read_c8_qk[(queries, triton.cdiv(topk, _QK_CANDIDATE_TILE))](
        query,
        cache,
        cache.view(torch.bfloat16),
        cache.view(torch.float32),
        block_table,
        positions.contiguous(),
        scores,
        values,
        cache.shape[-1],
        block_size,
        _LATENT,
        _ROPE,
        SFA_QSFA_TILE_SIZE,
        heads,
        topk,
        _QK_HEAD_TILE,
        _QK_CANDIDATE_TILE,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return scores, values
