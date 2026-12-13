# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Shared HY4 Flash MLA projection, C8 packing and paged-KV helpers."""

from collections.abc import Callable

import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.hisparse.c8 import pack_c8_components
from vllm_ascend.ops.triton.hy_v4_flash.gather_paged_field import gather_paged_field

ACL_FORMAT_ND = 2
FP8 = torch.float8_e4m3fn
MLA_KV_LORA_RANK = 512
MLA_ROPE_HEAD_DIM = 64
MXFP8_GROUP_SIZE = 32
MXFP8_HIDDEN_ALIGNMENT = 64
TRANSPOSE_BMM_MAX_TOKENS = 65536
_ROPE_BYTES = 128
_SCALE_BYTES = 16
_GATHER_WORD_BYTES = 4
_GATHER_MAX_BYTES = 1024


def cache_slots(block_table: torch.Tensor, block_size: int, positions: torch.Tensor) -> torch.Tensor:
    """Translate logical positions using one shared table or one table per request."""
    pages = positions // block_size
    if block_table.ndim == 1:
        blocks = block_table.index_select(0, pages.flatten()).view_as(positions)
    else:
        blocks = block_table.gather(1, pages)
    return blocks.long() * block_size + positions % block_size


def dequantize_c8_rows(packed: torch.Tensor) -> torch.Tensor:
    """Restore selected packed MLA rows to FP32 for eager attention."""
    nope, rope, scales = packed.split((MLA_KV_LORA_RANK, _ROPE_BYTES, _SCALE_BYTES), dim=-1)
    scales = scales.view(torch.float32)
    nope = nope.view(FP8).float().unflatten(-1, (scales.shape[-1], -1))
    latent = (nope * scales.unsqueeze(-1)).flatten(-2)
    return torch.cat((latent, rope.view(torch.bfloat16).float()), dim=-1)


def quantize_c8_latent(latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize MLA latent vectors into 128-element FP8 C8 tiles and scales."""
    return torch_npu.npu_dynamic_block_quant(
        latent.contiguous().unsqueeze(1),
        dst_type=FP8,
        row_block_size=1,
        col_block_size=SFA_QSFA_TILE_SIZE,
    )


def pack_mla_kv(
    latent: torch.Tensor,
    rope: torch.Tensor,
    *,
    use_fp8_cache: bool,
    quantize_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]] = quantize_c8_latent,
) -> torch.Tensor:
    """Pack MLA latent and rotary components for BF16 or FP8 C8 KV storage."""
    if not use_fp8_cache:
        return torch.cat((latent, rope), dim=-1)
    payload, scales = quantize_fn(latent)
    return pack_c8_components(payload, rope.contiguous(), scales)


def split_kv_b_weights(
    weight: torch.Tensor,
    local_heads: int,
    nope_dim: int,
    v_dim: int,
    latent_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ensure ND layout on kv_b_proj weight and split per-head key/value projections."""
    if torch_npu.get_npu_format(weight) != ACL_FORMAT_ND:
        weight = torch_npu.npu_format_cast(weight, ACL_FORMAT_ND)
    return weight.reshape(local_heads, nope_dim + v_dim, latent_dim).split((nope_dim, v_dim), dim=1)


def head_bmm(tokens: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Multiply [T, H, I] by [H, I, O], preserving the existing NPU dispatch."""
    if (
        tokens.device.type == "npu"
        and tokens.dtype == weight.dtype == torch.bfloat16
        and 0 < tokens.shape[0] < TRANSPOSE_BMM_MAX_TOKENS
        and hasattr(torch_npu, "npu_transpose_batchmatmul")
    ):
        return torch_npu.npu_transpose_batchmatmul(tokens, weight, perm_x1=(1, 0, 2), perm_y=(1, 0, 2))
    return torch.bmm(tokens.transpose(0, 1).contiguous(), weight).transpose(0, 1)


def absorb_mla_query(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    key_proj: torch.Tensor | None,
    value_proj: torch.Tensor | None,
    load_weights_fn: Callable[[], tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Absorb key projection into query NoPE and return (absorbed_query, value_proj)."""
    wk, wv = key_proj, value_proj
    if wk is None or wv is None:
        wk, wv = load_weights_fn()
        wk = wk.contiguous()
        wv = wv.transpose(1, 2).contiguous()
    q_latent = head_bmm(q_nope, wk)
    return torch.cat((q_latent, q_pe), dim=-1), wv


def gather_paged_kv(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    positions: torch.Tensor,
    columns: slice,
) -> torch.Tensor:
    """Gather byte or float slices from paged KV rows without materializing full pages."""
    start, end, step = columns.indices(cache.shape[-1])
    if (
        HAS_TRITON
        and cache.device.type == "npu"
        and cache.dtype == torch.uint8
        and cache.ndim == 2
        and cache.is_contiguous()
        and cache.storage_offset() % _GATHER_WORD_BYTES == 0
        and cache.shape[-1] % _GATHER_WORD_BYTES == 0
        and step == 1
        and 0 < end - start <= _GATHER_MAX_BYTES
        and start % _GATHER_WORD_BYTES == end % _GATHER_WORD_BYTES == 0
        and positions.device == block_table.device == cache.device
        and positions.dtype in (torch.int32, torch.int64)
        and block_table.dtype in (torch.int32, torch.int64)
        and positions.is_contiguous()
        and block_table.ndim in (1, 2)
        and block_table.stride(-1) == 1
        and (block_table.ndim == 1 or (positions.ndim == 2 and positions.shape[0] <= block_table.shape[0]))
    ):
        return gather_paged_field(cache, block_table, positions, block_size, start, end)
    # Gather from dense rows before slicing fields. A column slice of the
    # full cache can cause torch-npu to materialize every page for each read.
    slots = cache_slots(block_table, block_size, positions)
    rows = cache.index_select(0, slots.flatten())[:, columns].contiguous()
    return rows.view(*positions.shape, rows.shape[-1])


def mla_attention_probs(
    query: torch.Tensor,
    latent: torch.Tensor,
    candidates: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    # The sink contributes a logit and a zero-valued vector.
    scores = torch.bmm(query.float(), latent.float().transpose(1, 2)) * scale
    scores.masked_fill_(candidates[:, None, :] < 0, -torch.inf)
    sink_logits = sink.view(1, -1, 1).expand(query.shape[0], -1, -1)
    probs = torch.cat((scores, sink_logits), dim=-1).softmax(dim=-1)[..., :-1]
    return probs
