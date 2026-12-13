# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash pack attention projections."""

from __future__ import annotations

from vllm.triton_utils import tl, triton

pass


@triton.jit
def _split_rope_projection(
    projection, main, rotary, rows, program, MAIN: tl.constexpr, ROPE: tl.constexpr, BLOCK: tl.constexpr
):
    row = program * BLOCK + tl.arange(0, BLOCK)
    a = tl.arange(0, triton.next_power_of_2(MAIN))
    b = tl.arange(0, ROPE)
    base = row[:, None] * (MAIN + ROPE)
    first = tl.load(projection + base + a[None, :], (row[:, None] < rows) & (a[None, :] < MAIN), other=0)
    second = tl.load(projection + base + MAIN + b[None, :], row[:, None] < rows, other=0)
    tl.store(main + row[:, None] * MAIN + a[None, :], first, (row[:, None] < rows) & (a[None, :] < MAIN))
    tl.store(rotary + row[:, None] * ROPE + b[None, :], second, row[:, None] < rows)


@triton.jit(do_not_specialize=["rows", "q_programs"])
def _pack_attention_projections(
    q,
    kv,
    q_nope,
    q_pe,
    kv_latent,
    k_pe,
    rows,
    q_programs,
    HEADS: tl.constexpr,
    NOPE: tl.constexpr,
    LATENT: tl.constexpr,
    ROPE: tl.constexpr,
    Q_TILE: tl.constexpr,
    KV_TILE: tl.constexpr,
):
    program = tl.program_id(0)
    if program < q_programs:
        _split_rope_projection(q, q_nope, q_pe, rows * HEADS, program, NOPE, ROPE, Q_TILE)
    else:
        _split_rope_projection(kv, kv_latent, k_pe, rows, program - q_programs, LATENT, ROPE, KV_TILE)


def pack_attention_projections(query, kv, rope_dim):
    rows, heads, q_width = query.shape
    nope_dim = q_width - rope_dim
    latent_dim = kv.shape[-1] - rope_dim
    q_nope = query.new_empty((rows, heads, nope_dim))
    q_pe = query.new_empty((rows, heads * rope_dim))
    latent = kv.new_empty((rows, latent_dim))
    k_pe = kv.new_empty((rows, rope_dim))
    kv_tile = 8
    # Keep each Q tile at most as large as the 16-head path.
    q_tile = min(triton.next_power_of_2(heads), 16) * kv_tile
    q_programs = triton.cdiv(rows * heads, q_tile)
    _pack_attention_projections[(q_programs + triton.cdiv(rows, kv_tile),)](
        query,
        kv,
        q_nope,
        q_pe,
        latent,
        k_pe,
        rows,
        q_programs,
        heads,
        nope_dim,
        latent_dim,
        rope_dim,
        q_tile,
        kv_tile,
    )
    return q_nope, q_pe, latent, k_pe
