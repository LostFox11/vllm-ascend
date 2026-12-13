# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash round prefill fp8 rows."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.hy_v4_flash.indexpool_geometry import _MIN_AMAX, FP8_MAX, INDEX_DIM


@triton.jit(do_not_specialize=["rows"])
def _round_prefill_fp8_rows(
    transformed,
    output,
    rows,
    TILE_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    NORMALIZE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    MIN_AMAX: tl.constexpr,
):
    row = tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    lane = tl.arange(0, WIDTH)
    offset = row[:, None] * WIDTH + lane[None, :]
    data = tl.load(transformed + offset, row[:, None] < rows, other=0) * NORMALIZE
    magnitude = tl.abs(data)
    valid = tl.sum((~(magnitude < float("inf"))).to(tl.int32), axis=1) == 0
    amax = tl.maximum(tl.max(magnitude, axis=1), MIN_AMAX)
    exponent = tl.ceil(tl.log2(tl.div_rn(amax, FP8_MAX))).to(tl.int32)
    scale = ((exponent + 127) << 23).to(tl.float32, bitcast=True)
    inverse_scale = ((127 - exponent) << 23).to(tl.float32, bitcast=True)

    scaled = tl.minimum(magnitude * inverse_scale[:, None], FP8_MAX)
    # E4M3 uses three fraction bits and a fixed step below the smallest normal.
    normal = tl.maximum(scaled, 2.0**-6).to(tl.int32, bitcast=True)
    unit_exponent = (normal >> 23) - 127 - 3
    unit = ((unit_exponent + 127) << 23).to(tl.float32, bitcast=True)
    inverse_unit = ((127 - unit_exponent) << 23).to(tl.float32, bitcast=True)
    rounded = tl.extra.cann.libdevice.nearbyint(scaled * inverse_unit)
    restored = rounded * unit * scale[:, None]
    sign = data.to(tl.int32, bitcast=True) & -2147483648
    signed = (restored.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)
    result = tl.where(valid[:, None], signed, float("nan"))
    tl.store(output + offset, result, row[:, None] < rows)


def round_prefill_fp8_rows(transformed: torch.Tensor, *, output_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Round the FP32 Hadamard output to the IndexPool E4M3 grid."""
    rows = transformed.shape[0]
    result = torch.empty_like(transformed, dtype=output_dtype)
    tile_rows = 32
    _round_prefill_fp8_rows[(triton.cdiv(rows, tile_rows),)](
        transformed,
        result,
        rows,
        tile_rows,
        INDEX_DIM,
        INDEX_DIM**-0.5,
        FP8_MAX,
        _MIN_AMAX,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return result
