# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash encode indexpool fp8."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.hy_v4_flash.indexpool_geometry import _MIN_AMAX, FP8_MAX, INDEX_DIM

_E4M3_MIN_NORMAL = tl.constexpr(2.0**-6)

_E4M3_FRACTION_BITS = tl.constexpr(3)

_FP32_FRACTION_BITS = tl.constexpr(23)

_FP32_EXPONENT_BIAS = tl.constexpr(127)


def _normalized_hadamard(vectors: torch.Tensor) -> torch.Tensor:
    x = vectors.float()
    width = x.shape[-1]
    stride = 1
    while stride < width:
        left, right = x.reshape(-1, 2, stride).unbind(1)
        x = torch.stack((left + right, left - right), dim=1).reshape(vectors.shape)
        stride *= 2
    return x * width**-0.5


def indexpool_fp8(vectors: torch.Tensor) -> torch.Tensor:
    """Apply the orthonormal Hadamard transform and E4M3 row rounding."""
    x = _normalized_hadamard(vectors)
    scale = torch.exp2(torch.ceil(torch.log2(x.abs().amax(-1, keepdim=True).clamp_min(1e-4) / FP8_MAX)))
    magnitude = (x / scale).abs().clamp_max(FP8_MAX)
    # E4M3FN has three mantissa bits and subnormals spaced at 2**-9.
    unit = torch.exp2(torch.floor(torch.log2(magnitude.clamp_min(2**-6))) - 3)
    return (magnitude / unit).round() * unit * x.sign() * scale


def encode_prefill_pool_fp8(vectors: torch.Tensor) -> torch.Tensor:
    """Return FP32 Hadamard rows rounded to the original E4M3 bins."""
    fp32_fraction_bits = 23
    fp32_exponent_bias = 127
    e4m3_fraction_bits = 3
    if not vectors.numel():
        return vectors.float()
    values = _normalized_hadamard(vectors)
    magnitude = values.abs()
    maxima = magnitude.amax(dim=-1, keepdim=True)
    maxima = maxima.masked_fill(~(magnitude < torch.inf).all(dim=-1, keepdim=True), torch.nan)
    scale = torch.exp2(torch.ceil(torch.log2(maxima.clamp_min(_MIN_AMAX) / FP8_MAX)))
    magnitude = (values / scale).abs().clamp_max(FP8_MAX)
    bits = magnitude.clamp_min(2.0**-6).contiguous().view(torch.int32)
    exponent = (bits >> fp32_fraction_bits) - fp32_exponent_bias - e4m3_fraction_bits
    unit = ((exponent + fp32_exponent_bias) << fp32_fraction_bits).view(torch.float32)
    inverse_unit = ((fp32_exponent_bias - exponent) << fp32_fraction_bits).view(torch.float32)
    sign = (values > 0).float() - (values < 0).float()
    result = (magnitude * inverse_unit).round() * unit * sign * scale
    return result.masked_fill(scale.isnan(), torch.nan)


@triton.jit
def _indexpool_hadamard(
    vectors,
    transformed,
    maxima,
    WIDTH: tl.constexpr,
    LEVELS: tl.constexpr,
    NORMALIZE: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, WIDTH)
    offset = row * WIDTH + lane
    values = tl.load(vectors + offset).to(tl.float32)
    for level in tl.static_range(LEVELS):
        stride = 1 << level
        partner = tl.gather(values, lane ^ stride, 0)
        values = tl.where((lane & stride) == 0, values + partner, partner - values)
    values = values * NORMALIZE

    magnitude = tl.abs(values)
    nonfinite = tl.max(tl.where(magnitude < float("inf"), 0, 1), 0) != 0
    amax = tl.where(nonfinite, float("nan"), tl.max(magnitude, 0))
    tl.store(transformed + offset, values)
    tl.store(maxima + row, amax)


@triton.jit
def _indexpool_round_e4m3(
    transformed,
    normalized,
    scales,
    WIDTH: tl.constexpr,
    QUANT_MAX: tl.constexpr,
):
    row = tl.program_id(0)
    offset = row * WIDTH + tl.arange(0, WIDTH)
    values = tl.load(transformed + offset)
    scale = tl.load(scales + row)
    magnitude = tl.minimum(tl.abs(tl.load(normalized + offset)), QUANT_MAX)
    # The FP32 exponent gives the normal E4M3 spacing. Clamping at the
    # smallest normal magnitude also gives the fixed subnormal spacing.
    magnitude_bits = tl.maximum(magnitude, _E4M3_MIN_NORMAL).to(tl.int32, bitcast=True)
    exponent = (magnitude_bits >> _FP32_FRACTION_BITS) - _FP32_EXPONENT_BIAS - _E4M3_FRACTION_BITS
    unit = ((exponent + _FP32_EXPONENT_BIAS) << _FP32_FRACTION_BITS).to(tl.float32, bitcast=True)
    inverse_unit = ((_FP32_EXPONENT_BIAS - exponent) << _FP32_FRACTION_BITS).to(tl.float32, bitcast=True)
    rounded = tl.extra.cann.libdevice.nearbyint(magnitude * inverse_unit)
    sign = tl.where(values > 0, 1.0, tl.where(values < 0, -1.0, 0.0))
    result = tl.where(scale == scale, rounded * unit * sign * scale, float("nan"))
    tl.store(normalized + offset, result)


def encode_indexpool_fp8(vectors: torch.Tensor) -> torch.Tensor:
    """Return the FP32, E4M3-rounded IndexPool rows used by the scorer."""
    rows = vectors.numel() // INDEX_DIM
    transformed = torch.empty_like(vectors, dtype=torch.float32)
    maxima = vectors.new_empty((*vectors.shape[:-1], 1), dtype=torch.float32)
    _indexpool_hadamard[(rows,)](
        vectors,
        transformed,
        maxima,
        INDEX_DIM,
        INDEX_DIM.bit_length() - 1,
        INDEX_DIM**-0.5,
        num_warps=1,
        enable_fp_fusion=False,
    )
    # Keep CANN's scale and division rounding at exponent and E4M3 bin boundaries.
    scale = torch.exp2(torch.ceil(torch.log2(maxima.clamp_min(_MIN_AMAX) / FP8_MAX)))
    normalized = transformed / scale
    _indexpool_round_e4m3[(rows,)](
        transformed, normalized, scale, INDEX_DIM, FP8_MAX, num_warps=1, enable_fp_fusion=False
    )
    return normalized


@triton.jit
def _indexpool_encode_fused(
    vectors, output, width: tl.constexpr, levels: tl.constexpr, quant_max: tl.constexpr, min_amax: tl.constexpr
):
    row = tl.program_id(0)
    lane = tl.arange(0, width)
    value = tl.load(vectors + row * width + lane).to(tl.float32)
    for level in tl.static_range(levels):
        stride = 1 << level
        partner = tl.gather(value, lane ^ stride, 0)
        value = tl.where((lane & stride) == 0, value + partner, partner - value)
    value = value * (width**-0.5)
    maximum = tl.maximum(tl.max(tl.abs(value), 0), min_amax)
    scale = tl.exp2(tl.ceil(tl.log2(maximum / quant_max)))
    magnitude = tl.minimum(tl.abs(value / scale), quant_max)
    bits = tl.maximum(magnitude, _E4M3_MIN_NORMAL).to(tl.int32, bitcast=True)
    exponent = (bits >> _FP32_FRACTION_BITS) - _FP32_EXPONENT_BIAS - _E4M3_FRACTION_BITS
    unit = ((exponent + _FP32_EXPONENT_BIAS) << _FP32_FRACTION_BITS).to(tl.float32, bitcast=True)
    inverse_unit = ((_FP32_EXPONENT_BIAS - exponent) << _FP32_FRACTION_BITS).to(tl.float32, bitcast=True)
    rounded = tl.extra.cann.libdevice.nearbyint(magnitude * inverse_unit)
    sign = tl.where(value > 0, 1.0, tl.where(value < 0, -1.0, 0.0))
    tl.store(output + row * width + lane, rounded * unit * sign * scale)


def encode_indexpool_fp8_fused(vectors):
    output = torch.empty_like(vectors, dtype=torch.float32)
    _indexpool_encode_fused[(vectors.numel() // INDEX_DIM,)](
        vectors.contiguous(),
        output,
        INDEX_DIM,
        INDEX_DIM.bit_length() - 1,
        FP8_MAX,
        _MIN_AMAX,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return output
