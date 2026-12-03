# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode activation preparation for dense and shared MXFP8 FFNs."""

import torch
import torch_npu
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.models.hy_v4_flash.moe import HYV4FlashFeedForward
from vllm_ascend.quantization.methods.base import PreparedLinearInput
from vllm_ascend.quantization.methods.w8a8.fp8_block import AscendFp8BlockLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod

from .attention import get_flash_attention_metadata
from .attention_ops import is_decode_batch


def prepare_decode_mx_activation(layer, gate_up):
    """Prepare the existing down projection's MX input, or keep its fallback."""
    down = layer.down_proj
    scheme = getattr(down.quant_method, "quant_method", None)
    if isinstance(scheme, AscendFp8BlockLinearMethod) and scheme.use_mxfp8:
        mx = scheme.mxfp8_method
    elif isinstance(scheme, AscendW8A8MXFP8DynamicLinearMethod):
        mx = scheme
    else:
        return None
    if not (
        is_decode_batch(get_flash_attention_metadata(layer.metadata_layer_name))
        and isinstance(layer.act_fn, SiluAndMul)
        and gate_up.device.type == "npu"
        and gate_up.dtype == torch.bfloat16
        and gate_up.ndim == 2
        and gate_up.shape[-1] % 64 == 0
        and mx.group_size == 32
        and down.input_is_parallel
        and not any(getattr(down, "mxfp8_tp_padding", (0, 0)))
    ):
        return None
    quantized, scale = torch_npu.npu_swiglu_mx_quant(
        gate_up,
        activate_left=True,
        swiglu_mode=0,
        dst_type=torch.float8_e4m3fn,
        scale_alg=mx.dynamic_mx_quant_scale_alg,
    )
    return PreparedLinearInput(quantized, scale, gate_up.dtype)


class AscendFlashFeedForward(HYV4FlashFeedForward):
    """Dense target FFN using the same prepared MX input as shared experts."""

    hy4_decode_data_fusions = False

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        prepared = prepare_decode_mx_activation(self, gate_up) if self.hy4_decode_data_fusions else None
        down_input = self.act_fn(gate_up) if prepared is None else prepared
        result, _ = self.down_proj(down_input)
        return self.post_fc2_norm(result) if self.post_fc2_norm is not None else result
