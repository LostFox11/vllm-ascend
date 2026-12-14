# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import lru_cache
from typing import Any

import torch
import torch_npu
from vllm import envs
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe import GateLinear
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.models.hy_v4_flash.nvidia.moe import HYV4FlashMoE
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.device_config import is_950
from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import is_decode_batch, is_prefill_batch
from vllm_ascend.ops.triton.hy_v4_flash.moe import _mask_local_experts as _mask_local_experts
from vllm_ascend.ops.triton.hy_v4_flash.moe import mask_local_experts as mask_local_experts
from vllm_ascend.ops.triton.hy_v4_flash.moe import pad_router_input
from vllm_ascend.utils import npu_stream_switch

from .attention_metadata import get_flash_attention_metadata
from .config import is_decode_consumer, uses_eager_prefill_fusions, uses_prefill_ops

ROUTER_TILE_ROWS = 64
logger = init_logger_ascend(__name__)


@lru_cache(maxsize=8)
def _latent_projection_stream(device):
    return torch.npu.Stream(device=device)


class _RouterWeightPreparation(UnquantizedLinearMethod):
    def process_weights_after_loading(self, layer):
        weight_fp32 = layer.weight.detach()
        weight_bf16 = weight_fp32.to(torch.bfloat16).contiguous()
        # Keep the checkpoint's precision when it contains genuine FP32 weights.
        if torch.equal(weight_bf16.float(), weight_fp32):
            layer.prefill_router_weight = weight_bf16
        else:
            layer.prefill_router_weight = None
        super().process_weights_after_loading(layer)


class _FlashRouterLinearMethod(_RouterWeightPreparation, UnquantizedLinearMethod):
    pass


class _AscendFlashRouterLinearMethod(_RouterWeightPreparation, AscendUnquantizedLinearMethod):
    pass


class FlashGateLinear(GateLinear):
    quant_method: Any
    metadata_layer_name: str | None = None
    mixed_serving = False

    def enable_prefill_router(self, *, mixed_serving: bool = False):
        method = type(self.quant_method)
        if method is UnquantizedLinearMethod:
            self.quant_method = _FlashRouterLinearMethod()
        elif method is AscendUnquantizedLinearMethod:
            self.quant_method = _AscendFlashRouterLinearMethod()
        else:
            return
        self.mixed_serving = mixed_serving
        self.register_buffer("prefill_router_weight", None, persistent=False)

    def forward(self, x: torch.Tensor):
        batch = get_flash_attention_metadata(self.metadata_layer_name)
        weight = getattr(self, "prefill_router_weight", None)
        if (
            weight is not None
            and x.ndim == 2
            and (
                batch is not None and any(batch.prefill_reqs)
                if self.mixed_serving
                else is_prefill_batch(batch) and x.shape[0] >= 128
            )
            and x.dtype == torch.bfloat16
            and x.device.type == "npu"
            and weight.device == x.device
            and self.bias is None
            and self.out_dtype == torch.float32
        ):
            # The FP32 router GEMM on Ascend 950 can round the same input
            # differently at different packed rows. BF16 checkpoint weights
            # and activations can use the BF16 GEMM with FP32 output directly.
            return torch.mm(x, weight.t(), out_dtype=torch.float32), None
        if batch is None or len(batch.precise_decode_reqs) < 2 or not all(batch.precise_decode_reqs):
            return super().forward(x)

        # Keep the FP32 router GEMM shape fixed across ordinary decode and
        # speculative verification. Strip padded logits before expert routing.
        logits = []
        for tile in x.split(ROUTER_TILE_ROWS, dim=0):
            rows = tile.shape[0]
            if (
                getattr(self, "decode_router", False)
                and HAS_TRITON
                and tile.device.type == "npu"
                and tile.dtype == torch.bfloat16
                and self.is_unquantized
                and self.out_dtype == self.weight.dtype == torch.float32
                and tile.shape == (rows, 3072)
                and 0 < rows < ROUTER_TILE_ROWS
                and tile.is_contiguous()
                and torch.npu.is_current_stream_capturing()
            ):
                padded = pad_router_input(tile)
                logger.info_once("HYV4 Decode packs the unchanged FP32 router tile in one pass.")
            else:
                padded = torch.nn.functional.pad(tile, (0, 0, 0, ROUTER_TILE_ROWS - rows))
            scores, bias = super().forward(padded)
            logits.append(scores[:rows])
        return (logits[0] if len(logits) == 1 else torch.cat(logits, dim=0)), bias


class AscendFlashMoE(HYV4FlashMoE):
    metadata_layer_name: str | None = None

    def __init__(self, config, quant_config, prefix):
        vllm_config = get_current_vllm_config()
        super().__init__(config, quant_config, prefix)
        self.gate = FlashGateLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            out_dtype=torch.float32,
            params_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )
        mixed_serving = vllm_config.kv_transfer_config is None
        eager_producer = uses_prefill_ops(vllm_config) and vllm_config.model_config.enforce_eager
        if (mixed_serving or eager_producer) and is_950() and not envs.VLLM_BATCH_INVARIANT:
            self.gate.enable_prefill_router(mixed_serving=mixed_serving)

        runner = self.experts
        routed = runner.routed_experts
        self.gate.decode_router = is_decode_consumer(vllm_config) and is_950()
        self.overlap_latent = (
            self.gate.decode_router
            and vllm_config.parallel_config.tensor_parallel_size == 1
            and getattr(runner, "routed_input_transform", None) is not None
            and runner.ascend_shared_experts is not None
            and not runner.moe_config.is_sequence_parallel
            and not get_ascend_config().enable_fused_mc2
        )
        if HAS_TRITON and is_950() and uses_prefill_ops(vllm_config):
            routed.local_expert_weight_mask = _FlashLocalExpertWeightMask()
        if uses_eager_prefill_fusions(vllm_config):
            ascend_config = get_ascend_config()
            parallel = vllm_config.parallel_config
            routed.use_dp_local_topk = (
                vllm_config.lora_config is None
                and not parallel.enable_eplb
                and not parallel.enable_dbo
                and not ascend_config.enable_force_eplb
                and not routed.mix_placement
            )
            moe_config = runner.moe_config
            if (
                runner.ascend_shared_experts is not None
                and moe_config.dp_group.world_size > 1
                and moe_config.pcp_size == 1
                and not moe_config.is_sequence_parallel
                and not parallel.enable_dbo
            ):
                runner.should_overlap_shared_activation = _is_pure_prefill

    def forward(self, hidden_states):
        if (
            not is_decode_batch(get_flash_attention_metadata(self.metadata_layer_name))
            or not is_950()
            or self.combine_output_norm is None
        ):
            return super().forward(hidden_states)
        original_shape = hidden_states.shape
        flat = hidden_states.reshape(-1, original_shape[-1])
        if (
            getattr(self, "overlap_latent", False)
            and flat.device.type == "npu"
            and flat.dtype == torch.bfloat16
            and 0 < flat.shape[0] <= 48
            and torch.npu.is_current_stream_capturing()
        ):
            # The router and latent projection read the same original activation.
            # The runner accepts an explicit shared input to skip its own projection.
            main = torch.npu.current_stream(flat.device)
            stream = _latent_projection_stream(flat.device)
            stream.wait_stream(main)
            with npu_stream_switch(stream, enabled=True):
                flat.record_stream(stream)
                latent, shared = self.experts.apply_routed_input_transform(flat)
            router_logits, _ = self.gate(flat)
            main.wait_stream(stream)
            latent.record_stream(main)
            assert shared is flat
            combined = self.experts(hidden_states=latent, router_logits=router_logits, shared_experts_input=shared)
            logger.info_once("HYV4 Decode overlaps the latent projection with FP32 routing.")
        else:
            router_logits, _ = self.gate(flat)
            combined = self.experts(hidden_states=flat, router_logits=router_logits)
        # Keep the BF16 expert-sum boundary before normalization.
        norm = self.combine_output_norm
        result = torch_npu.npu_rms_norm(combined, norm.weight, norm.variance_epsilon)[0]
        return result.view(original_shape)


def _is_pure_prefill():
    return is_prefill_batch(get_flash_attention_metadata())


class _FlashLocalExpertWeightMask:
    @staticmethod
    def supports(expert_map, ids, weights):
        return (
            ids.device.type == "npu"
            and ids.dtype == expert_map.dtype == torch.int32
            and weights.dtype == torch.float32
            and ids.ndim == 2
            and ids.shape == weights.shape
            and ids.shape[0] >= 512
            and ids.shape[1] == 16
            and expert_map.ndim == 1
            and expert_map.numel() == 512
            and ids.is_contiguous()
            and weights.is_contiguous()
            and expert_map.is_contiguous()
        )

    @staticmethod
    def apply(expert_map, ids, weights, *, dtype):
        return mask_local_experts(expert_map, ids, weights, dtype=dtype)
