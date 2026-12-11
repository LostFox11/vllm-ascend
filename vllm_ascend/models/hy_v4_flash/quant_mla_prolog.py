# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode MLA prolog with private padded MXFP8 weights and BF16 current KV.

CANN accepts Hcq=2048; the checkpoint uses 1024. Repeat Q-A and its gamma
to preserve RMSNorm without rounding a rescaled BF16 gamma. Q-B ignores
the repeated half through zero weights.
The existing C8 writer and interleaved multimodal RoPE keep ownership of
persistent KV and positional semantics.
"""

import torch
import torch_npu

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.quantization.methods.w8a8.fp8_block import AscendFp8BlockLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod

logger = init_logger_ascend(__name__)

MXFP8_GROUP_SIZE = 32
MXFP8_UNIT_SCALE = 127
PROLOG_PADDED_Q_RANK = 2048
PROLOG_NATIVE_Q_RANKS = (1536, 2048)
PROLOG_PAGE_SIZE = 128
PROLOG_TOKEN_CAPACITY = 1024
ACL_FORMAT_ND = 2
ACL_FORMAT_FRACTAL_NZ = 29


def prepare(layer, previous=None):
    projections = (layer.q_a_proj, layer.q_b_proj, layer.kv_a_proj_with_mqa)

    def scheme(p):
        s = getattr(p.quant_method, "quant_method", None)
        return s.mxfp8_method if isinstance(s, AscendFp8BlockLinearMethod) and s.use_mxfp8 else s

    schemes = tuple(scheme(p) for p in projections)
    if not all(isinstance(s, AscendW8A8MXFP8DynamicLinearMethod) and s.group_size == MXFP8_GROUP_SIZE for s in schemes):
        logger.info_once("HYV4 Prolog retains native projections for a non-MXFP8 layer.")
        return None
    if not all(
        p.weight.dtype == torch.float8_e4m3fn and not any(getattr(p, "mxfp8_tp_padding", (0, 0))) for p in projections
    ):
        raise RuntimeError("HYV4 quant prolog requires unpadded MXFP8 linear weights")
    rank = layer.q_a_layernorm.weight.numel()
    padded = PROLOG_PADDED_Q_RANK if rank == 1024 else rank
    if padded not in PROLOG_NATIVE_Q_RANKS:
        raise RuntimeError(f"Unsupported HYV4 prolog Q rank: {rank}")
    weights = []
    scales = []
    for i, p in enumerate(projections):
        w = torch_npu.npu_format_cast(p.weight.data, ACL_FORMAT_ND).contiguous()
        scale = p.weight_scale.data.transpose(0, 1).reshape(p.weight.shape[1], -1).contiguous()
        if i == 0 and padded != rank:
            w = w.view(torch.uint8).repeat(1, padded // rank).view(torch.float8_e4m3fn)
            scale = scale.repeat(padded // rank, 1)
        elif i == 1 and padded != rank:
            w = torch.nn.functional.pad(w.view(torch.uint8), (0, 0, 0, padded - rank)).view(torch.float8_e4m3fn)
            scale = torch.nn.functional.pad(scale, (0, (padded - rank) // MXFP8_GROUP_SIZE), value=MXFP8_UNIT_SCALE)
        weights.append(torch_npu.npu_format_cast(w.contiguous(), ACL_FORMAT_FRACTAL_NZ))
        scales.append(scale.view(torch.float8_e8m0fnu))
    gamma = layer.q_a_layernorm.weight.data.repeat(padded // rank).contiguous()
    device = projections[0].weight.device
    capacity = PROLOG_TOKEN_CAPACITY
    state = dict(
        weights=weights,
        scales=scales,
        gamma=gamma,
        epsilon=layer.q_a_layernorm.variance_epsilon,
        scale_alg=schemes[0].dynamic_mx_quant_scale_alg,
        slots=torch.arange(capacity, device=device, dtype=torch.int64),
        kv=torch.empty(
            (capacity // PROLOG_PAGE_SIZE, PROLOG_PAGE_SIZE, 1, layer.latent_dim), device=device, dtype=torch.bfloat16
        ),
        kr=torch.empty(
            (capacity // PROLOG_PAGE_SIZE, PROLOG_PAGE_SIZE, 1, layer.rope_dim), device=device, dtype=torch.bfloat16
        ),
    )
    logger.info_once(
        "HYV4 quant MLA Prolog prepared: Q rank %d -> %d; BF16 KV staging; external MRoPE/C8 write.", rank, padded
    )
    if previous is not None:
        # ACLGraph replay retains all prepared tensor addresses. Refresh
        # weights in place while preserving the staging buffers and slots.
        if previous["scale_alg"] != state["scale_alg"]:
            raise RuntimeError("HYV4 Prolog weight reload changed the MXFP8 scale algorithm")
        for name in ("weights", "scales"):
            for original, updated in zip(previous[name], state[name]):
                if original.shape != updated.shape or original.dtype != updated.dtype:
                    raise RuntimeError("HYV4 Prolog weight reload changed projection geometry")
                original.copy_(updated)
        previous["gamma"].copy_(state["gamma"])
        previous["epsilon"] = state["epsilon"]
        return previous
    return state


def _project_fused(layer, hidden):
    s = layer._hy4_quant_prolog
    n = hidden.shape[0]
    if n > s["slots"].numel():
        raise RuntimeError("HYV4 quant prolog token capacity exceeded")
    x, scale = torch_npu.npu_dynamic_mx_quant(
        hidden.contiguous(), dst_type=torch.float8_e4m3fn, scale_alg=s["scale_alg"]
    )
    from cann_ops_transformer.ops import mla_prolog

    q, qr, _, _, _ = mla_prolog(
        token_x=x,
        weight_dq=s["weights"][0],
        weight_uq_qr=s["weights"][1],
        weight_uk=layer._decode_key_projection,
        weight_dkv_kr=s["weights"][2],
        rmsnorm_gamma_cq=s["gamma"],
        rmsnorm_gamma_ckv=layer.kv_a_layernorm.weight,
        kv_cache=s["kv"],
        kr_cache=s["kr"],
        cache_index=s["slots"][:n],
        dequant_scale_x=scale.reshape(n, -1).view(torch.float8_e8m0fnu),
        dequant_scale_w_dq=s["scales"][0],
        dequant_scale_w_uq_qr=s["scales"][1],
        dequant_scale_w_dkv_kr=s["scales"][2],
        rmsnorm_epsilon_cq=s["epsilon"],
        rmsnorm_epsilon_ckv=layer.kv_a_layernorm.variance_epsilon,
        cache_mode="PA_BSND",
        weight_quant_mode=3,
        kv_cache_quant_mode=0,
        query_norm_flag=False,
    )
    # IndexPool consumes the original BF16 1024-wide q norm, independently
    # of the quantized, padded q norm inside Prolog.
    qc = layer.q_a_layernorm(layer.q_a_proj(hidden)[0]) if layer.indexer is not None else None
    logger.info_once("HYV4 decode executes CANN quant MLA Prolog (MXFP8); preserving IndexPool Q input.")
    return q, qr, s["kv"].view(-1, layer.latent_dim)[:n], s["kr"].view(-1, layer.rope_dim)[:n], qc


def project(layer, hidden):
    """Preserve the model's BF16 projection boundaries before normalization.

    CANN's FP8 Prolog feeds FP32 Q-A/KV-A accumulators into RMSNorm.
    Casting its final outputs cannot recover the original BF16 rounding or
    the MXFP8 Q-B input codes. Use the canonical projection path until the
    fused operator can represent those intermediate stores.
    """
    if layer.q_a_layernorm.weight.dtype != torch.bfloat16:
        return _project_fused(layer, hidden)
    q, q_c = layer._project_query(hidden)
    q = q.reshape(-1, layer.local_heads, layer.nope_dim + layer.rope_dim)
    q_nope, q_pe = q.split((layer.nope_dim, layer.rope_dim), dim=-1)
    kv = layer.kv_a_proj_with_mqa(hidden)[0]
    kv_c, k_pe = kv.split((layer.latent_dim, layer.rope_dim), dim=-1)
    kv_c = layer.kv_a_layernorm(kv_c)
    logger.info_once(
        "HYV4 quant Prolog preserves native BF16 projection/RMSNorm boundaries; "
        "CANN FP32-intermediate fusion is bypassed."
    )
    # Return the unabsorbed query. The caller's existing _absorb_query applies
    # Uk once, after the canonical BF16 Q-B output and external rotary path.
    return q_nope, q_pe, kv_c, k_pe, q_c
