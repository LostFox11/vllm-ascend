# HY4 Flash on Ascend

HY4 Flash supports text and vision-language serving with Model Runner V2,
BF16 execution, FP8 or ModelSlim W4A8 weights and FP8 KV on Ascend 950DT. DFly, prefix caching
and Mooncake PD separation are supported. Dedicated Prefill also supports
TP2/PP2 in eager mode; match its topology at both connector endpoints.

## Dependencies and launch

Use vLLM `ba15685ab7f4f5fbed8630bbb7441f8837e76fbe` with the bundled
`patches/hy4flash-vllm-ba15685.patch`. The patch supplies matching model,
runner, scheduler and PD interfaces. Source archives need
`SETUPTOOLS_SCM_PRETEND_VERSION=0.33.0.dev0+gba15685` during installation
so development-version feature selection stays correct.

The recorded environment uses Python 3.12, CANN/HIXL 9.3, torch-npu
2.10.0.post7, triton-ascend 3.6.0.post2 and CANN transformer custom operators.
These native dependencies are external. Register torch-npu before probing
Triton or loading RoPE kernels.

Use `examples/hy4flash/start_hy4flash.sh` for one service, or the
[PD launch examples](../../../examples/hy4flash/pd_118/README.md) for separate
Prefill and Decode services. Update model, source and CANN paths for your host.
Mooncake's `kv_connector_extra_config.ascend_local_comm_res_path` must point
to that host's per-device transport descriptors. Start the PD proxy separately.

For native CPU Engram lookup, compile `engram_row_lookup_cpu.cpp` with
`g++ -O3 -std=c++17 -shared -fPIC -fvisibility=hidden` and install the resulting
`engram_row_lookup_cpu.so` beside its source before starting workers.
An absent library retains host gather. CPU offload and DP shared tables
remain controlled by `--engram-config`.

### ModelSlim W4A8 checkpoints

For `W4A8_MXFP` checkpoints with group size 32, pass `--quantization ascend`
to both Prefill and Decode. Keep `--dtype bfloat16` and `--kv-cache-dtype fp8`.
The checkpoint must include `quant_model_description.json` and its safetensors
shards. Each layer follows that description: routed experts can use packed
MXFP4 weights while shared experts and selected projections use MXFP8 weights.
Layers marked `FLOAT`, including the unquantized DFly layers, remain unquantized.

This weight format reuses the existing Ascend ModelSlim linear and MoE methods.
The KV cache retains HY4's native packed FP8 C8 layout and Mooncake transfer
contract. DFly loads the checkpoint's quantization description before mapping
its layer names, so a model-wide W4 recipe does not quantize `FLOAT` draft layers.

## Optimization controls

| Additional-config key | Default | Supported path |
| --- | --- | --- |
| `hy4flash_dfly_dp_graph` | `false` | TP1/DP DFly graphs with local draft projections, including fine-grained EmbeddingTP/LMHeadTP, and `FULL_DECODE_ONLY`; input preparation stays outside the graph. |

Paged IndexPool selection and compact C8 sparse/sliding-window attention are
selected automatically for supported PD Decode batches. Remove the retired
`hy4flash_cann_indexer_decode`, `hy4flash_cann_c8_decode` and
`hy4flash_cann_c8_swa_decode` keys from existing launch configurations; they
are no longer accepted. See the [C8 Decode guide](hy4_decode_c8.md) for shape
guards and cache lifetime.
Unsupported shapes and layouts retain their fallbacks. Explicit eager mode
wins over Draft graph capture. Other former HY4 per-operator booleans and
experiment environment aliases are removed; use the supported keys above
with generic vLLM/Ascend settings.

### DFly with LM head tensor parallelism

DFly reuses the target's LM head and supports fine-grained LMHeadTP through
`additional_config.finegrained_tp_config.lmhead_tensor_parallel_size`.
The default is `1` (disabled); a larger value must divide the data parallel
size. For example, a deployment with an even data parallel size can merge
`"finegrained_tp_config": {"lmhead_tensor_parallel_size": 2}` into its
existing `--additional-config` JSON. This is independent of the target's
ordinary `--tensor-parallel-size`.

To capture DFly together with LMHeadTP or fine-grained EmbeddingTP across DP
replicas, set `hy4flash_dfly_dp_graph` to `true` and select
`FULL_DECODE_ONLY`. The target and draft require TP1/PP1/PCP1/DCP1 with local
draft projections; the vocabulary weights can be sharded over their own DP
groups. Explicit eager mode still disables capture. The default remains eager
drafting for DP deployments.

Draft batches share the largest real request count from the target's DP
agreement, then select the same capture bucket on every replica. Idle replicas
and requests that skip drafting participate with padding. Only a globally
agreed skip bypasses the draft collectives. Inputs and C8 metadata update
outside the graph; the graph contains the draft model and its complete greedy
LM-head loop. Batches beyond the captured buckets run eager on every replica.
Without a DP agreement, DFly uses its configured request capacity as the shared
bound and stays eager. Draft token selection uses the shared LM head's full
logits followed by argmax in both eager and captured execution. The head keeps
its existing vocabulary communication, projection dtype, soft cap and scale.
Native HCCL groups capture on the NPU stream without entering CUDA-specific
communicator capture contexts.

Input preparation includes zero-request replicas without accessing missing
target tensors. Metadata writes use the current bucket prefix, independent of
the larger allocated capacity. Idle replicas reuse already-empty metadata;
real writes and prefix growth invalidate that reuse. The model/head collectives
and graph stream dependencies remain present on every participating replica.

## Code layout

| Module | Responsibility |
| --- | --- |
| `attention.py` | Backend metadata, projections, cache writes and shared output arithmetic. |
| `attention_eager.py` | Eager Prefill and Decode, including mixed batches. |
| `attention_decode.py` | Paged Decode selection, graph execution and incremental IndexPool. |
| `attention_ops.py` | Shared geometry, projections, output gates and FP32 Decode attention. |
| `cache.py`, `c8_attention.py` | Packed C8 cache reads/writes, stable compaction and CANN attention adapters. |
| `cache_config.py` | Lightweight cache layout and transfer descriptors used by the common planner and Mooncake. |
| `indexer.py` | IndexPool cache, FP8 encoding, selection and paged Decode updates. |
| `engram.py`, `engram_hash.py`, `engram_ops.py` | Engram layers, hashes, CPU staging and row kernels. |
| `dfly.py`, `dfly_ops.py` | Draft neural network and its model computation kernels. |
| `vllm_ascend/worker/v2/spec_decode/dfly/` | Speculative execution in `speculator.py` and graph management in `aclgraph.py`; temporary `config.py` remains until upstream vLLM provides DFly configuration. |
| `vllm_ascend/ops/triton/spec_decode/prepare_dfly_inputs.py` | DFly input and sparse-attention metadata preparation kernels, alongside the other speculative methods' kernels. |
| `ihc.py` | HyperConnection layers and fused first-layer preparation. |
| `model_state.py`, `config.py` | Runner state, graph dispatch, embedding preparation and Prefill configuration. |
| `ops.py`, `prefill_ops/` | Decode and Prefill operator interfaces; Prefill kernels are grouped into cache, Indexer and fusion modules. |

The FP32 fallback retains KV and learned-sink normalization through softmax/PV
before the final cast. Stable compaction keeps valid rows and scores aligned.
CANN C8 scaling and rounded MoE/iHC boundaries are preserved. Experimental
prolog, FIA post-correction and alternate GPU scaling implementations have
been deleted.

## Validation

Run `tests/ut/models/test_hy_v4_flash*.py` with the paired runtime. Kernel
preparation tests use `TRITON_INTERPRET=1`. Run the hardware regression
`tests/e2e/nightly/single_node/ops/singlecard_ops/test_hy4_decode_c8.py` on an
available NPU. Component checks do not establish full-model accuracy or speed.

Use AISBench for real-model validation and retain its original result files.
Use the official chat prompt/template for AIME and GPQA. For pure Prefill,
set output length to one and retain raw TTFT. For pure Decode, warm the prefix
through P, retain the P-to-D route, then measure steady-state ITL at the
requested concurrency. Pin P and D to the same revision and record graph
replay and the optimized operator paths actually executed.

## Triton operator delivery record

See [HY4 Triton validation](hy4_triton_validation.md) for operator contracts,
CPU checks, specialization analysis and outstanding hardware/model acceptance.
The operator documents live under `vllm_ascend/ops/triton/docs/`; math kernels
retain their model ownership in `models/hy_v4_flash/dfly_ops.py`.
