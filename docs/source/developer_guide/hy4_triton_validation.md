# HY4 Flash DFly Triton validation

## Scope and delivery status

This record covers the two preparation kernels in
`ops/triton/spec_decode/prepare_dfly_inputs.py` and the seven model computation
kernels in `models/hy_v4_flash/dfly_ops.py`. It is a model-specific correctness
and maintainability change. It does not claim an operator or model speedup.

The existing production callers remain integrated: `FlashDFlySpeculator`
selects fused preparation or its Torch reference; `DFlyFusion`,
`DFlyHiddenCorrection`, `DFlyLayer` and the native C8 paths use the public
computation wrappers. Model mathematical kernels retain their model ownership;
runner preparation remains under `ops/triton/spec_decode`, with no new `v2`
namespace. New operator documents follow the repository template.

This revision fixes poisoned/empty history, defines invalid history ranks,
checks metadata before launch, and removes unnecessary value specialization.
The attention chunk control is centralized in `envs.py`; no global runtime
hooks, process controls or model-wide fallback toggles are added. Norm weights and read-only input
contents, dtype and layout are preserved. Preparation output writes are
explicitly documented; computation outputs are freshly allocated.

## Operator contracts

- [compact_draft_c8_rows](../../../vllm_ascend/ops/triton/docs/compact_draft_c8_rows.md)
- [count_history_candidates](../../../vllm_ascend/ops/triton/docs/count_history_candidates.md)
- [dual_rms_concat](../../../vllm_ascend/ops/triton/docs/dual_rms_concat.md)
- [gated_residual](../../../vllm_ascend/ops/triton/docs/gated_residual.md)
- [merge_c8_partitions](../../../vllm_ascend/ops/triton/docs/merge_c8_partitions.md)
- [pack_c8_history_pool](../../../vllm_ascend/ops/triton/docs/pack_c8_history_pool.md)
- [prepare_dfly_c8_metadata](../../../vllm_ascend/ops/triton/docs/prepare_dfly_c8_metadata.md)
- [prepare_dfly_query](../../../vllm_ascend/ops/triton/docs/prepare_dfly_query.md)
- [rounded_add_rms_norm](../../../vllm_ascend/ops/triton/docs/rounded_add_rms_norm.md)

## Acceptance evidence

| Requirement | Current evidence | Remaining work |
| --- | --- | --- |
| Metadata, index and byte correctness | CPU Triton interpreter and rejection-path tests; exact comparisons | Repeat real compiled kernels on applicable NPU families |
| Floating operator accuracy | Independent FP64 references, output rounding, both numerical acceptance conditions | Repeat with the NPU compiler; include native C8 empty-history comparison |
| Cross-device compatibility | No new device-family restriction in the kernels; existing caller capability/fallback paths retained | A2/A3/950PR/950DT results where the dtype/native backend is applicable |
| GPQA model accuracy | Not run for this revision | Same dataset revision/split/seed/prompts/template and generation config for baseline and modified trees |
| Single-operator performance | Preparation microbenchmarks below and a reproducible baseline-source harness | Complete current-tip comparisons for all model computation operators |
| GSM8K model performance | Not run for this revision | Report TTFT/TPOT/latency or throughput and percentage change; keep accuracy evaluation separate |
| JIT specialization white box | Table below and source argument checks | Validate actual backend specialization metadata |
| JIT workload black box | Not run; no serving-stage compilation count claimed | Capture actual GPQA shapes, types, alignment classes, constexpr and compiler options; separate startup/serving events |
| Explicit JIT warmup | Not used; no compile-free serving claim | If necessary after variant/performance validation, use shared wrappers and registration; test key space, registration window and runtime coverage |

## December 2 component validation

The branch was rebased onto `05f2f71424d1b897eb3832b00ae23fbdbbff85c7`.
The paired vLLM source is `a6161098b8a18f413a91205392e33cdf8fff3238`
from `ShySummer/vllm-dev`. The validation environment uses Python 3.12.13,
torch 2.10.0+cpu, torch-npu 2.10.0.post7, triton-ascend 3.6.0.post2,
CANN 9.3.0 and Ascend 950DT.

After rebase, 324 CPU/interpreter regression cases passed across preparation,
DFly DP alignment, graph orchestration, quantization loading, layout and model
reference suites. An additional 82 CPU Triton-interpreter numerical and input-preservation
cases passed with the standalone operator test directory as `confcutdir`.
Two legacy native-context cases were deselected. The real
NPU attention case was excluded from that CPU command and then passed
separately: `test_draft_c8_split_matches_gathered_attention` compares the
split C8 path with gathered attention on 950DT. This does not establish full
model accuracy or execution on other NPU families.

Preparation microbenchmarks used 100 warm calls and host wall time including
dispatch and a final synchronization. Both paths used identical inputs on
950DT. These exclude model computation and vocabulary collectives.

| Preparation case | Torch reference | Changed path | Time reduction |
| --- | ---: | ---: | ---: |
| Metadata: 3 real requests, bucket 4 | 0.315 ms | 0.041 ms | 87.1% |
| Five-layer idle query and metadata, bucket 6 | 0.254 ms | 0.116 ms | 54.2% |

The microbenchmarks precede the latest upstream rebase; the relevant
preparation logic is retained. Current-tip model throughput, TTFT, TPOT and
ITL, model GPQA/GSM8K accuracy, full applicable-device coverage and workload
JIT audits remain pending. Historical model/profiling runs are not acceptance
evidence for the final source snapshot.

## Numerical policy

For floating outputs, at least 99% of elements must satisfy
`abs(actual-golden) <= atol + rtol*abs(golden)` and the maximum absolute error
must not exceed the explicit limit below. This applies to computed residuals
as well as normalized outputs. Byte movement, integer/index output, copied
hidden values and input preservation use exact comparisons.

| Output dtype | rtol | atol | Maximum absolute error |
| --- | --- | --- | --- |
| FP16 | 2^-9 | 2^-9 | 0.1 |
| BF16 | 2^-6 | 2^-6 | 1 |
| FP32 | 2^-10 | 2^-16 | 0.01 |

The test attaches individual floating-check metrics to JUnit properties.
C8 merge tests independently construct a dense joint softmax and explicitly
poison unused partitions with NaN, Inf and large values. Copy/index tests check
duplicates, padding, stable ordering and real page remapping. Tests also cover
model hidden width 3072, query widths 6/17, head counts 4/32 and topk 2048.
CPU interpretation is supplemental and cannot establish backend numerical or
performance behavior.

## Specialization white box

| Kernel | Necessary constexpr | Runtime values excluded from specialization |
| --- | --- | --- |
| `_compact_c8_indices_kernel` | `BLOCK` | `num_candidates` |
| `_history_counts_kernel` | `BLOCK` | `candidates`, `selected_stride` |
| `_pack_c8_pool_kernel` | `ROW_BYTES`, `BLOCK` | `candidates`, `block_size`, `cache_width`, `pool_rows_per_request`, `table_stride`, `selected_stride` |
| `_merge_partitions_kernel` | `VALUE_DIM`, `BLOCK` | `num_query_per_req`, `num_heads` |
| `_dual_rms_concat_kernel` | `HIDDEN_SIZE`, `BLOCK` | `a_stride`, `b_stride`, `a_col`, `b_col` |
| `_gated_residual_kernel` | `HIDDEN_SIZE`, `BLOCK` | `num_elements`, `anchor_row`, `anchor_col`, `branch_row`, `branch_col`, `gate_stride` |
| `_rounded_add_rms_kernel` | `HIDDEN_SIZE`, `BLOCK` | `hidden_row_stride`, `hidden_col_stride`, `residual_row_stride`, `residual_col_stride` |
| `_prepare_query_kernel` | `WIDTH`, `QUERY_BLOCK`, `HIDDEN`, `MROPE_DIMS`, `HIDDEN_BLOCK` | `num_reqs`, `padded_batch`, `hidden_in_stride`, `hidden_out_stride`, `previous_stride`, `mrope_stride`, `mask_token_id`, `max_model_len` |
| `_prepare_c8_metadata_kernel` | `WIDTH`, `TOPK`, `WINDOW`, `TABLE_COLS`, `OUT_WIDTH`, `BLOCK` | `num_reqs`, `snapshot_stride`, `snapshot_col_stride`, `table_in_stride`, `table_in_col_stride`, `table_out_stride` |

Reduction/tile geometry is static because it sizes `tl.arange` or controls the
structured query layout. The 256/1024-element tiles retain the existing launch
policy; this revision makes no measured tuning claim. `num_warps` and FP fusion
options are also unchanged. Counts, strides, mask token and context limit do
not need a new value-specific binary. RMS epsilon is an ordinary floating
argument. There is no autotuner in these kernels.

Within a fixed model configuration, changing request count or pointer contents
should reuse the corresponding specialization. New dtype, pointer alignment
class, query/hidden/candidate geometry, tile/launch option, compiler, source or
target device can still produce a new binary. Scalar type changes outside the
configured model range can also create variants. A Tensor address by itself
is not a complete-address specialization key. Grid variation is not counted
as recompilation without corresponding backend evidence.

The actual runtime compilation and cache-load counts are pending. A proper
black-box record must include kernel/source identity, phase, input shapes,
dtypes, strides, pointer alignment classes, scalar types/specialization classes,
constexpr and effective compiler options. Count cache loads, actual compilation
and autotuning separately; never infer serving compilation from startup graph
capture. Do not install undeclared hooks into production globals.

## Validation commands

Run from the repository with the installed vLLM/CANN environment sourced.

```bash
# No NPU allocation: supplemental semantics and metadata rejection.
TRITON_INTERPRET=1 OMP_NUM_THREADS=1 pytest -q \
  tests/ut/models/test_hy_v4_flash_prepare_kernels.py \
  tests/ut/ops/triton/test_prepare_dfly_inputs.py \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_ops.py \
  --junitxml=hy4-triton-cpu.xml -o junit_family=legacy

# Real NPU: run only after shared jobs have finished.
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_ops.py

# Baseline directory contains the exact frozen pre-change source files.
python benchmarks/kernels/benchmark_hy4_dfly_ops.py \
  --baseline-dir /path/to/frozen-pre-change-tree \
  --batches 1 4 6 --query-width 6 --hidden-size 3072 --heads 32 \
  --warmup 20 --iterations 100 --repeats 7 --output hy4-dfly-op-perf.json
```

The benchmark uses the original Triton wrappers as baseline, not an artificially
slow FP64 accuracy reference. It alternates baseline/modified order after warmup,
synchronizes equal iteration chunks, and records per-call wall latency including
wrapper/allocation cost plus versions, workload and source SHA256. It does not
run native model inference or claim end-to-end gains. Hardware accuracy must
pass separately before interpreting its timing.

## Model evaluation protocol

Freeze the complete baseline working tree, including its existing local edits;
comparing an unrelated branch head would mix the effect of this patch with
DFly/LMHeadTP changes. Apply only this incremental patch for the modified run.
Use the same weight revision, vLLM/Ascend/CANN/Triton/torch versions, devices,
TP1/DP8/LMHeadTP8 configuration, dtype/quantization, speculative token count,
context/KV-cache settings, batch/concurrency and prompt/generation settings.
Do not run baseline and modified servers concurrently on the shared NPUs.

For GPQA record dataset version/split, sample IDs/count, few-shot count, chat
format/reasoning setting, generation length/temperature/seed and answer scoring;
report accuracy for both trees. For GSM8K performance record input/output-token
distribution, concurrency/request rate, warmup, sample count and timing metric;
report relative latency/throughput changes. No dataset, model accuracy or model
performance result is fabricated in this record.

## Warmup follow-up and lifecycle

First check accuracy and performance after the reduced specialization policy,
then enumerate necessary variants from actual serving metadata. Use the
[upstream JIT warmup contract](https://docs.vllm.ai/en/latest/contributing/jit_kernel_warmup/)
and the installed branch's `AscendTritonJitKernel`: registration is metadata-only,
compilation belongs to the framework startup phase, and warmup/runtime must
share dispatch. Add tests for key coverage, real registration windows and
serving reuse before claiming warmup integration. No dummy tensor allocation or
ad-hoc inference launch should be introduced as compile-only warmup.

Replace these local model-specific operators when the upstream DFly equivalents
satisfy the same interfaces and acceptance evidence. Migrate caller imports,
tests and registrations together, then remove this adaptation. Pending device,
model and compilation evidence remains a merge blocker under the stated quality
requirements; CPU checks alone are not a complete merge qualification.

## Recorded CPU validation

The final CPU-only run passed **367 tests** with no failures or errors;
one native C8 attention test was deliberately deselected. This includes
preparation/reference, operator, input-rejection, DP graph, LMHeadTP and
ACLGraph contract tests. It does not execute native attention or an NPU graph.
The 14 warnings concern pre-existing TorchScript deprecation. Ruff 0.14.0
lint/format checks passed for the seven changed Python files. All nine operator
documents contain the required template sections; 22 added local links resolve.
The complete repository `format.sh ci` and hardware CI have not been run.

All recorded nonempty floating checks achieved **100%** mixed-tolerance
compliance. Observed maximum errors, aggregated across cases, are below.
These are CPU-interpreter measurements only.

| Computed output | FP16 max abs | BF16 max abs | FP32 max abs |
| --- | --- | --- | --- |
| `dual_rms_concat` | 0.001953125 | 0.0625 | 9.5367432e-07 |
| `gated_residual` | 0 | 0.125 | 0 |
| `rounded_add_rms_norm.updated` | 0 | 0.03125 | 0 |
| `rounded_add_rms_norm` | 0.0009765625 | 0.125 | 9.5367432e-07 |
| `merge_c8_partitions` | 0.001953125 | 0.015625 | 3.5762787e-07 |

Exact copying/index/preservation assertions also passed. Test cases cover
INT32/INT64 source categories, three-dimensional query packing, actual model
C8 candidate count 2048, empty/poisoned history and physical page remapping.
Raw JUnit, the CPU log, the aggregated numerical report, source manifests and
the incremental patch are retained in the task's `outputs/triton_quality`
evidence directory and copied beside the server's validation staging tree.
