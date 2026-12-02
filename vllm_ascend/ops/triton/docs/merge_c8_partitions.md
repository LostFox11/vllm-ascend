# merge_c8_partitions

## Description

- **Function**: Merge normalized history/local attention partitions with their softmax statistics.
- **Formula**: m=max(m_h,m_l); w_p=exp(m_p-m)*sum_p; output=(w_h*out_h+w_l*out_l)/max(w_h+w_l,1e-30). Empty history has weight zero; inactive output is zero.
- **Algorithm flow**: Mask unused maxima, sums and values before arithmetic; rescale to a common maximum; combine numerators and denominators; cast once to output dtype.
- **Scope/caller**: Model-specific HY4 Flash DFly. draft_c8_attention_split after two native C8 attention calls.
- **Supported modes**: No device-family check is added to these Triton kernels.
  Intended applicable NPU families are A2, A3, 950PR and 950DT where the
  caller's dtype/backend prerequisites are met. Full native C8 model paths
  still require the caller's existing native-operator capability selection.
  This revision has CPU-interpreter coverage only; per-family hardware
  certification remains pending. No A2/A3/950PR result is claimed.

## Parameters

All listed inputs/attributes are required. Tensor inputs are read-only.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| history, local | Input | Normalized partition outputs | FP16/BF16/FP32, same dtype | [T,H,D] |
| history_stats, local_stats | Input | Each pair is (maximum, unnormalized exponential sum) | FP32 | two tensors, each T*H elements |
| counts | Input | Valid history count per request | INT32 | [T/width] |
| active | Input | Request output activity | BOOL | [T/width] |
| width | Attribute | Queries per request; positive and divides T | int | scalar |
| return | Output | New contiguous merged output | same as history | [T,H,D] |

## Constraints

H,D>0. All tensors share a device. Contiguous tensors use Triton; other layouts use Torch. Arbitrary NaN/Inf payloads in empty history or inactive partitions are ignored before arithmetic. Active, nonempty partition statistics must describe the supplied normalized output. Production D=512; boundary D=19 tests masked tails.

Triton kernels are launched only through these Python wrappers in
`vllm_ascend/models/hy_v4_flash/dfly_ops.py`. Returned buffers are new and do
not alias inputs. Invalid metadata raises `ValueError` before launch.
C8 address-value bounds are caller preconditions, not host synchronization.
Valid Triton paths can be captured with stable shapes/buffers. CPU interpreter
results do not establish native graph/device compatibility.

## Origin and Differences

- **Origin**: Implemented for the HY4 Flash draft path using the corresponding
  Torch computation or paged C8 semantics as reference; not copied from an
  unrelated Triton operator.
- **Differences**: Fuses the described preparation/computation and uses the
  project's native C8 interface where selected by the model. This is a
  model-specific adaptation, not a framework-wide operator replacement.
- **Lifecycle**: Retire this local implementation when the upstream DFly path
  provides equivalent functionality with accepted device, precision and
  performance coverage; switch callers/tests before removing it.

## Test Cases

- **Reference/criterion**: Floating numeric policy below; empty-history passthrough and inactive zeros are additionally checked exactly.
- **Tests**: `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_ops.py`.
  Includes D=3072 model geometry, noncontiguous inputs, empty batches,
  padding, duplicate labels, page remapping, empty/poisoned history,
  model query widths 6/17 and local head counts 4/32 where relevant.

```bash
# Supplemental CPU semantics; does not run NPU kernels.
TRITON_INTERPRET=1 OMP_NUM_THREADS=1 pytest -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_ops.py
# Real-device entry; run separately on each applicable family.
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_ops.py
```

For floating outputs both conditions must hold: at least 99% of elements satisfy
`abs(actual-golden) <= atol + rtol*abs(golden)`, and every absolute error is at
most the listed maximum. Input-preservation and integer/byte outputs are exact.

| Output | rtol | atol | Maximum absolute error |
| --- | --- | --- | --- |
| FP16 | 2^-9 | 2^-9 | 0.1 |
| BF16 | 2^-6 | 2^-6 | 1 |
| FP32 | 2^-10 | 2^-16 | 0.01 |

## Specialization and warmup

See [the validation and specialization record](../../../../docs/source/developer_guide/hy4_triton_validation.md).
Batch counts and address strides are runtime values; reduction geometry and
necessary tile dimensions remain compile-time. Warmup is not added in this
revision: device compilation metadata and steady-state performance must first
confirm the necessary variant set. Startup graph capture is not counted as
proof of explicit JIT warmup registration or zero serving-stage compilation.
