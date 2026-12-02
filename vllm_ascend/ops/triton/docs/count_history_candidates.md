# count_history_candidates

## Description

- **Function**: Build history ranks shared by the queries of each request.
- **Formula**: valid[j]=(0 <= selected[b,0,j] < anchor[b]); rank=cumsum(valid)-1 for valid columns, otherwise -1.
- **Algorithm flow**: Read query zero; compute a stable prefix rank; reduce count; set native length=max(count,1); mark activity if any label is nonnegative, including local labels.
- **Scope/caller**: Model-specific HY4 Flash DFly. draft_c8_attention_split before packing the target-cache history.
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
| selected | Input | Query-zero holds history shared by every query | INT32/INT64 | [B,Q,C] |
| anchors | Input | Exclusive upper position bound of history | INT32/INT64 | [B] |
| return | Output | Ranks, counts, native lengths, activity | INT32, INT32, INT32, BOOL | [B,C], [B], [B], [B] |

## Constraints

Q,C>0. Selected last dimension and anchors must be contiguous for Triton; other layouts use Torch. Invalid ranks are defined as -1. Local-only requests can be active with count=0.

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

- **Reference/criterion**: All returned integers and flags: exact equality.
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

These outputs contain only bytes, indices, counts or flags; acceptance uses
exact equality, including padding/empty-placeholder semantics.

## Specialization and warmup

See [the validation and specialization record](../../../../docs/source/developer_guide/hy4_triton_validation.md).
Batch counts and address strides are runtime values; reduction geometry and
necessary tile dimensions remain compile-time. Warmup is not added in this
revision: device compilation metadata and steady-state performance must first
confirm the necessary variant set. Startup graph capture is not counted as
proof of explicit JIT warmup registration or zero serving-stage compilation.
