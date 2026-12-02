# pack_c8_history_pool

## Description

- **Function**: Gather physical paged-cache history rows into one pool per request.
- **Formula**: physical=table[b,position//block_size]*block_size+position%block_size; pool[b*rows_per_request+rank]=cache[physical,:row_bytes].
- **Algorithm flow**: Gather valid history rows using precomputed ranks; initialize exactly one zero placeholder when count=0. The zeroing writer and valid gather writers are disjoint.
- **Scope/caller**: Model-specific HY4 Flash DFly. draft_c8_attention_split; counts come from count_history_candidates.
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
| cache | Input | Physical byte-cache rows; padding bytes after row_bytes are not copied | UINT8 | [physical_rows,cache_width] |
| block_table | Input | Logical page to physical block mapping | INT32/INT64 | [B,page_capacity] |
| block_size | Attribute | Positive rows per physical block | int | scalar |
| selected | Input | Candidate labels; only query-zero history is gathered | INT32/INT64 | [B,Q,C] |
| anchors | Input | History upper bound | INT32/INT64 | [B] |
| ranks | Input | Stable valid ranks, -1 elsewhere | INT32 | [B,C] |
| rows_per_request | Attribute | Allocated pool rows per request, at least C | int | scalar |
| row_bytes | Attribute | Copied byte width, positive and no larger than cache width | int | scalar |
| counts | Input | Keyword-only valid history counts from the same selected/anchors | INT32 | [B] |
| return | Output | New byte pool | UINT8 | [B*rows_per_request,row_bytes] |

## Constraints

All tensors share a device. Selected/table last strides must be 1; cache/ranks/counts/anchors are contiguous for Triton, otherwise use Torch. Caller guarantees valid page/slot addresses and matching ranks/counts; no device-to-host bounds scan is performed. Only the valid prefix and the count=0 placeholder are defined; native lengths must exclude remaining scratch. The Torch dynamic-index fallback is not advertised for graph capture.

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

- **Reference/criterion**: Defined byte rows: exact equality, including duplicates and empty placeholders.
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
