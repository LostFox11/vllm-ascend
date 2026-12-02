# prepare_dfly_c8_metadata

## Description

- **Function**: Fuse DFly sparse-index and page-table preparation.
- **Formula**: History retains 0<=position<anchor-window; local window covers max(anchor-window+j,-1); draft tail includes anchor+k only for k<=query_offset. Inactive rows are all -1.
- **Algorithm flow**: Validate metadata without device-to-host reads; compute one
  request /query per program and fill its complete index row;
  write the declared outputs. Return False before any writes for unsupported metadata.
- **Scope/caller**: HY4 Flash DFly `FlashDFlySpeculator` in worker/v2.
- **Supported modes**: Portable Triton data/integer operations intended for
  applicable A2/A3/950PR/950DT paths. Non-NPU or unsupported layouts return
  False and the caller uses its existing Torch reference. CPU interpreter validation and compiled 950DT checks for the
  idle-query/capacity-prefix follow-up are recorded; other NPU validation is pending.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| snapshot | Input | Target sparse-index snapshot; may be None when num_reqs=0 | INT32/INT64 | [target_rows,TOPK] |
| current | Input | Target page table; may be None when num_reqs=0 | INT32/INT64 | [>=num_reqs,>=table_columns] |
| table | Output | Native page table; real rows copied and padding rows zeroed | INT32 | [>=batch,table_columns] |
| indices | Output | History + local window + causal draft indices | INT64 | [>=batch,Q,TOPK+window+Q] |
| active | Input | Request activity | BOOL | [>=batch] |
| sources, anchors | Input | Target source-row and next-query position | INT64 | [>=batch] |
| num_reqs, batch | Attribute | Real/padded request counts | int | 0<=num_reqs<=batch; batch>0 |
| window | Attribute | Local history window | int | >=0 |
| return | Output | True if written, otherwise False without writes | bool | scalar |

## Constraints

indices and table prefixes described above; all other inputs are unchanged. Table conversion to INT32 is explicit and requires physical block identifiers to fit INT32.

All tensors share the indices output device. Vector metadata and output
buffers must be contiguous; input table/snapshot row and column strides are
supported.
No dtype/layout/content of read-only inputs is changed. Caller-owned output
buffers must not overlap read-only inputs. Mapping IDs and source/page indices
must address the supplied input capacities; the wrapper validates shapes and
capacities, not device-side content bounds. Graph capture requires stable
buffer addresses and declared dimensions. A zero-request call clears only the output prefixes without reading target inputs or stale activity. The production caller reuses an already-empty prefix on idle replicas; it clears buffers only after real work or when the required empty prefix grows. Buffer ownership and this invalidation state belong to one speculator instance. Transition clears retain the faster Torch fill path measured on 950DT.

## Origin and Differences

- **Origin**: Fused implementation of
  `build_reuse_indices` and the existing page-table copy reference.
- **Differences**: Writes preallocated output buffers directly instead of a
  staging chain. This is model-specific preparation, not a generic sampler.
- **Lifecycle**: Replace with the upstream DFly preparation when its interface
  and device semantics match; update callers and tests before removal.

## Test Cases

Reference: existing Torch `build_reuse_indices` plus explicit table copies.
Indices and table values are compared exactly (`rtol=atol=0`).

```bash
TRITON_INTERPRET=1 OMP_NUM_THREADS=1 pytest -q \
  tests/ut/models/test_hy_v4_flash_prepare_kernels.py \
  tests/ut/ops/triton/test_prepare_dfly_inputs.py
```

Cases cover query causality, source remapping, padded/inactive requests,
strided snapshot/table input, INT32/INT64 input categories, TOPK=2048,
window=0/7/128 and rejected metadata with no output mutation.
Compiled 950DT follow-up checks cover BF16 idle query copies and INT32/INT64
metadata/prefix behavior. Other device and full-model validation remains pending.

## Specialization and warmup

Request counts and address strides are runtime arguments with value
specialization disabled. Query/reduction geometry
and tile sizes remain constexpr. See [validation record](../../../../docs/source/developer_guide/hy4_triton_validation.md)
for exact conditions and outstanding compilation-counter/warmup work.
