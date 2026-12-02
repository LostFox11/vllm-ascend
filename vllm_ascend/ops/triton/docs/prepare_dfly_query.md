# prepare_dfly_query

## Description

- **Function**: Fuse DFly token, position, padding, anchor and hidden-row preparation.
- **Formula**: source=end-rejected-1; anchor=target_position[source]+1; active=(num_sampled>0 and anchor+Q<=max_model_len). Query token zero is the previous sampled token, later slots are mask_token_id.
- **Algorithm flow**: Validate metadata without device-to-host reads; compute one
  request per program and copy its hidden row;
  write the declared outputs. Return False before any writes for unsupported metadata.
- **Scope/caller**: HY4 Flash DFly `FlashDFlySpeculator` in worker/v2.
- **Supported modes**: Portable Triton data/integer operations intended for
  applicable A2/A3/950PR/950DT paths. Non-NPU or unsupported layouts return
  False and the caller uses its existing Torch reference. CPU interpreter validation and compiled 950DT checks for the
  idle-query/capacity-prefix follow-up are recorded; other NPU validation is pending.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| spec | Input/Output | DFly speculator holding the output buffers/configuration | object | input buffers and hidden/mRoPE scratch |
| inputs | Input | Target boundaries/positions/state mapping, sampling/rejection data, previous token and hidden rows; None for an idle replica | INT32/INT64 and floating | DFlyProposeInputs |
| num_reqs | Attribute | Real request count | int | 0 <= num_reqs <= padded_batch |
| padded_batch | Attribute | Common graph/eager request span | int | >= num_reqs |
| return | Output | True means defined output prefixes were written; False means no writes | bool | scalar |

## Constraints

input_ids INT32 [P*Q], positions INT64 [P*Q], is_padding BOOL [P*Q], query_start_loc INT32 [P+1], seq_lens INT32 [P], target_hidden_states [P,D] in the source floating dtype, activity BOOL/source_rows INT64/anchors INT64 [P], plus optional INT64 mRoPE [M,P*Q]. Only these prefixes are written; capacity tails are untouched.

All tensors share the speculator/output device. Vector metadata and output
buffers must be contiguous; hidden row strides are supported as checked by the
wrapper. Hidden copies support FP16/BF16/FP32.
No dtype/layout/content of read-only inputs is changed. Caller-owned output
buffers must not overlap read-only inputs. Mapping IDs and source/page indices
must address the supplied input capacities; the wrapper validates shapes and
capacities, not device-side content bounds. Graph capture requires stable
buffer addresses and declared dimensions. Idle requests use the fused kernel with masked input reads and typed aliases of the output buffers. No target input or RoPE delta is required; query tokens, positions, flags, hidden rows and optional mRoPE output are initialized exactly as in the reference. Unsupported output metadata still uses the reference path.

## Origin and Differences

- **Origin**: Fused implementation of
  `FlashDFlySpeculator._prepare_query_reference`.
- **Differences**: Writes preallocated output buffers directly instead of a
  staging chain. This is model-specific preparation, not a generic sampler.
- **Lifecycle**: Replace with the upstream DFly preparation when its interface
  and device semantics match; update callers and tests before removal.

## Test Cases

Reference: independent existing Torch preparation. All bytes, integers, flags,
and hidden-row copies are compared exactly (`rtol=atol=0`), including copied
floating values. Numeric tolerance is not used for these copy operations.

```bash
TRITON_INTERPRET=1 OMP_NUM_THREADS=1 pytest -q \
  tests/ut/models/test_hy_v4_flash_prepare_kernels.py \
  tests/ut/ops/triton/test_prepare_dfly_inputs.py
```

Cases cover Q=1/6/17, model D=3072, FP16/BF16/FP32 hidden rows,
0/positive mRoPE dimensions, request remapping, padding/shrink, rejection,
context-length boundaries, strided inputs, TOPK=2048/window=128 and rejected
metadata with no output mutation. Compiled 950DT follow-up checks cover BF16 idle query copies and INT32/INT64
metadata/prefix behavior. Other device and full-model validation remains pending.

## Specialization and warmup

Request counts, batch spans, model limits, token IDs and address strides are
runtime arguments with value specialization disabled. Query/reduction geometry
and tile sizes remain constexpr. See [validation record](../../../../docs/source/developer_guide/hy4_triton_validation.md)
for exact conditions and outstanding compilation-counter/warmup work.
