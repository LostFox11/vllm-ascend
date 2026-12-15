# HY4 Flash vocab

## Description

- **Function**: Map global token IDs into a rank-local HY4 vocabulary shard and
  produce the corresponding invalid-token mask or padded zero-row index.
- **Location and caller**: [implementation](../hy_v4_flash/vocab.py), called by
  the HY4 [vocabulary adapter](../../../models/hy_v4_flash/vocab.py). Shared
  C8/IndexPool/Engram operators belong to prerequisite PR #25711.
- **Formula**: original IDs map to `token - org_start`; added IDs map to
  `token - added_start + added_local`. IDs outside both ranges take
  `invalid_index` and are reported as invalid.
- **Algorithm flow**: The wrapper allocates local indices (and optionally a
  mask), selects the requested output representation, and launches the Triton
  mapping over tiles of 512 IDs. With `padding_index` it writes indices into
  the local zero row; otherwise it emits BOOL invalidity masks.
- **Supported modes**: tested on Ascend 950DT with CANN 9.3, torch/torch_npu
  2.13 and Triton 3.6. A2/A3 and 950PR are unqualified.

## Parameters

```python
vocab_indices(tokens, shard, *, padding_index=None)
```

`T` is the number of token IDs. `shard` is the vocabulary shard metadata
carrying the original/added ranges and original padding extent.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| tokens | Input | Global token IDs [T] | INT32/INT64 | Contiguous |
| shard | Attribute | Original/added ranges plus original padding extent | ShardIndices | Host metadata |
| padding_index | Attribute | Local zero row, or None to emit a mask | int or None | Scalar |
| return | Output | INT64 indices + BOOL mask, or INT32 indices + None | Integer/BOOL | New [T] buffers |

`rank_local_vocab_index` is the internal row mapping helper used by the JIT
kernel; model callers import only `vocab_indices`.

## Constraints

The ID ranges must describe disjoint, ordered original and added vocabulary
segments for the selected shard. Invalid IDs are retained as indices for the
masked path or redirected to the padded zero row when requested. Inputs are
read-only; every call allocates new buffers. The host wrapper trusts the shard
metadata contract and keeps token count and shard boundaries as runtime values.

### JIT specialization

| Kernel | Explicit compile-time inputs | Runtime variability |
| --- | --- | --- |
| `_hy4_vocab_indices` | Tile=512 and whether to emit a mask | Token count and shard boundaries are not specialized |

The kernel is a model-local wrapper, not a global Triton override.

## Origin and Differences

The operation originates from #24524 at
`a006d90aaf4895c44d41609d31c1710e2959164a`, split into this model-owned
operator module. It preserves the existing shard mapping and padding semantics;
no new environment variable, config or warmup registration is introduced.
Shared operators are inherited from #25711.

## Test Cases

CPU host tests live in
[`tests/ut/ops/triton/hy_v4_flash/test_vocab.py`](../../../../tests/ut/ops/triton/hy_v4_flash/test_vocab.py);
the NPU case exercises 1/48/96/511/512/513/4096/16384 rows, TP4 shard
boundaries and both mask and zero-row representations.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/triton/hy_v4_flash/test_vocab.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_native_operators.py
pytest -sv tests/e2e/pull_request/one_card/ops/test_hy4_native_operators.py
```

## Example

```python
from vllm_ascend.ops.triton.hy_v4_flash.vocab import vocab_indices

indices, invalid = vocab_indices(tokens, layer.shard_indices)
```
