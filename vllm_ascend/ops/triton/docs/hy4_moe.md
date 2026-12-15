# HY4 Flash moe

## Description

- **Function**: Mask routing weights for the model-opted local expert mask path.
- **Location and caller**: [implementation](../hy_v4_flash/moe.py), called by
  the HY4 [MoE adapter](../../../models/hy_v4_flash/moe.py). Shared
  C8/IndexPool/Engram operators belong to prerequisite PR #25711.
- **Formula**: `weight * (expert_map[expert_id] != -1)` for each routing entry.
  Negative `expert_id` follows Python indexing and maps to `expert_id + E`.
- **Algorithm flow**: Convert IDs to INT32, normalize negative expert IDs,
  load the local expert mapping and multiply the routing weight by a 0/1 local
  mask. The output can preserve the input floating dtype or request BF16.
- **Supported modes**: tested on Ascend 950DT with CANN 9.3, torch/torch_npu
  2.13 and Triton 3.6. A2/A3 and 950PR are unqualified.

## Parameters

```python
mask_local_experts(expert_map, ids, weights, *, dtype=None)
```

`T` is active tokens, `K` is routed experts per row and `E` is the global
expert count. Inputs are contiguous on the selected NPU.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| expert_map | Input | Local expert indices or -1 [E] | INT32 | Contiguous |
| ids | Input | Expert IDs [T,K], -E <= id < E | INT32/INT64 | Contiguous |
| weights | Input | Routing weights [T,K] | FP32 | Contiguous |
| dtype | Attribute | Optional output dtype | dtype or None | Scalar |
| return | Output | Masked weights [T,K] | Input dtype or requested BF16 | New storage |

## Constraints

Model shapes are `E=512` and `K=16`. The mapping uses local indices, and
negative IDs are normalized before lookup. Inputs are read-only; output is a
fresh tensor. Empty inputs are valid. The wrapper trusts the caller's contiguous
layout and dtype contract and does not revalidate shapes on every decode step.

### JIT specialization

| Kernel | Explicit compile-time inputs | Runtime variability |
| --- | --- | --- |
| `_mask_local_experts` | Expert extent and block=1024 | Element count is not specialized |

The kernel is a model-local wrapper, not a global Triton override. JIT launch
errors propagate to the caller.

## Origin and Differences

The operation originates from #24524 at
`a006d90aaf4895c44d41609d31c1710e2959164a`, split into this model-owned
operator module. It preserves the existing masking and negative-index
semantics; no new environment variable, config or warmup registration is
introduced. Shared operators are inherited from #25711.

## Test Cases

CPU host tests live in
[`tests/ut/ops/triton/hy_v4_flash/test_moe.py`](../../../../tests/ut/ops/triton/hy_v4_flash/test_moe.py);
the NPU case exercises TP4 shard boundaries, 512 experts, Top-16 and negative
IDs through the shared expert-mask test.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/triton/hy_v4_flash/test_moe.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_native_operators.py
pytest -sv tests/e2e/pull_request/one_card/ops/test_hy4_native_operators.py
```

## Example

```python
from vllm_ascend.ops.triton.hy_v4_flash.moe import mask_local_experts

masked = mask_local_experts(expert_map, ids, weights, dtype=torch.bfloat16)
```
