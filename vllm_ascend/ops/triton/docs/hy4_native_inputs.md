# HY4 Flash native_inputs

## Description

- **Function**: Prepare the executor-owned target embedding buffer before model
  execution.
- **Location and caller**: [implementation](../hy_v4_flash/native_inputs.py),
  called from the HY4
  [model state](../../../models/hy_v4_flash/model_state.py). Shared
  C8/IndexPool/Engram operators belong to prerequisite PR #25711.
- **Formula**: for each scheduled target row, clamp a negative ID to row zero
  and copy `weight[token, :]` into the corresponding output row. Other rows and
  padding remain untouched.
- **Algorithm flow**: The model state selects active target rows and supplies
  the registered embedding table and output buffer. The wrapper launches one
  copy per active row and keeps ID/weight/output strides in the launch metadata.
- **Supported modes**: tested on Ascend 950DT with CANN 9.3, torch/torch_npu
  2.13 and Triton 3.6. A2/A3 and 950PR are unqualified.

## Parameters

```python
prepare_target_embeddings(ids, weight, output)
```

`T` is the active row count and `D` is hidden width.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| ids | Input | IDs [T]; discarded negative IDs select row zero | INT32/INT64 | Positive stride |
| weight | Input | Registered unquantized table [vocabulary,D] | FP16/BF16/FP32 | Positive strides |
| output | Input/Output | Executor buffer [capacity,D], capacity >= T | FP16/BF16/FP32 | Positive strides |

## Constraints

`output.shape[0]` must accommodate every active row; caller-selected mapping
entries with no scheduled tokens do not write output. Empty input is a no-op.
The wrapper updates only active output rows and leaves padding and strided
backing columns untouched. `ids` may be strided, while weight and output may use
independent positive row/column strides.

Input preparation runs through ModelState before model execution; it is not a
graph update hook. Callers own all storage lifetimes.

### JIT specialization

| Kernel | Explicit compile-time inputs | Runtime variability |
| --- | --- | --- |
| `_target_embedding_prepare_kernel` | ID/weight/output strides, width and block=256 | Token count changes only the grid |

The kernel is a model-local wrapper, not a global Triton override.

## Origin and Differences

The operation originates from #24524 at
`a006d90aaf4895c44d41609d31c1710e2959164a`, split into this model-owned
operator module. It preserves the executor-owned target embedding preparation;
no new environment variable, config or warmup registration is introduced.
Shared operators are inherited from #25711.

## Test Cases

CPU host tests live in
[`tests/ut/ops/triton/hy_v4_flash/test_native_inputs.py`](../../../../tests/ut/ops/triton/hy_v4_flash/test_native_inputs.py);
the NPU case covers empty/1/48/96 tokens, FP16/BF16/FP32 input/output, strided
IDs/weights/output and untouched padding.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/triton/hy_v4_flash/test_native_inputs.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_native_operators.py
pytest -sv tests/e2e/pull_request/one_card/ops/test_hy4_native_operators.py
```

## Example

```python
from vllm_ascend.ops.triton.hy_v4_flash.native_inputs import prepare_target_embeddings

prepare_target_embeddings(ids, embedding.weight, target_embeddings)
```
