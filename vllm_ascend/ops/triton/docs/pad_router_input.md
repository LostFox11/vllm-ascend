# pad_router_input

## Description

- **Function** — Prepare the fixed FP32 tile for the HY4 Flash Decode MoE router.
- **Formula** — For input with `R` rows, `output[i, j] = float32(x[i, j])` when `i < R` and zero otherwise.
- **Algorithm flow** — Each of 96 programs loads 2,048 contiguous elements with a zero fill beyond the input, converts to FP32 and writes one complete tile segment.
- **Supported modes** — HY4 Flash Decode on Ascend 950DT. Other devices remain unverified.

## Parameters

The input is required. The wrapper allocates and returns the output.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| x | Input | Hidden states for one partial router tile | BF16 | Contiguous [R, 3072] |
| return value | Output | Zero-padded tile on the input device | FP32 | Contiguous [64, 3072] |

## Constraints

The production caller uses this path during NPU graph capture for an unquantized router with FP32 weights and output.
It requires `1 <= R < 64`. Replay uses the captured input size. The kernel has a fixed tile width.

## Origin and Differences

- **Origin** — The HY4 Flash MoE router previously used PyTorch padding followed by a cast.
- **Differences** — One kernel performs both operations and preserves the router GEMM shape and precision.

## Test Cases

The single-card test checks the FP32 bit patterns of the padded input and the resulting logits against PyTorch padding, conversion and linear projection for 1, 6, 12, 18, 24, 30, 36, 42 and 48 rows.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_hy4_decode_c8.py -k test_decode_router_pad_and_cast
```
