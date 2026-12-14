# write_eight_c8_tails

## Description

- **Function** — Update the HY4 Flash IndexPool BF16 cache and its FP8 pages for eight Decode requests in one launch.
- **Formula** — For group `g` of request `r`, let `n = block_size / 4`. The physical group is `tables[r, g // n] * n + g % n`. For a BF16-rounded key `k`, the scale is `2 ** ceil(log2(max(max(abs(k)), 1e-4) / FP8_MAX))`. Store the clipped, scaled key in E4M3.
- **Algorithm flow** — Each of 16 programs checks the same 16 candidate destinations. Only the last active writer in request and group order writes each destination. It distributes 128 BF16 values over four row tails and calls the existing one-row C8 encoder.
- **Supported modes** — HY4 Flash Decode on Ascend 950DT. Other devices remain unverified.

## Parameters

All parameters are required. Let `B` be the number of physical blocks.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| cache | Input/Output | Packed cache with room for 32 BF16 tail elements per row | uint8 | Contiguous [B × block_size, row_bytes] |
| tables | Input | Logical to physical block IDs | int32 | [8, columns] with unit inner stride |
| keys | Input | Two candidate keys per request | Floating point, rounded to BF16 | Contiguous [8, 2, 128] |
| pages | Input/Output | Encoded keys | FP8 E4M3 | Contiguous [B, n, 1, 128] |
| scales | Input/Output | Scale per physical group | FP32 | Contiguous [B, n, 1] |
| first | Input | First candidate group | Integer | Contiguous [8] |
| end | Input | Exclusive end group | Integer | Contiguous [8] |
| block_size | Attribute | Rows per block | Integer | Scalar |

## Constraints

Use tensors on one NPU. The row width in bytes must be even. Block size must be divisible by four.
Each request has zero to two live groups with valid nonnegative indices and in-range physical block IDs.
Graph replay must retain the table stride, block size and cache row width. The caller must order consumers after all writes.

## Origin and Differences

- **Origin** — The HY4 Flash attention backend previously issued one `copy_pool_keys` write per request.
- **Differences** — The batched writer resolves aliases before storing. It preserves serial write order at each physical destination and reuses the same rounding.

## Test Cases

The single-card test compares all three buffers byte for byte against eight sequential writes for block sizes 64 and 128. It covers shared blocks, a page crossing and inactive writers.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_hy4_decode_c8.py -k test_eight_c8_tail_writes_preserve_last_live_group
```
