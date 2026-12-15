# HY4 Flash ihc

## Description

- **Function**: Compute HY4 iHC gate reductions and precision-preserving
  per-row means.
- **Location and callers**: [implementation](../hy_v4_flash/ihc.py), used by the
  model-specific [HY4 iHC adapter](../../../models/hy_v4_flash/ihc.py). Shared
  C8/IndexPool/Engram operators belong to prerequisite PR #25711. The model
  imports the public wrappers; global Triton override registration is N/A.
- **Formula**: for channel c, `pre = sigmoid((mix_pre * inverse_rms) *
  scale_pre + bias_pre) + epsilon` and `post = magnitude * sigmoid((mix_post *
  inverse_rms) * scale_post + bias_post) + epsilon`. Reduce `pre * hidden` in
  FP32, cast once to BF16, and form the residual path in FP32 before its final
  cast. First-iHC reads precomputed gates by token ID.
- **Algorithm flow**: `first_ihc_pre` reads a prepacked gate row and reduces the
  weighted embeddings; `first_ihc_post` broadcasts a strided residual into the
  iHC channels; `fused_ihc_pre_tail` computes gate logits, keeps the native
  sigmoid and channel sum, and returns reduced states plus post gates;
  `precise_row_mean` retains single-row CANN reduction order for selected rows
  and uses cached worker streams for strided inputs. Model dispatch keeps
  ineligible paths on their established upstream implementation.
- **Supported modes**: tested on Ascend 950DT with CANN 9.3, torch/torch_npu
  2.13 and Triton 3.6. A2/A3 and 950PR are unqualified.

## Parameters

```python
first_ihc_pre(embedding, token_ids, gates)
first_ihc_post(hidden, embedding, post)
fused_ihc_pre_tail(hidden, mixes, inverse_rms, scales, bias, magnitude, epsilon)
decode_mean_workers(device_index)
precise_row_mean(squares, means, rows, workers)
```

`T` is active tokens, `C` is the iHC channel count and `D` is hidden width.
All tensors are on the selected NPU and use the same device.

| Wrapper / parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| first_ihc_pre.embedding | Input | Token embeddings [T,D] | BF16 | Contiguous |
| first_ihc_pre.token_ids | Input | IDs [T]; invalid IDs use the final zero gate row | INT32/INT64 | Contiguous |
| first_ihc_pre.gates | Input | Precomputed gate table [vocabulary+1,2C], last row zero | FP32 | Contiguous |
| first_ihc_pre returns | Output | Reduced [T,D], post gates [T,C] | BF16, FP32 | New contiguous storage |
| first_ihc_post.hidden | Input | Residual contribution [T,D] | BF16 | Positive row/column strides |
| first_ihc_post.embedding | Input | Original embedding [T,D] | BF16 | Contiguous |
| first_ihc_post.post | Input | Per-channel gates [T,C] | FP32 | Contiguous |
| first_ihc_post returns | Output | Broadcast residual [T,C,D] | BF16 | New contiguous storage |
| fused_ihc_pre_tail.hidden | Input | Channel states [T,4,3072] | BF16 | Contiguous |
| fused_ihc_pre_tail.mixes | Input | Gate projection [T,8] or wider row containing the first eight gates | FP32 | Positive row/column strides |
| fused_ihc_pre_tail.inverse_rms | Input | Per-token inverse norm [T,1] | FP32 | Contiguous |
| fused_ihc_pre_tail.scales / bias | Input | Two scales and eight channel biases | FP32 | Contiguous |
| fused_ihc_pre_tail.magnitude / epsilon | Attribute | Post-gate multiplier and gate epsilon | float | Scalar |
| fused_ihc_pre_tail returns | Output | Reduced [T,3072], post gates [T,4] | BF16, FP32 | New contiguous storage |
| precise_row_mean.squares | Input | Squared states [T,12288] | FP32 | Contiguous or strided columns |
| precise_row_mean.means | Input/Output | Existing [T,1] means, or None to allocate | FP32 | Contiguous |
| precise_row_mean.rows / workers | Attribute | Ordered precise rows and persistent worker streams | list[int], tuple[Stream,...] | Host metadata |
| precise_row_mean returns | Output | Same means buffer, with only selected rows replaced | FP32 | [T,1] |
| decode_mean_workers.device_index | Attribute | Worker device; cache lifetime is that of the process | int | Scalar |
| decode_mean_workers returns | Output | Three reusable NPU streams on that device | Stream | Host handles |

## Constraints

Model shapes are `C=4` and `D=3072`. iHC launches require positive `T`.
First-iHC uses a prepacked zero gate row for invalid or remote token IDs.
Reads do not mutate embeddings, states, gates or routing outputs. Mean
preparation changes only selected rows; when `means` is `None`, unselected rows
are unspecified. The cached mean streams are process/device-local and require
explicit producer/consumer waits.

Decode iHC keeps native sigmoid and channel ReduceSum, FP32 arithmetic order and
`enable_fp_fusion=False`; eager and NPUGraph replay are checked with changed
inputs and stable output pointers. Model callers keep shape, dtype, device and
layout eligibility checks; the wrappers do not repeat them on every decode step.

### JIT specialization

| Kernel family | Remaining compile inputs | Runtime variability |
| --- | --- | --- |
| First-iHC pre | Vocabulary extent, width/channels, full/tail variant, tile=1024, rows=4; FP fusion disabled | Token count is not specialized |
| First-iHC post | Width/channels, hidden strides and full/tail variant; tile=1024, rows=4; FP fusion disabled | Token count is not specialized |
| Decode iHC gate | Channels, mix strides, block=128; FP fusion disabled | Token count is not specialized |
| Decode iHC weighted | Width/channels, magnitude/epsilon, blocks=128/1024; FP fusion disabled | Token count changes the grid |

First-iHC token counts are runtime scalars with `do_not_specialize`; a derived
`HAS_TAIL` constexpr keeps the full-tile branch free of row-mask comparisons.
Pointer dtype/alignment, constexpr values and compiler options can still create
variants. The means helpers use `torch.mean` and stream ordering, not a Triton
JIT specialization. Dummy/capture and runtime use the same public wrappers.
Cold compilation, cache restoration and steady execution are reported
separately in the PR; operator timings do not imply an end-to-end ITL
improvement.

## Origin and Differences

The numerical operations originate from #24524 at
`a006d90aaf4895c44d41609d31c1710e2959164a`. These are model-local wrappers;
global Triton override registration is N/A. Shared operators are inherited from
#25711. No new environment variable, additional config or warmup registry is
introduced. Compiler/execution errors propagate without catch-all fallbacks.

## Test Cases

CPU host tests live in
[`tests/ut/ops/triton/hy_v4_flash/test_ihc.py`](../../../../tests/ut/ops/triton/hy_v4_flash/test_ihc.py).
They mock JIT launches and exercise output ownership, native sigmoid/sum
boundaries, precise-row updates and stream reuse. NPU cases invoke the
production wrappers against independent CPU references, including strided
inputs, invalid token IDs and graph replay.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/triton/hy_v4_flash/test_ihc.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_native_operators.py
pytest -sv tests/e2e/pull_request/one_card/ops/test_hy4_native_operators.py
```

## Example

```python
from vllm_ascend.ops.triton.hy_v4_flash.ihc import fused_ihc_pre_tail

# hidden: [tokens,4,3072], BF16; gate inputs: FP32 on the same NPU.
reduced, post_gates = fused_ihc_pre_tail(hidden, mixes, inverse_rms, scales, bias, 2.0, 1e-6)
```
