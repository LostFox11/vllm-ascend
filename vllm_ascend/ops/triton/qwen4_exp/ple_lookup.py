# SPDX-License-Identifier: Apache-2.0
"""Gather BF16 PLE rows from registered host memory."""

from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.engram_lookup import gather_bf16_row
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


@triton.jit
def _lookup(
    ptrs,
    ids,
    out,
    start,
    end,
    GLOBAL_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    index = tl.load(ids + row).to(tl.int64)
    owned = (index >= start) & (index < end)
    local = tl.where(owned, index if GLOBAL_ROWS else index - start, 0)
    base = tl.load(ptrs + local // CHUNK).to(tl.pointer_type(tl.bfloat16))
    col = tl.arange(0, BLOCK)
    value = gather_bf16_row(base, local % CHUNK, col, owned & (col < WIDTH), WIDTH)
    tl.store(out + row * WIDTH + col, value, mask=col < WIDTH)


def lookup(ptrs, ids, output, start, end, chunk, *, global_rows=False):
    if ids.numel() == 0:
        return
    init_device_properties_triton()
    ids = ids.contiguous()
    width = output.shape[-1]
    _lookup[(ids.numel(),)](ptrs, ids, output, start, end, global_rows, width, chunk, triton.next_power_of_2(width))
