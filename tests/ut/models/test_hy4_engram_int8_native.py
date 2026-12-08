# SPDX-License-Identifier: Apache-2.0

import ctypes
import shutil
import subprocess
from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="module")
def native_lookup(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("The native Engram lookup requires a C++ compiler.")
    root = Path(__file__).resolve().parents[3]
    source = root / "vllm_ascend/models/hy_v4_flash/engram_row_lookup_cpu.cpp"
    library = tmp_path_factory.mktemp("hy4-native-engram") / "lookup.so"
    subprocess.run([compiler, "-O3", "-std=c++17", "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
    fn = ctypes.CDLL(str(library)).hy4_engram_int8_rows
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_void_p,
        *([ctypes.c_int64] * 6),
    ]
    fn.restype = ctypes.c_int
    return fn


@pytest.mark.parametrize("tokens", [1, 48, 192])
def test_int8_lookup_preserves_clamp_and_group_scales(native_lookup, tokens):
    generator = torch.Generator(device="cpu").manual_seed(1208)
    layers, total_heads, local_heads = 4, 11, 8
    vocab, width, group_size = 257, 96, 16
    offsets, starts = (0, 3, 1, 2), (3, 5, 135, 1001)
    weights = [torch.randint(-128, 128, (vocab, width), dtype=torch.int8, generator=generator) for _ in range(layers)]
    scales = [torch.rand(vocab, width // group_size, generator=generator) for _ in weights]
    hashes = torch.randint(-20, 1350, (layers, tokens, total_heads), dtype=torch.int32, generator=generator)
    out = torch.empty(layers, tokens, local_heads, width)
    weight_ptrs = (ctypes.c_void_p * layers)(*(x.data_ptr() for x in weights))
    scale_ptrs = (ctypes.c_void_p * layers)(*(x.data_ptr() for x in scales))
    metadata = (ctypes.c_int64 * (layers * 4))(
        *(
            v
            for offset, start in zip(offsets, starts, strict=True)
            for v in (offset, offset + local_heads, start, start + vocab)
        )
    )
    status = native_lookup(
        hashes.data_ptr(),
        weight_ptrs,
        scale_ptrs,
        metadata,
        out.data_ptr(),
        layers,
        tokens,
        total_heads,
        local_heads,
        width,
        group_size,
    )
    assert status == 0
    for layer, (offset, start) in enumerate(zip(offsets, starts, strict=True)):
        idx = (hashes[layer, :, offset : offset + local_heads].long() - start).clamp(0, vocab - 1)
        expected = weights[layer][idx].float() * scales[layer][idx].repeat_interleave(group_size, dim=-1)
        torch.testing.assert_close(out[layer], expected, rtol=0, atol=0)
