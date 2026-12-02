# SPDX-License-Identifier: Apache-2.0
"""Compare the same wrapper workloads against a frozen pre-change source copy.

Run only after the shared NPU is available. This is a single-operator benchmark;
its results cannot substitute for GPQA accuracy or GSM8K serving performance.
"""

import argparse
import hashlib
import importlib.util
import inspect
import json
import statistics
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    """Construct equal baseline/modified workloads and time wrapper calls.

    Accelerator imports/initialization are deferred until after argument
    validation so --help is safe on a client without an NPU runtime.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 6])
    parser.add_argument("--query-width", type=int, default=6)
    parser.add_argument("--hidden-size", type=int, default=3072)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("hy4-dfly-op-perf.json"))
    args = parser.parse_args()
    if (
        min(*args.batches, args.query_width, args.hidden_size, args.heads, args.warmup, args.iterations, args.repeats)
        <= 0
    ):
        parser.error("all workload and measurement counts must be positive")
    import torch
    import torch_npu
    from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
    from vllm_ascend.models.hy_v4_flash import dfly_ops as current_math
    from vllm_ascend.ops.triton.spec_decode import prepare_dfly_inputs as current_prepare

    torch.npu.set_device(0)
    device, dtype = torch.device("npu:0"), torch.bfloat16
    relative = [
        "vllm_ascend/models/hy_v4_flash/dfly_ops.py",
        "vllm_ascend/ops/triton/spec_decode/prepare_dfly_inputs.py",
    ]
    baseline_math, baseline_prepare = [
        load_module("hy4_baseline_" + str(i), args.baseline_dir / path) for i, path in enumerate(relative)
    ]
    sources = [
        Path(baseline_math.__file__),
        Path(baseline_prepare.__file__),
        Path(current_math.__file__),
        Path(current_prepare.__file__),
    ]
    report = {
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "device": torch.npu.get_device_name(0),
        "dtype": str(dtype),
        "input_seed": 20261201,
        "workload": vars(args) | {"baseline_dir": str(args.baseline_dir), "output": str(args.output)},
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "method": (
            "synchronized wall latency per wrapper call; includes Python/allocation; "
            "alternating order; medians of repeated chunks"
        ),
        "results": [],
    }
    torch.manual_seed(report["input_seed"])

    def measure(function):
        torch.npu.synchronize()
        start = time.perf_counter()
        for _ in range(args.iterations):
            _ = function()
        torch.npu.synchronize()
        return (time.perf_counter() - start) * 1e3 / args.iterations

    def compare(name, batch, baseline, modified):
        for _ in range(args.warmup):
            baseline()
            modified()
        torch.npu.synchronize()
        samples = [[], []]
        for repeat in range(args.repeats):
            for index in (0, 1) if repeat % 2 == 0 else (1, 0):
                samples[index].append(measure((baseline, modified)[index]))
        before, after = map(statistics.median, samples)
        report["results"].append(
            {
                "operator": name,
                "batch": batch,
                "baseline_ms": before,
                "modified_ms": after,
                "latency_change_percent": (after / before - 1) * 100,
                "samples_ms": samples,
            }
        )

    def query(module, spec, inputs, batch):
        if not module.try_prepare_query(spec, inputs, batch, batch):
            raise RuntimeError("benchmark query unexpectedly used fallback")

    def metadata(module, arguments):
        if not module.try_prepare_c8_metadata(*arguments):
            raise RuntimeError("benchmark metadata unexpectedly used fallback")

    for batch in args.batches:
        width, hidden = args.query_width, args.hidden_size
        tokens = batch * width
        left = torch.randn(tokens, hidden, dtype=dtype, device=device)
        right = torch.randn_like(left)
        weight = torch.randn(hidden, dtype=dtype, device=device)
        norm = NS(weight=weight, variance_epsilon=1e-6)
        for name, arguments in [
            ("dual_rms_concat", (left, right, norm, norm)),
            ("gated_residual", (left, right, weight)),
            ("rounded_add_rms_norm", (left, right, norm)),
        ]:
            compare(
                name,
                batch,
                lambda n=name, a=arguments: getattr(baseline_math, n)(*a),
                lambda n=name, a=arguments: getattr(current_math, n)(*a),
            )
        candidates, row_bytes, block_size = 2048, C8_ROW_BYTES, 128
        selected = torch.randint(0, 4096, (batch, width, candidates), dtype=torch.int64, device=device)
        anchors = torch.full((batch,), 4096, dtype=torch.int64, device=device)
        rows = torch.randint(0, 256, (batch, candidates, row_bytes), dtype=torch.uint8, device=device)
        compare(
            "compact_draft_c8_rows",
            batch,
            partial(baseline_math.compact_draft_c8_rows, rows, selected),
            partial(current_math.compact_draft_c8_rows, rows, selected),
        )
        compare(
            "count_history_candidates",
            batch,
            partial(baseline_math.count_history_candidates, selected, anchors),
            partial(current_math.count_history_candidates, selected, anchors),
        )
        ranks, counts, _, active = current_math.count_history_candidates(selected, anchors)
        cache = torch.randint(0, 256, (4096, row_bytes), dtype=torch.uint8, device=device)
        table = torch.arange(32, dtype=torch.int32, device=device).expand(batch, -1).contiguous()
        pool_args = (cache, table, block_size, selected, anchors, ranks, candidates, row_bytes)
        old_kwargs = (
            {"counts": counts} if "counts" in inspect.signature(baseline_math.pack_c8_history_pool).parameters else {}
        )
        compare(
            "pack_c8_history_pool",
            batch,
            partial(baseline_math.pack_c8_history_pool, *pool_args, **old_kwargs),
            partial(current_math.pack_c8_history_pool, *pool_args, counts=counts),
        )
        history = torch.randn(tokens, args.heads, 512, dtype=dtype, device=device)
        local = torch.randn_like(history)
        maximum = torch.zeros(tokens, args.heads, dtype=torch.float32, device=device)
        denominator = torch.ones_like(maximum)
        merge_args = (history, local, (maximum, denominator), (maximum, denominator), counts, active, width)
        compare(
            "merge_c8_partitions",
            batch,
            partial(baseline_math.merge_c8_partitions, *merge_args),
            partial(current_math.merge_c8_partitions, *merge_args),
        )
        buffers = NS(
            input_ids=torch.zeros(tokens, dtype=torch.int32, device=device),
            positions=torch.zeros(tokens, dtype=torch.int64, device=device),
            is_padding=torch.zeros(tokens, dtype=torch.bool, device=device),
            query_start_loc=torch.zeros(batch + 1, dtype=torch.int32, device=device),
            seq_lens=torch.zeros(batch, dtype=torch.int32, device=device),
        )
        spec = NS(
            device=device,
            input_buffers=buffers,
            num_query_per_req=width,
            max_model_len=8192,
            model=NS(config=NS(mask_token_id=120000)),
            target_hidden_states=torch.zeros(batch, hidden, dtype=dtype, device=device),
            active_requests=torch.zeros(batch, dtype=torch.bool, device=device),
            source_rows=torch.zeros(batch, dtype=torch.int64, device=device),
            anchors=torch.zeros(batch, dtype=torch.int64, device=device),
            mrope_positions=None,
        )
        inputs = NS(
            query_start_loc=torch.arange(batch + 1, dtype=torch.int32, device=device) * width,
            positions=torch.arange(tokens, dtype=torch.int64, device=device) + 4096,
            idx_mapping=torch.arange(batch, dtype=torch.int64, device=device),
            num_sampled=torch.ones(batch, dtype=torch.int32, device=device),
            num_rejected=torch.zeros(batch, dtype=torch.int32, device=device),
            last_sampled=torch.ones(batch, 1, dtype=torch.int64, device=device),
            last_hidden_states=left,
        )

        compare(
            "prepare_dfly_query",
            batch,
            partial(query, baseline_prepare, spec, inputs, batch),
            partial(query, current_prepare, spec, inputs, batch),
        )
        indices = torch.empty(batch, width, candidates + 128 + width, dtype=torch.int64, device=device)
        output_table = torch.empty_like(table)
        metadata_args = (
            selected[:, 0],
            table,
            output_table,
            indices,
            spec.active_requests,
            spec.source_rows // width,
            spec.anchors,
            batch,
            batch,
            128,
        )

        compare(
            "prepare_dfly_c8_metadata",
            batch,
            partial(metadata, baseline_prepare, metadata_args),
            partial(metadata, current_prepare, metadata_args),
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({"output": str(args.output), "cases": len(report["results"])}))


if __name__ == "__main__":
    main()
