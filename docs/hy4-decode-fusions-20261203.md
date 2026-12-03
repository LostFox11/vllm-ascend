# HY4 Decode fusion publication (2026-12-03)

This candidate ports the published fusion commit
`7f772fc3980e27a2c27a4ccdb8cd95fdb8709afd` onto PR #22839 head
`c2c055d82dc4370e5efe56baf93b710ed65dfad3` (checked on December 3).
It preserves the PR's CPU-wait overlap, Prefill fast paths, shared-expert
overlap, automatic CANN selection and W4A8 group-index fallback. It does not
copy older experimental Draft, Prefill, or runner trees over this base.

## Changes

- Pack Q/K rotary inputs during graph capture and fuse Indexer integer geometry.
- Batch compact C8 reads; gather the raw C8 field directly into CANN's layout.
- Fuse sliding-window selection and attention metadata, plus paged Indexer
  masking and candidate expansion; keep native sorting and Indexer calls.
- Feed fused SwiGLU/MX quantization into dense/shared-expert down projections.
- Enable clamped SwiGLU/MX quantization for eligible HY4 Decode consumers.
  Preserve the existing Prefill gate and helper separately.

Existing capability checks, configuration keys and fallbacks remain. The new
Decode quantization gate requires a consumer, group size 32 and a BF16-exact
clamp limit. No user configuration switch is added.

Dense FFN dispatch also requires `patches/hy4flash-vllm-decode-feedforward.patch`
in the paired vLLM checkout, after the existing HY4 integration patch for
`ba15685ab7f4f5fbed8630bbb7441f8837e76fbe`. It adds the feedforward class hook
while retaining the original default implementation. The companion patch does
not rebind an installation or change service configuration.

## Experimental evidence and limits

The earlier experimental runtime is distinct from this publication tree.
Its four-rank steady Decode capture used physical cards 0–3, batch 8 per rank,
and a 3.0000634-second control window after warmup and steady-load confirmation.
All four profiles were parsed. Against an earlier profile on cards 4–7:

| Per-cycle measurement | Earlier | Fusion runtime |
| --- | ---: | ---: |
| Kernel tasks | 11687 | 9134 |
| Target segment including LM head | 69.269 ms | 56.034 ms |
| Whole cycle | 81.863 ms | 68.797 ms |
| Draft segment | 8.428 ms | 8.353 ms |

The target segment is not per-token ITL. Different cards and an earlier baseline
prevent attributing the entire difference to these patches alone.

EvalScope AIME 2026 completed 30/30 correct on the experimental source with
temperature 0.9, top_p 1, top_k -1, 131072-token context capacity and concurrency
16. This used unified Prefill/Decode service with real prompts, not the replay
consumer. Consumer-only routed-expert fusion was therefore outside its coverage.
The prompts were 82–392 tokens; this was not a 128K-input accuracy test. Earlier
long-prompt output differences remain unresolved.

The experimental runtime also has operator-level NPU checks; these do not imply
device acceptance of this newly rebased tree. Publication checks and exact
source hashes are recorded in the local fusion-publication-20261203 delivery.
No NPU workload was started for publication. Subsequent throughput runs on the
current generalized source are recorded below; the earlier operator and AIME
results must not be treated as accuracy acceptance of this source.

## Provenance

The initial rotary/Indexer sites were traced to Peter's `dc5c653b` implementation
and the later `4911ae6b` move. The main-path experiment explicitly authorized
the additional relevant contributor scope. This port uses the archived stage
baseline/candidate pairs instead of replacing files with the experimental tree.
Conflict adaptations retain the existing PackedC8KV ownership in fia_lengths,
the base's sparse CANN branch and the base's Prefill quantization helper.

## Concurrency and scaling review

Request concurrency is not the kernel batch. With external DP4 and balanced
pure Decode traffic, concurrency 32 roughly corresponds to eight requests per
rank. With DFly5, target verification can have six query rows per request;
graph padding and scheduling can change both numbers. Read the actual batch,
query count and captured shape before interpreting a concurrency sweep.

The follow-up candidate removes request-batch whitelists from sparse IndexPool
selection, compact sparse C8 attention and sliding-window attention. They use
the actual request batch, including singleton and odd-sized batches, while
retaining operator capability, dtype and layout checks. There is no 8/4/2
partition or parity requirement. Pool updates still preserve request order.
These batch guards originated in shysummer's `b0595555`; LostFox11 moved
the attention flow in `e0bf79ae`. The native paged Indexer / compact C8
integration is LostFox11's `cb8d877e`, with component consolidation in
`4911ae6b`. The published Peter fusion patch did not change the batch guards;
this follow-up candidate does.

Q/K rotary packing no longer has a 96-row ceiling. The grid grows with the
number of rows; the per-program tile remains unchanged. Empty inputs and
unsupported device, dtype, head geometry or layout retain their fallbacks.

Packed C8 gather tiles 64 rows by 1024 byte lanes (656 bytes are stored).
Grid size grows with batch; its tile does not grow. Sparse candidate width is
fixed at 2048 in the supported path. For six queries, the packed output alone
is 7.6875 MiB per request: 61.5 MiB at batch 8 and 123/246 MiB at batch 16/32.
These are buffer-size calculations, not measured peak allocation.
Repeated candidate reads, graph-retained buffers and simultaneous ranks can
make memory bandwidth/capacity the next limit even when launch counts fall.

The paged length helper tiles requests across a grid, with at most 128 lanes
per program and masked tail lanes; this tile size does not cap the total batch.
Mask, candidate expansion and attention metadata use one program per query.
Sorting remains native and repeats for
each query. Longer histories also increase native Indexer work independently
of these fixed-width postprocessing kernels.

Decode dense/shared FFN and consumer routed-expert fusion use the existing
native SwiGLU/MX operator. Larger token/expert traffic may become bandwidth
bound or compete with routed/shared streams; no large-batch per-operator timing
was run.
The PR's 256-entry group_index restriction remains in its Prefill helper.
The added Decode call passes no group_index, so expert count and token batch
must not be confused with that specific interface limit.

No new batch threshold, configuration switch or speculative tiling is added.
Recommended device acceptance is a same-card, same-source paired sweep with
per-rank batches 4/8/16/32, actual verification rows logged, identical request
histories and cache state, numerical comparisons, and steady-stage latency,
throughput, memory and per-operator timing. Existing source output differences
remain a separate acceptance blocker; historical AIME is not a rerun here.

## Generalized-source throughput (December 3)

The 960 production Python files in this checkout match both archived run
source manifests byte for byte (SHA256). Both complete pure Decode runs used
physical cards 0–3 on Ascend 950DT, W4A8, TP1/DP4/EP4, FP8 KV, DFly5,
FULL_DECODE_ONLY and Draft graphs, with real Prefill KV snapshots replayed to
Decode. The paired vLLM checkout includes the feedforward hook above.

| Concurrency / requests | Successful / failed | Output tokens/s | Formal duration |
| --- | --- | --- | --- |
| 32 / 128 | 128 / 0 | 1111.9066 | 117.8804 s |
| 64 / 256 | 256 / 0 | 1465.8049 | 178.8386 s |

Each request had 131093 actual input tokens (131072 plus chat-template
overhead) and generated 1024 tokens. Warmup was excluded. The second run
replayed the same 128 unique inputs twice; HBM prefix hit rate changed from
91.62% to 94.08%. The 31.83% throughput difference is therefore a concurrency
and cache-reuse comparison, not an isolated fusion speedup. Rank logs include
16-request / 96-query Target graph replay and odd request counts.

Run identifiers are `fusion-pured-generalized-20261203-run02` and
`fusion-pured-c64-n256-20261203-run02`. Complete logs, commands, source
identities, per-request results and cleanup evidence remain in their experiment
archives. Services stopped and all four cards were released after each run.

These runs establish successful execution for the exercised workload, not
numerical equivalence or AIME accuracy of this revision. No static checks,
CPU regression, profiling or accuracy evaluation were run after the batch
generalization, as requested. Expanded NPU test parameters are included but
were not run. The earlier 110 CPU passes predate generalization. Publication
only verifies source identity and Git objects; it does not rerun workloads.
