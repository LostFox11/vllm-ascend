# prepare_paged_c8_metadata

## Description

- **Function**: Build separate history and draft QSFA partitions over the same target pages.
- **Formula**: Stable-partition selected history and causal draft positions. Draft positions with a negative write slot are masked.
- **Algorithm flow**: One logical operator owns the metadata kernel, two inlined device helpers and its optional bounded 128-column page-table-copy kernel. They stay together because the second launch only completes this operator’s output.
- **Supported modes**: Local packed C8 DFly on Ascend A5 with paged QSFA.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `selected, positions` | Input | [B,Q,K] selections and [B,Q] positions | integer | ND |
| `block_table` | Input | [B,pages], possibly strided rows/columns | integer | ND |
| `query_slots` | Input | [B,Q] physical draft slots with negative slots masked | int64 | ND |
| `block_size, index_alignment` | Attribute | Physical page geometry and QSFA index alignment | int | N/A |
| `indices, tables, lengths, live` | Output | Paired history and draft metadata | int32/bool | ND |

## Constraints

B>0, 0<Q<=block_size, K>Q, positive alignment and at least one page column. Candidate tails contain Q causal draft positions. Inputs are read-only. Runtime and graph capture use the same wrapper and launch options.

## Origin and Differences

- **Origin**: HY4 Flash DFly adaptation from #24524, split into #25715.
- **Differences**: Both partitions use absolute token positions in the target page table. The caller provides draft slots from the scheduler's existing target pages.

## Test Cases

One B3/Q6 case with a 2080-column strided table; causal draft rows, masked slots and exact page and length references. This case launches both the metadata and bounded table-copy kernels. The canonical numerical test runs on an A5 NPU. CPU unit tests retain essential host behavior; they do not emulate the kernel. No full-model accuracy or performance result is inferred from these tests.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_prepare_paged_c8_metadata.py::test_paged_c8_metadata_matches_reference
```
