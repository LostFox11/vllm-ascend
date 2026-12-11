# HY4 packed C8 cache operations

## Description

- **Function**: 读写分页 C8 KV、抽取字段、拷贝页内 lane、组合 IndexPool 历史分组和恢复 transferred KV。
- **Formula**: physical_row = block_table[position // page_size] * page_size + position % page_size；按固定 byte offset 读取 latent、RoPE、scale 和 IndexPool lane。
- **Algorithm flow**: wrapper 按输入布局选择既有分支，分配或接收输出，内部构造 grid/tiling，再提交 kernel 或原生算子；调用方不得直接 launch 私有 kernel。
- **Supported modes**: HY4 生产调用保持 Ascend 950DT 现有 guard；Atlas A2/A3、950PR 未在本轮实机验证，不将 CPU mock/interpreter 当作跨设备证明。

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| 输入 tensor、索引及参数 | Input | cache 为同设备连续 UINT8 [physical_rows,row_bytes]；table 为 INT32，positions/slot 为 INT32/INT64。页大小由 cache spec 决定；支持的快路径为 64/128-token 页。字段偏移和 view 对齐须匹配双方 KV cache spec。 | 以各入口和下方约束为准 | 签名保持原有维度及 stride 契约 |
| 返回值或显式 output/out | Output | 读取产生 BF16/FP32 张量或 PackedC8KV；write/copy 接口会原地更新指定 cache 字段，未覆盖的页和 padding 必须保持。禁止输出与输入的未声明别名。 | 各路径保持原 dtype | 与输入容量及有效长度对应 |
| 长度、offset、ratio、scale、模式选项 | Attribute | 由模型配置或 host metadata 提供，不读取设备 tensor 决定 host 分支 | Python int/float/bool/tuple；device 长度仍为整型 tensor | 缺省值见完整入口签名 |

### Public entry points

以下为完整签名；带缺省值的参数可选，其他参数必需。设备 JIT helper 只供 kernel 内联组合，不是 host launch 接口。

| Entry | Signature |
| --- | --- |
| `compact_kv_rows` | `compact_kv_rows(selected, nope, rope)` |
| `dequantize_c8_rows` | `dequantize_c8_rows(packed: torch.Tensor)` |
| `gather_c8_rows` | `gather_c8_rows(cache, block_table, block_size, positions, *, output=None)` |
| `cache_slots` | `cache_slots(block_table, block_size, positions)` |
| `gather_c8_rows_torch` | `gather_c8_rows_torch(cache, block_table, block_size, positions, *, padding_mask=None)` |
| `read_c8_banded` | `read_c8_banded(cache, block_table, block_size, rows)` |
| `supports_c8_qk_heads` | `supports_c8_qk_heads(heads: int)` |
| `gather_c8_qk` | `gather_c8_qk(query, cache, block_table, block_size, positions)` |
| `write_c8_rows` | `write_c8_rows(cache, slots, latent, rope, scales, keys=None, positions=None, *, prefill=False, index_norm=None)` |
| `empty_packed_c8_rows` | `empty_packed_c8_rows(queries, candidates, device)` |
| `gather_compact_c8_packed_rows` | `gather_compact_c8_packed_rows(cache, block_table, block_size, positions, *, output=None)` |
| `write_packed_cache_rows` | `write_packed_cache_rows(cache, slots, payload, keys, positions)` |
| `write_prefill_c8_rows` | `write_prefill_c8_rows(cache, slots, latent, rope, scales, keys=None, positions=None, *, index_norm=None)` |
| `gather_prefill_c8_qk` | `gather_prefill_c8_qk(query, cache, block_table, block_size, positions)` |
| `gather_paged_field` | `gather_paged_field(cache, table, positions, page_size, start, end)` |
| `supports_paged_cache_copy` | `supports_paged_cache_copy(cache, table, block_size)` |
| `copy_paged_cache_lanes` | `copy_paged_cache_lanes(cache, table, rows, first_byte, row_bytes)` |
| `assemble_index_pool_groups` | `assemble_index_pool_groups(cache, block_table, block_size, key_offset, keys, positions_ndim, segments)` |
| `read_prefill_pool` | `read_prefill_pool(cache, block_table, groups, block_size, ratio)` |
| `gather_pool_keys` | `gather_pool_keys(cache, block_table, groups, live, block_size, ratio)` |
| `copy_prefill_pool_keys` | `copy_prefill_pool_keys(cache, block_table, keys, first_group, block_size, ratio, *, write, end_group=None)` |
| `read_index_history` | `read_index_history(cache, table, block_size, first_token, count, key_offset, position_ndim)` |
| `gather_packed_c8_rows` | `gather_packed_c8_rows(cache, table, block_size, positions)` |
| `gather_compact_c8_batch` | `gather_compact_c8_batch(cache, block_table, block_size, positions, queries_per_request, *, output)` |

## Constraints

- cache 为同设备连续 UINT8 [physical_rows,row_bytes]；table 为 INT32，positions/slot 为 INT32/INT64。页大小由 cache spec 决定；支持的快路径为 64/128-token 页。字段偏移和 view 对齐须匹配双方 KV cache spec。
- 读取产生 BF16/FP32 张量或 PackedC8KV；write/copy 接口会原地更新指定 cache 字段，未覆盖的页和 padding 必须保持。禁止输出与输入的未声明别名。
- in-place 接口不得与未声明的输入/输出别名重叠；映射 host 表必须保持注册到 eager/graph 工作完成，生命周期由模型层管理。
- 保持原 dtype、cast、舍入、causal mask、fallback 和 launch 参数；unsupported path 仍按现有 wrapper/模型 guard 拒绝或回退，编译和执行错误不得吞掉。
- 整型/索引和数据搬运必须精确相等；浮点比较执行项目 [operator quality bar](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md) 的误差门槛，并单独验证模型精度。

### Specialization and warmup

以下逐项列出本模块 JIT 的 constexpr 和装饰器。dtype、指针对齐、运行时 scalar 的默认 specialization class 也会影响缓存；grid 或 tensor 内容变化本身不创建特化。所有已有 `do_not_specialize`、compiler options 和 tile 值保持。

| Kernel / device helper | Compile-time parameters | Decorator |
| --- | --- | --- |
| `_decode_e4m3fn` | N/A | `triton.jit` |
| `_read_c8_rows` | `ROW_BYTES`, `PAGE_SIZE`, `LATENT`, `ROPE`, `SCALE_TILE`, `ROWS`, `TABLE_ROW_STRIDE`, `TABLE_COLUMN_STRIDE`, `POSITIONS_PER_REQUEST` | `triton.jit(do_not_specialize=['count'])` |
| `_read_c8_banded` | `ROW_BYTES`, `PAGE_SIZE`, `ROWS`, `LATENT`, `ROPE`, `SCALE_TILE` | `triton.jit(do_not_specialize=['count'])` |
| `_read_c8_qk` | `ROW_BYTES`, `PAGE_SIZE`, `LATENT`, `ROPE`, `SCALE_TILE`, `HEADS`, `TOPK`, `HEAD_TILE`, `CANDIDATE_TILE` | `triton.jit` |
| `_write_c8_rows` | `POSITION_TOKEN_STRIDE`, `HAS_INDEXER`, `ROW_WIDTH`, `ROWS`, `LATENT_WORDS`, `ROPE_END`, `C8_END`, `INDEX_END`, `POSITIONS_END`, `APPLY_NORM` | `triton.jit(do_not_specialize=['tokens', 'position_axis_stride'])` |
| `_write_c8_segments` | `POSITION_TOKEN_STRIDE`, `HAS_INDEXER`, `ROW_WIDTH`, `ROWS`, `LATENT_WORDS`, `ROPE_END`, `C8_END`, `INDEX_END`, `POSITIONS_END`, `APPLY_NORM` | `triton.jit(do_not_specialize=['tokens', 'position_axis_stride'])` |
| `_compact_c8_positions_and_mask` | `CANDIDATES`, `INPUT_STRIDE`, `BLOCK` | `triton.jit` |
| `_gather_paged_field` | `PAGE_SIZE`, `ROW_WORDS`, `FIRST`, `WIDTH`, `ROWS`, `COLS` | `triton.jit` |
| `_copy_paged_cache_lanes` | `PAGE_ROWS`, `CACHE_WORDS`, `FIRST_WORD`, `WORDS`, `TILE_WORDS` | `triton.jit(do_not_specialize=['rows'])` |
| `_assemble_index_pool_groups` | `PAGE_ROWS`, `KEY_ROW`, `POSITION_ROW`, `KEY_START`, `POSITION_START`, `AXES`, `WITH_HISTORY`, `TILE` | `triton.jit(do_not_specialize=['first', 'past', 'current_start', 'rows', 'destination', 'history_index'])` |
| `_read_index_history` | `PAGE_ROWS`, `ROW_WORDS`, `KEY_OFFSET`, `KEY_WORDS` | `triton.jit(do_not_specialize=['first_token'])` |
| `_gather_packed_c8_rows` | `ROWS`, `ROWS_PER_REQUEST`, `CACHE_ROW_STRIDE`, `CACHE_COLUMN_STRIDE`, `TABLE_ROW_STRIDE`, `TABLE_COLUMN_STRIDE`, `POSITION_ROW_STRIDE`, `POSITION_COLUMN_STRIDE`, `BLOCK_SIZE`, `FIELD_BYTES`, `ROW_TILE`, `COLUMN_TILE` | `triton.jit` |

命名和共享 helper 会导致一次源码 cache-key 更新；不因此声明热态性能收益或特化数下降。共享 helper 在原 kernel 内内联，不增加 launch。现有初始化/dummy/graph 流程负责首次编译；本轮未新增 `AscendTritonJitKernel` warmup 注册，故注册窗口/CompileKey 迁移为 N/A。冷编译、缓存恢复、graph capture 与稳态阶段的实际编译次数尚待 NPU 采集。

## Origin and Differences

- **Origin**: 复用公共 KV 分配、页表与传输；HY4 C8 字段排列、别名及池化索引布局需要专用读写。
- **Differences**: 本轮统一函数/局部变量 snake_case、constexpr UPPER_SNAKE_CASE 和 tensor 指针 `_ptr` 命名；kernel host 调用移到 ops wrapper。保留专用融合的原因在上文约束中说明。
- **Replacement plan**: 上游/公共接口能同时覆盖布局、精度和融合语义并通过对照后，再删除对应专用分支；不以拆成更多 launch 作为复用完成的依据。

## Test Cases

CPU interpreter 覆盖新共享数学片段以及既有 HY4 准备边界：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRITON_INTERPRET=1 pytest -q tests/ut/models/test_hy_v4_flash_prepare_kernels.py
```

NPU 独立参考、实际模型 shape、padding、页/窗口边界和 graph replay 使用下列入口；这是验证命令，**本轮尚未执行 NPU 验证**：

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_hy4_decode_c8.py tests/e2e/nightly/single_node/ops/singlecard_ops/test_hy4_decode_batch.py
```

完整 GPQA/AIME 与 C32 AISBench ITL/TTFT 性能对照仍未完成；历史结果不归属这次代码。算子级通过也不能替代完整模型验证。
