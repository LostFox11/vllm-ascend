# HY4 IndexPool page operations

## Description

- **Function**: 维护池化 key 页、量化 query、打分、展开 Top-K 分组，并处理部分 tile 和混合精确 Decode 请求。
- **Formula**: pool_score[g] = sum_h(weight[h] * activation(q[h]·pooled_key[g]))；可见组由 token history、ratio 和 budget 约束，再展开为 token 位置。具体 rounding/选择顺序保持原实现。
- **Algorithm flow**: wrapper 按输入布局选择既有分支，分配或接收输出，内部构造 grid/tiling，再提交 kernel 或原生算子；调用方不得直接 launch 私有 kernel。
- **Supported modes**: HY4 生产调用保持 Ascend 950DT 现有 guard；Atlas A2/A3、950PR 未在本轮实机验证，不将 CPU mock/interpreter 当作跨设备证明。

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| 输入 tensor、索引及参数 | Input | 模型路径使用 ratio=4、key width=128、16 heads、history budget=511、展开候选 2048；BF16/C8 query 与对应 scales 必须匹配。valid lengths 位于设备，表/计数 INT32，候选可为 INT64。批量 IndexPool 仍仅在已验证 B=2/4/8 条件下选择；其他数量保持原逐请求选择。 | 以各入口和下方约束为准 | 签名保持原有维度及 stride 契约 |
| 返回值或显式 output/out | Output | page 更新原地写入 pages/scales，计数/候选写入专用输出。尾 tile、负候选和空请求按原掩码处理；本轮不改变批量选择条件、CANN topk 次序或量化舍入。 | 各路径保持原 dtype | 与输入容量及有效长度对应 |
| 长度、offset、ratio、scale、模式选项 | Attribute | 由模型配置或 host metadata 提供，不读取设备 tensor 决定 host 分支 | Python int/float/bool/tuple；device 长度仍为整型 tensor | 缺省值见完整入口签名 |

### Public entry points

以下为完整签名；带缺省值的参数可选，其他参数必需。设备 JIT helper 只供 kernel 内联组合，不是 host launch 接口。

| Entry | Signature |
| --- | --- |
| `copy_pool_keys` | `copy_pool_keys(cache, block_table, keys, first_group, block_size, ratio, *, write, end_group=None, c8_pages=None)` |
| `pack_c8_queries` | `pack_c8_queries(query)` |
| `supports_c8_page_layout` | `supports_c8_page_layout(block_size, ratio)` |
| `refresh_pages` | `refresh_pages(cache, pages, table, block_size, sequence_length, *, scales=None, ratio=RATIO)` |
| `write_pages` | `write_pages(keys, pages, table, first, end, block_size)` |
| `indexpool_fp8` | `indexpool_fp8(vectors: torch.Tensor)` |
| `encode_prefill_pool_fp8` | `encode_prefill_pool_fp8(vectors: torch.Tensor)` |
| `encode_indexpool_fp8` | `encode_indexpool_fp8(vectors: torch.Tensor)` |
| `encode_indexpool_fp8_fused` | `encode_indexpool_fp8_fused(vectors)` |
| `round_prefill_fp8_rows` | `round_prefill_fp8_rows(transformed: torch.Tensor, *, output_dtype: torch.dtype=torch.float32)` |
| `pooled_keys` | `pooled_keys(raw, value_weight, gate_weight, ape, norm_weight, eps)` |
| `pool_norm` | `pool_norm(raw, projection, ape, gamma, epsilon)` |
| `token_key_norm_inverse` | `token_key_norm_inverse(keys, epsilon)` |
| `pool_with_inverse_norm` | `pool_with_inverse_norm(values, probabilities, epsilon)` |
| `sparse_candidates` | `sparse_candidates(query, weights, keys, positions, ratio, history_budget)` |
| `write_pool_scores` | `write_pool_scores(query, weights, cache, table, visible, page_size, max_groups, ratio, budget, scores)` |
| `select_pool_candidates` | `select_pool_candidates(scores, visible, max_groups, ratio, budget)` |
| `prepare_paged_indexpool_selection` | `prepare_paged_indexpool_selection(visible, max_groups, *, quantized, num_heads=16, head_dim=INDEX_DIM, ratio=RATIO, budget=BUDGET, fuse_postprocess=False)` |
| `select_pages` | `select_pages(query, weights, pages, table, visible, max_groups, *, scales=None, selection_state=None, ratio=RATIO, budget=BUDGET, fuse_postprocess=False)` |
| `select_partial_prefill_pool` | `select_partial_prefill_pool(query, weights, keys, positions, ratio, budget)` |
| `build_li_tail` | `build_li_tail(positions)` |
| `mask_group_ids` | `mask_group_ids(groups, sentinel, dtype)` |
| `expand_sorted_group_ids` | `expand_sorted_group_ids(groups, sentinel, tail)` |
| `build_full_recall_rows` | `build_full_recall_rows(first, rows, budget, ratio, device, dtype)` |
| `paged_indexer_lengths` | `paged_indexer_lengths(visible)` |
| `paged_indexer_candidates` | `paged_indexer_candidates(groups, visible, max_groups)` |

## Constraints

- 模型路径使用 ratio=4、key width=128、16 heads、history budget=511、展开候选 2048；BF16/C8 query 与对应 scales 必须匹配。valid lengths 位于设备，表/计数 INT32，候选可为 INT64。批量 IndexPool 仍仅在已验证 B=2/4/8 条件下选择；其他数量保持原逐请求选择。
- page 更新原地写入 pages/scales，计数/候选写入专用输出。尾 tile、负候选和空请求按原掩码处理；本轮不改变批量选择条件、CANN topk 次序或量化舍入。
- in-place 接口不得与未声明的输入/输出别名重叠；映射 host 表必须保持注册到 eager/graph 工作完成，生命周期由模型层管理。
- 保持原 dtype、cast、舍入、causal mask、fallback 和 launch 参数；unsupported path 仍按现有 wrapper/模型 guard 拒绝或回退，编译和执行错误不得吞掉。
- 整型/索引和数据搬运必须精确相等；浮点比较执行项目 [operator quality bar](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md) 的误差门槛，并单独验证模型精度。

### Specialization and warmup

以下逐项列出本模块 JIT 的 constexpr 和装饰器。dtype、指针对齐、运行时 scalar 的默认 specialization class 也会影响缓存；grid 或 tensor 内容变化本身不创建特化。所有已有 `do_not_specialize`、compiler options 和 tile 值保持。

| Kernel / device helper | Compile-time parameters | Decorator |
| --- | --- | --- |
| `pool_key_addresses` | `ROW_WIDTH`, `BLOCK_SIZE`, `RATIO`, `LANES_PER_ROW` | `triton.jit` |
| `_copy_pool_keys` | `ROW_WIDTH`, `BLOCK_SIZE`, `RATIO`, `LANES_PER_ROW`, `WIDTH`, `GROUPS`, `WRITE`, `DEVICE_START`, `DEVICE_END`, `WRITE_C8` | `triton.jit(do_not_specialize=['first_group_ptr', 'num_groups'])` |
| `_store_c8_rows` | `WIDTH` | `triton.jit` |
| `_pack_c8_queries` | `WIDTH`, `TILE` | `triton.jit(do_not_specialize=['num_rows'])` |
| `_refresh_pages` | `ROW_WIDTH`, `PAGE_SIZE`, `QUANTIZED`, `COPY_GROUPS`, `WIDTH`, `RATIO` | `triton.jit(do_not_specialize=['end_group'])` |
| `_write_pages` | `PAGE_SIZE`, `COPY_GROUPS`, `WIDTH`, `RATIO` | `triton.jit(do_not_specialize=['count'])` |
| `_indexpool_hadamard` | `WIDTH`, `LEVELS`, `NORMALIZE` | `triton.jit` |
| `_indexpool_round_e4m3` | `WIDTH`, `QUANT_MAX` | `triton.jit` |
| `_indexpool_encode_fused` | `WIDTH`, `LEVELS`, `QUANT_MAX`, `MIN_AMAX` | `triton.jit` |
| `_round_prefill_fp8_rows` | `TILE_ROWS`, `WIDTH`, `NORMALIZE`, `FP8_MAX`, `MIN_AMAX` | `triton.jit(do_not_specialize=['rows'])` |
| `_pool_norm_kernel` | `RATIO`, `WIDTH`, `EPSILON` | `triton.jit` |
| `_index_pool_mean_square` | `TILE` | `triton.jit(do_not_specialize=['rows', 'epsilon'])` |
| `_index_pool_weighted_stats` | `TILE` | `triton.jit(do_not_specialize=['rows', 'epsilon'])` |
| `_score_query_block` | `QUERY_START`, `QUERY_BLOCK`, `MAX_GROUPS`, `WIDTH`, `HEADS`, `RATIO`, `BUDGET`, `GROUP_TILE`, `GROUP_MAJOR` | `triton.jit` |
| `_score_paged_pool` | `MAX_GROUPS`, `WIDTH`, `HEADS`, `ROW_WIDTH`, `PAGE_SIZE`, `RATIO`, `BUDGET`, `GROUP_TILE`, `QUERIES`, `QUERY_TILE`, `GROUP_MAJOR` | `triton.jit` |
| `_expand_paged_c8_positions` | `TILE`, `BUDGET`, `RATIO` | `triton.jit(do_not_specialize=['rows'])` |
| `_fuse_partial_index_scores` | `TILE` | `triton.jit(do_not_specialize=['key_rows', 'key_tiles', 'query_rows'])` |
| `_mask_partial_topk_indices` | `TILE` | `triton.jit(do_not_specialize=['count', 'sentinel'])` |
| `_expand_partial_index_candidates` | `TILE` | `triton.jit(do_not_specialize=['rows'])` |
| `_build_li_tail` | `TILE` | `triton.jit(do_not_specialize=['rows'])` |
| `_mask_group_ids` | `TILE` | `triton.jit(do_not_specialize=['count', 'sentinel'])` |
| `_expand_group_tile` | `ROW_TILE` | `triton.jit(do_not_specialize=['rows', 'sentinel'])` |
| `_expand_group_rows` | `TILE` | `triton.jit(do_not_specialize=['rows', 'sentinel'])` |
| `_build_full_recall_rows` | `BUDGET`, `RATIO`, `TILE` | `triton.jit(do_not_specialize=['first', 'rows'])` |
| `_paged_indexer_lengths` | `BATCH`, `QUERIES`, `ROW_STRIDE`, `COLUMN_STRIDE`, `RATIO`, `LOG2_RATIO`, `MIN_USED`, `BLOCK`, `QUERY_BLOCK` | `triton.jit` |
| `_mask_paged_indexer_groups` | `ROWS`, `QUERIES`, `VISIBLE_ROW_STRIDE`, `VISIBLE_COLUMN_STRIDE`, `BUDGET`, `LOG2_RATIO`, `SENTINEL`, `BLOCK` | `triton.jit` |
| `_expand_paged_indexer_groups` | `QUERIES`, `VISIBLE_ROW_STRIDE`, `VISIBLE_COLUMN_STRIDE`, `BUDGET`, `RATIO`, `LOG2_RATIO`, `SENTINEL`, `WIDTH`, `BLOCK` | `triton.jit` |

命名和共享 helper 会导致一次源码 cache-key 更新；不因此声明热态性能收益或特化数下降。共享 helper 在原 kernel 内内联，不增加 launch。现有初始化/dummy/graph 流程负责首次编译；本轮未新增 `AscendTritonJitKernel` warmup 注册，故注册窗口/CompileKey 迁移为 N/A。冷编译、缓存恢复、graph capture 与稳态阶段的实际编译次数尚待 NPU 采集。

## Origin and Differences

- **Origin**: 池化与选择复用 CANN IndexPool/Top-K 入口；保留融合页布局、短历史和 per-request 回退。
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
