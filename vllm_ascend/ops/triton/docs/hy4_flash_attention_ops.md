# HY4 attention preparation and native attention dispatch

## Description

- **Function**: 构造带 sink 的 MLA logits、候选展开、Q/KV 投影输入、C8 紧凑元数据和门控 MXFP8 量化；封装原生 CANN attention。
- **Formula**: logits = q·k * scale；无效候选为 -inf，额外 sink 参与 softmax。门控量化先计算 BF16(x·sigmoid(gate))，再按原 scale 算法量化。
- **Algorithm flow**: wrapper 按输入布局选择既有分支，分配或接收输出，内部构造 grid/tiling，再提交 kernel 或原生算子；调用方不得直接 launch 私有 kernel。
- **Supported modes**: HY4 生产调用保持 Ascend 950DT 现有 guard；Atlas A2/A3、950PR 未在本轮实机验证，不将 CPU mock/interpreter 当作跨设备证明。

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| 输入 tensor、索引及参数 | Input | query/hidden 为 BF16 [T,H,576] 或 [T,D]；稀疏 H=32/K=2048，滑窗 H=64/W=512。cache 为模型分配的 UINT8 C8 记录；索引为 INT32/INT64，负值是 padding。 | 以各入口和下方约束为准 | 签名保持原有维度及 stride 契约 |
| 返回值或显式 output/out | Output | 输出是 context、logits、量化数据/scales 或新分配的整型元数据。原生 attention 的临时 workspace、sink 合并和 graph-padding 策略不变；CANN 异常继续传播。 | 各路径保持原 dtype | 与输入容量及有效长度对应 |
| 长度、offset、ratio、scale、模式选项 | Attribute | 由模型配置或 host metadata 提供，不读取设备 tensor 决定 host 分支 | Python int/float/bool/tuple；device 长度仍为整型 tensor | 缺省值见完整入口签名 |

### Public entry points

以下为完整签名；带缺省值的参数可选，其他参数必需。设备 JIT helper 只供 kernel 内联组合，不是 host launch 接口。

| Entry | Signature |
| --- | --- |
| `c8_sparse_attention` | `c8_sparse_attention(query, kv, indices, sink, scale, **layout)` |
| `attend_compact_c8` | `attend_compact_c8(query, packed, selected, sink, scale, *, fuse_metadata=False, prepared_metadata=None)` |
| `build_mla_logits` | `build_mla_logits(scores, candidates, sink, scale)` |
| `gate_dynamic_mx_quant` | `gate_dynamic_mx_quant(value: torch.Tensor, gate_logits: torch.Tensor)` |
| `expand_decode_candidates` | `expand_decode_candidates(groups, visible)` |
| `is_prefill_batch` | `is_prefill_batch(batch: FlashAttentionMetadata \| None)` |
| `is_decode_batch` | `is_decode_batch(batch: FlashAttentionMetadata \| None)` |
| `native_rms_norm` | `native_rms_norm(value, norm)` |
| `mla_context` | `mla_context(query, selected, kv, sink, scale, *, scores=None, query_fp32=None)` |
| `native_indexpool_rope` | `native_indexpool_rope(nope, even, odd, cos, sin, dtype, *, fuse_layout=True)` |
| `prepare_indexpool_selection` | `prepare_indexpool_selection(visible, query_rows, pool_rows)` |
| `native_indexpool_select` | `native_indexpool_select(query, weights, pool, visible, selection_state=None, *, fuse_postprocess=False)` |
| `reuse_prefill_metadata` | `reuse_prefill_metadata(device, key, create)` |
| `logical_positions` | `logical_positions(first, end, device)` |
| `window_candidates` | `window_candidates(positions, window)` |
| `mla_attention_probs` | `mla_attention_probs(query, latent, candidates, sink, scale)` |
| `window_indices` | `window_indices(first, queries, width, device)` |
| `sparse_lengths` | `sparse_lengths(num_pages, queries, length, device)` |
| `pack_attention_projections` | `pack_attention_projections(query, kv, rope_dim)` |
| `attend_window_chunks` | `attend_window_chunks(query, keys, first, history_start, width, sink, scale, latent_dim, chunk, dtype)` |
| `attend_early` | `attend_early(query, packed, selected, seq_len, sink, scale)` |
| `attend_c8_v2` | `attend_c8_v2(query, cache, block_table, block_size, selected, seq_len, sink, scale, *, compact_prefix, packed_pages=None, allow_wide_queries=False)` |
| `supports_banded_window` | `supports_banded_window(query, sink, window)` |
| `attend_c8_window` | `attend_c8_window(query, cache, block_table, block_size, seq_len, sink, scale, *, window, allow_wide_queries=False)` |
| `compact_c8_metadata` | `compact_c8_metadata(selected)` |
| `window_c8_selection` | `window_c8_selection(logical, window)` |

## Constraints

- query/hidden 为 BF16 [T,H,576] 或 [T,D]；稀疏 H=32/K=2048，滑窗 H=64/W=512。cache 为模型分配的 UINT8 C8 记录；索引为 INT32/INT64，负值是 padding。
- 输出是 context、logits、量化数据/scales 或新分配的整型元数据。原生 attention 的临时 workspace、sink 合并和 graph-padding 策略不变；CANN 异常继续传播。
- in-place 接口不得与未声明的输入/输出别名重叠；映射 host 表必须保持注册到 eager/graph 工作完成，生命周期由模型层管理。
- 保持原 dtype、cast、舍入、causal mask、fallback 和 launch 参数；unsupported path 仍按现有 wrapper/模型 guard 拒绝或回退，编译和执行错误不得吞掉。
- 整型/索引和数据搬运必须精确相等；浮点比较执行项目 [operator quality bar](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md) 的误差门槛，并单独验证模型精度。

### Specialization and warmup

以下逐项列出本模块 JIT 的 constexpr 和装饰器。dtype、指针对齐、运行时 scalar 的默认 specialization class 也会影响缓存；grid 或 tensor 内容变化本身不创建特化。所有已有 `do_not_specialize`、compiler options 和 tile 值保持。

| Kernel / device helper | Compile-time parameters | Decorator |
| --- | --- | --- |
| `_build_mla_logits` | `CANDIDATE_COL_STRIDE`, `SINK_STRIDE`, `HEADS`, `SCALE`, `TILE`, `SHORT_ROW` | `triton.jit(do_not_specialize=['rows', 'width', 'candidate_row_stride'])` |
| `_gate_dynamic_mx_quant` | `GROUP_SIZE`, `GROUPS_PER_PROGRAM`, `E4_M3_MAX`, `E4_M3_MAX_EXPONENT` | `triton.jit(do_not_specialize=['num_groups'])` |
| `_expand_decode_candidates` | `TILE`, `RATIO`, `BUDGET`, `CANDIDATES` | `triton.jit(do_not_specialize=['rows'])` |
| `_split_rope_projection` | `MAIN`, `ROPE`, `BLOCK` | `triton.jit` |
| `_pack_attention_projections` | `HEADS`, `NOPE`, `LATENT`, `ROPE`, `Q_TILE`, `KV_TILE` | `triton.jit(do_not_specialize=['rows', 'q_programs'])` |
| `_sink_correct_into` | `FIRST_HEAD`, `CONTEXT_TOKEN_STRIDE`, `CONTEXT_VALUE_STRIDE`, `MAX_TOKEN_STRIDE`, `SUM_TOKEN_STRIDE`, `SINK_STRIDE`, `OUTPUT_HEADS`, `VALUE_DIM`, `TILE_ROWS` | `triton.jit(do_not_specialize=['tokens', 'max_head_stride', 'sum_head_stride', 'context_head_stride'])` |
| `_prepare_indexpool_geometry` | `ROWS`, `STRIDE`, `BLOCK`, `LOG2_RATIO`, `RATIO`, `MIN_USED` | `triton.jit` |
| `_compact_c8_metadata` | `WIDTH`, `ROW_STRIDE`, `COLUMN_STRIDE`, `BLOCK` | `triton.jit` |
| `_window_c8_selection` | `QUERIES`, `ROW_STRIDE`, `COLUMN_STRIDE`, `WINDOW`, `BLOCK` | `triton.jit` |

命名和共享 helper 会导致一次源码 cache-key 更新；不因此声明热态性能收益或特化数下降。共享 helper 在原 kernel 内内联，不增加 launch。现有初始化/dummy/graph 流程负责首次编译；本轮未新增 `AscendTritonJitKernel` warmup 注册，故注册窗口/CompileKey 迁移为 N/A。冷编译、缓存恢复、graph capture 与稳态阶段的实际编译次数尚待 NPU 采集。

## Origin and Differences

- **Origin**: CANN attention、MXFP8 和紧凑 C8 的现有 Ascend 公共入口；保留 HY4 的因果可见性、sink、padding 和打包布局。
- **Differences**: 本轮统一函数/局部变量 snake_case、constexpr UPPER_SNAKE_CASE 和 tensor 指针 `_ptr` 命名；kernel host 调用移到 ops wrapper。保留专用融合的原因在上文约束中说明。
- **Replacement plan**: 上游/公共接口能同时覆盖布局、精度和融合语义并通过对照后，再删除对应专用分支；不以拆成更多 launch 作为复用完成的依据。

## Test Cases

CPU interpreter 覆盖新共享数学片段以及既有 HY4 准备边界：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRITON_INTERPRET=1 pytest -q tests/ut/models/test_hy_v4_flash_prepare_kernels.py
```

NPU 独立参考、实际模型 shape、padding、页/窗口边界和 graph replay 使用下列入口；这是验证命令，**本轮尚未执行 NPU 验证**：

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_hy4_decode_batch.py tests/e2e/nightly/single_node/ops/singlecard_ops/test_hy4_decode_c8.py
```

完整 GPQA/AIME 与 C32 AISBench ITL/TTFT 性能对照仍未完成；历史结果不归属这次代码。算子级通过也不能替代完整模型验证。
