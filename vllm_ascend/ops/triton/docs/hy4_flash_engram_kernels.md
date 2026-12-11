# HY4 Engram hash, lookup and gate operators

## Description

- **Function**: 计算逐请求 n-gram hash，从已注册 host 表读取 embedding，并执行每头归一化、gate 与 residual。
- **Formula**: rolling ^= mapped_token * multiplier (INT64 wrap)；HY4 hash = floor_mod(rolling, prime)+offset，无效当前 token 为 -1。RMS、gate 和 BF16 转换顺序逐路径保持。
- **Algorithm flow**: wrapper 按输入布局选择既有分支，分配或接收输出，内部构造 grid/tiling，再提交 kernel 或原生算子；调用方不得直接 launch 私有 kernel。
- **Supported modes**: HY4 生产调用保持 Ascend 950DT 现有 guard；Atlas A2/A3、950PR 未在本轮实机验证，不将 CPU mock/interpreter 当作跨设备证明。

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| 输入 tensor、索引及参数 | Input | hash 为 INT32 [L,T,H]，token/参数表为整型；BF16 mapped lookup 输出 FP32 [T,H,D]，FP8 分支保留每行 BF16 scale。四层 Decode 融合要求四张连续 BF16 表。映射 ptrs 必须是有效的 NPU 可访问地址，所有权和生命周期归模型 buffer。 | 以各入口和下方约束为准 | 签名保持原有维度及 stride 契约 |
| 返回值或显式 output/out | Output | 通常返回新输出；out 参数、scatter 和 hash packing 会写入调用者指定缓冲。负 hash 输出零；普通 HY4 mapped lookup 对正越界值保留原边界 clamp。INT8 查表/反量化继续走现有 fallback；不伪造 BF16 映射。 | 各路径保持原 dtype | 与输入容量及有效长度对应 |
| 长度、offset、ratio、scale、模式选项 | Attribute | 由模型配置或 host metadata 提供，不读取设备 tensor 决定 host 分支 | Python int/float/bool/tuple；device 长度仍为整型 tensor | 缺省值见完整入口签名 |

### Public entry points

以下为完整签名；带缺省值的参数可选，其他参数必需。设备 JIT helper 只供 kernel 内联组合，不是 host launch 接口。

| Entry | Signature |
| --- | --- |
| `flash_prefill_hash` | `flash_prefill_hash(input_ids, lookback, starts, num_valid, token_map, multipliers, primes, offsets, output, pad_id, pad_token_id, visual_ids, *, query_starts=None)` |
| `try_gather_decode_engram_rows` | `try_gather_decode_engram_rows(hashes, weight_ptrs, vocab_ends, outputs)` |
| `gather_flash_engram_rows` | `gather_flash_engram_rows(hashes, weight_ptrs, scale_ptrs, head_start, head_end, vocab_start, vocab_end, *, width, chunk_rows, contiguous_bf16, out=None)` |
| `fused_lookup_norm` | `fused_lookup_norm(source, hashes, gamma, epsilon, output_dtype)` |
| `apply_lookup_norm` | `apply_lookup_norm(rows, gamma, dtype, eps, *, inverse=None)` |
| `scatter_engram_rows` | `scatter_engram_rows(source, outputs)` |
| `pack_engram_row_hashes` | `pack_engram_row_hashes(hashes, output)` |
| `fused_residual` | `fused_residual(hidden, value, gamma, inverse, gate, scales, hashes)` |
| `fused_norm_dot_gate` | `fused_norm_dot_gate(key, query, key_norm, query_norm)` |
| `fused_norm_dot_gates` | `fused_norm_dot_gates(first_key, query, gamma_key, gamma_query, eps_key, eps_query)` |
| `engram_gate_epilogue` | `engram_gate_epilogue(dot, gates, channel, scale)` |
| `engram_gates` | `engram_gates(dots, scale)` |
| `engram_residual` | `engram_residual(hidden, hashes, gates, scales, signal, *, gamma=None, inverse=None)` |
| `engram_gate_residual` | `engram_gate_residual(hidden, hashes, dots, scales, value, gamma, inverse, scale)` |
| `gate_dot` | `gate_dot(key, hidden, key_weight, query_weight, channel, epsilon)` |
| `gate_value_inverse` | `gate_value_inverse(value, epsilon)` |
| `engram_normalized_dot` | `engram_normalized_dot(key, query, key_weight, query_weight)` |
| `engram_value_inverse` | `engram_value_inverse(value, epsilon)` |
| `engram_batched_dots` | `engram_batched_dots(keys, query, key_weight, query_weight)` |

## Constraints

- hash 为 INT32 [L,T,H]，token/参数表为整型；BF16 mapped lookup 输出 FP32 [T,H,D]，FP8 分支保留每行 BF16 scale。四层 Decode 融合要求四张连续 BF16 表。映射 ptrs 必须是有效的 NPU 可访问地址，所有权和生命周期归模型 buffer。
- 通常返回新输出；out 参数、scatter 和 hash packing 会写入调用者指定缓冲。负 hash 输出零；普通 HY4 mapped lookup 对正越界值保留原边界 clamp。INT8 查表/反量化继续走现有 fallback；不伪造 BF16 映射。
- in-place 接口不得与未声明的输入/输出别名重叠；映射 host 表必须保持注册到 eager/graph 工作完成，生命周期由模型层管理。
- 保持原 dtype、cast、舍入、causal mask、fallback 和 launch 参数；unsupported path 仍按现有 wrapper/模型 guard 拒绝或回退，编译和执行错误不得吞掉。
- 整型/索引和数据搬运必须精确相等；浮点比较执行项目 [operator quality bar](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md) 的误差门槛，并单独验证模型精度。

### Specialization and warmup

以下逐项列出本模块 JIT 的 constexpr 和装饰器。dtype、指针对齐、运行时 scalar 的默认 specialization class 也会影响缓存；grid 或 tensor 内容变化本身不创建特化。所有已有 `do_not_specialize`、compiler options 和 tile 值保持。

| Kernel / device helper | Compile-time parameters | Decorator |
| --- | --- | --- |
| `_flash_hash_and_store` | `MAX_NGRAM`, `HEADS`, `VISUAL_IDS`, `BLOCK_T` | `triton.jit` |
| `_flash_prefill_hash_kernel` | `MAX_NGRAM`, `HEADS`, `VISUAL_IDS`, `BLOCK_T` | `triton.jit(do_not_specialize=['num_tokens', 'num_reqs', 'num_valid'])` |
| `_flash_prefill_hash_by_request` | `MAX_NGRAM`, `HEADS`, `VISUAL_IDS`, `BLOCK_T` | `triton.jit(do_not_specialize=['num_tokens', 'num_reqs'])` |
| `_flash_engram_mapped_rows_kernel` | `HASH_STRIDE`, `HEAD_START`, `LOCAL_HEADS`, `WIDTH`, `BLOCK`, `CHUNK`, `FP8` | `triton.jit` |
| `_read_batched_bf16_rows` | `HASH_STRIDE`, `HEAD_START`, `HEADS`, `WIDTH`, `COLS`, `CORES`, `ROWS` | `triton.jit` |
| `_decode_engram_rows_kernel` | `LAYER_STRIDE`, `HEADS`, `WIDTH`, `COLS`, `END0`, `END1`, `END2`, `END3`, `CORES`, `ROWS` | `triton.jit(do_not_specialize=['count'])` |
| `_flash_engram_batched_bf16_kernel` | `HASH_STRIDE`, `HEAD_START`, `HEADS`, `WIDTH`, `COLS`, `CORES`, `ROWS` | `triton.jit` |
| `_plan_mapped_row_reuse` | `HASH_STRIDE`, `HEAD_START`, `HEADS`, `HEAD_TILE`, `PLAN_ROWS`, `SEARCH_STEPS` | `triton.jit` |
| `_should_reuse_mapped_rows` | `PLAN_BLOCK` | `triton.jit` |
| `_read_adaptive_mapped_rows` | `HASH_STRIDE`, `HEAD_START`, `HEADS`, `WIDTH`, `HEAD_TILE`, `REUSE_COLS`, `DIRECT_COLS`, `CORES`, `ROWS_PER_TILE`, `PLAN_BLOCK` | `triton.jit` |
| `_expand_mapped_reused_rows` | `ROW_WIDTH`, `BLOCK_WIDTH`, `CORES`, `PLAN_BLOCK` | `triton.jit` |
| `_lookup_norm_kernel` | `ROW_STRIDE`, `HEAD_STRIDE`, `COL_STRIDE`, `HASH_ROW_STRIDE`, `HASH_HEAD_STRIDE`, `HEADS`, `WIDTH`, `EPSILON`, `BLOCK` | `triton.jit` |
| `_apply_lookup_norm_with_inverse` | `HEADS`, `WIDTH`, `BLOCK`, `CORES` | `triton.jit(do_not_specialize=['tokens'])` |
| `_apply_lookup_norm` | `EPS`, `HEADS`, `WIDTH`, `BLOCK`, `CORES` | `triton.jit(do_not_specialize=['groups'])` |
| `_scatter_engram_rows` | `STRIDES`, `N`, `HEADS`, `DIM`, `SOURCE_LAYER`, `BLOCK` | `triton.jit` |
| `_pack_engram_row_hashes` | `S0`, `S1`, `S2`, `T`, `H`, `N`, `BLOCK` | `triton.jit` |
| `_residual_kernel` | `ROWS`, `CHANNELS`, `WIDTH`, `HASH_WIDTH`, `HASH_BLOCK`, `BLOCK` | `triton.jit` |
| `_norm_dot_gate_kernel` | `KEY_ROW_STRIDE`, `KEY_COL_STRIDE`, `QUERY_ROW_STRIDE`, `QUERY_COL_STRIDE`, `WIDTH`, `EPS_KEY`, `EPS_QUERY`, `SCALE`, `BLOCK` | `triton.jit` |
| `_norm_dot_gate_many_kernel` | `KEY_ROW_STRIDE`, `KEY_COL_STRIDE`, `CHANNELS`, `WIDTH`, `EPS_KEY`, `EPS_QUERY`, `SCALE`, `BLOCK` | `triton.jit` |
| `_flash_prefill_gate` | `SCALE`, `DTYPE` | `triton.jit` |
| `_engram_gate_epilogue` | `SCALE`, `CHANNEL`, `CHANNELS`, `BLOCK` | `triton.jit(do_not_specialize=['rows'])` |
| `_engram_gates` | `SCALE`, `BLOCK` | `triton.jit(do_not_specialize=['rows'])` |
| `_engram_residual` | `WIDTH`, `CHANNELS`, `HEADS`, `HASH_ROW`, `HASH_COL`, `BLOCK`, `NORMALIZE` | `triton.jit(do_not_specialize=['tokens'])` |
| `_engram_gate_residual` | `WIDTH`, `HEADS`, `HASH_ROW`, `HASH_COL`, `GATE_SCALE`, `ROWS`, `COLS` | `triton.jit(do_not_specialize=['tokens'])` |
| `_add_halves` | `WIDTH` | `triton.jit` |
| `_fold_1024` | N/A | `triton.jit` |
| `_reduce_3072` | N/A | `triton.jit` |
| `_rstd` | `EPS` | `triton.jit` |
| `_prod` | N/A | `triton.jit` |
| `_engram_gate_dot_ordered` | `CHANNEL`, `EPS` | `triton.jit(do_not_specialize=['key_stride'])` |
| `_load_square` | N/A | `triton.jit` |
| `_engram_gate_value_inverse` | `EPS` | `triton.jit(do_not_specialize=['value_stride'])` |
| `_engram_norm_squares` | `QUERY_STRIDE`, `TILE_ROWS`, `TILE_COLS` | `triton.jit(do_not_specialize=['rows'])` |
| `_engram_norm_products` | `QUERY_STRIDE`, `TILE_ROWS`, `TILE_COLS` | `triton.jit(do_not_specialize=['rows'])` |
| `_engram_value_squares` | `TILE` | `triton.jit(do_not_specialize=['count'])` |
| `_engram_qk_squares` | `WIDTH`, `CHANNELS`, `TILE_ROWS`, `TILE_COLS` | `triton.jit(do_not_specialize=['rows'])` |
| `_engram_qk_products` | `WIDTH`, `CHANNELS`, `TILE_ROWS`, `TILE_COLS` | `triton.jit(do_not_specialize=['rows'])` |

命名和共享 helper 会导致一次源码 cache-key 更新；不因此声明热态性能收益或特化数下降。共享 helper 在原 kernel 内内联，不增加 launch。现有初始化/dummy/graph 流程负责首次编译；本轮未新增 `AscendTritonJitKernel` warmup 注册，故注册窗口/CompileKey 迁移为 N/A。冷编译、缓存恢复、graph capture 与稳态阶段的实际编译次数尚待 NPU 采集。

## Origin and Differences

- **Origin**: 复用公共 Engram hash 更新/取模、BF16 row load 和 RMS 归约。保留 HY4 的有符号取模、FP32 输出、sqrt/校正倒数及融合四层调度。
- **Differences**: 本轮统一函数/局部变量 snake_case、constexpr UPPER_SNAKE_CASE 和 tensor 指针 `_ptr` 命名；kernel host 调用移到 ops wrapper。保留专用融合的原因在上文约束中说明。
- **Replacement plan**: 上游/公共接口能同时覆盖布局、精度和融合语义并通过对照后，再删除对应专用分支；不以拆成更多 launch 作为复用完成的依据。

## Test Cases

CPU interpreter 覆盖新共享数学片段以及既有 HY4 准备边界：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRITON_INTERPRET=1 pytest -q tests/ut/models/test_hy_v4_flash_prepare_kernels.py
```

NPU 独立参考、实际模型 shape、padding、页/窗口边界和 graph replay 使用下列入口；这是验证命令，**本轮尚未执行 NPU 验证**：

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_flash_bf16_engram.py tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_flash_int8_engram.py
```

完整 GPQA/AIME 与 C32 AISBench ITL/TTFT 性能对照仍未完成；历史结果不归属这次代码。算子级通过也不能替代完整模型验证。
