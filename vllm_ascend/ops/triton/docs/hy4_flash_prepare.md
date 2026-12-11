# HY4 graph input preparation

## Description

- **Function**: 融合请求历史 hash/RoPE、embedding gather 和 DFly C8 元数据准备；模型/worker 通过公共 Python wrapper 调用。
- **Formula**: 按 idx_mapping 读取 request history，逐层 n-gram hash；graph padding 写 -1；DFly 候选为 history + local window + causal query prefix。
- **Algorithm flow**: wrapper 按输入布局选择既有分支，分配或接收输出，内部构造 grid/tiling，再提交 kernel 或原生算子；调用方不得直接 launch 私有 kernel。
- **Supported modes**: HY4 生产调用保持 Ascend 950DT 现有 guard；Atlas A2/A3、950PR 未在本轮实机验证，不将 CPU mock/interpreter 当作跨设备证明。

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| 输入 tensor、索引及参数 | Input | fused_engram_hashes 输出 INT32 [L,T,H]，允许更大 capacity buffer 的 strided view；max_query_len 是 host 已知上界（默认 6），不得小于实际 query。token/history、请求 metadata 与参数表必须满足 wrapper 中的连续性检查。embedding 支持显式 strided source/destination。 | 以各入口和下方约束为准 | 签名保持原有维度及 stride 契约 |
| 返回值或显式 output/out | Output | hash、可选 packed_output、rope positions、embedding output、DFly indices/table 均按接口写入 caller-owned buffers。无隐式 D2H、CPU wait 或新分配的持久图状态。num_reqs/padding 与 live query 由调用者指定。 | 各路径保持原 dtype | 与输入容量及有效长度对应 |
| 长度、offset、ratio、scale、模式选项 | Attribute | 由模型配置或 host metadata 提供，不读取设备 tensor 决定 host 分支 | Python int/float/bool/tuple；device 长度仍为整型 tensor | 缺省值见完整入口签名 |

### Public entry points

以下为完整签名；带缺省值的参数可选，其他参数必需。设备 JIT helper 只供 kernel 内联组合，不是 host launch 接口。

| Entry | Signature |
| --- | --- |
| `fused_engram_hashes` | `fused_engram_hashes(input_ids, query_start_loc, idx_mapping, num_computed_tokens, all_token_ids, token_map, multipliers, primes, offsets, pad_id, pad_token_id, visual_ids, output, *, num_reqs=None, max_query_len=MAX_FUSED_QUERY_LEN, rope_state=None, prefill_lens=None, packed_output=None)` |
| `prepare_target_embeddings` | `prepare_target_embeddings(ids, weight, output)` |
| `try_prepare_c8_metadata` | `try_prepare_c8_metadata(snapshot, current, table, indices, active, sources, anchors, num_reqs, batch, window)` |

## Constraints

- fused_engram_hashes 输出 INT32 [L,T,H]，允许更大 capacity buffer 的 strided view；max_query_len 是 host 已知上界（默认 6），不得小于实际 query。token/history、请求 metadata 与参数表必须满足 wrapper 中的连续性检查。embedding 支持显式 strided source/destination。
- hash、可选 packed_output、rope positions、embedding output、DFly indices/table 均按接口写入 caller-owned buffers。无隐式 D2H、CPU wait 或新分配的持久图状态。num_reqs/padding 与 live query 由调用者指定。
- in-place 接口不得与未声明的输入/输出别名重叠；映射 host 表必须保持注册到 eager/graph 工作完成，生命周期由模型层管理。
- 保持原 dtype、cast、舍入、causal mask、fallback 和 launch 参数；unsupported path 仍按现有 wrapper/模型 guard 拒绝或回退，编译和执行错误不得吞掉。
- 整型/索引和数据搬运必须精确相等；浮点比较执行项目 [operator quality bar](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md) 的误差门槛，并单独验证模型精度。

### Specialization and warmup

以下逐项列出本模块 JIT 的 constexpr 和装饰器。dtype、指针对齐、运行时 scalar 的默认 specialization class 也会影响缓存；grid 或 tensor 内容变化本身不创建特化。所有已有 `do_not_specialize`、compiler options 和 tile 值保持。

| Kernel / device helper | Compile-time parameters | Decorator |
| --- | --- | --- |
| `_fused_engram_hash_kernel` | `ALL_STRIDE`, `OUT_LAYER_STRIDE`, `OUT_TOKEN_STRIDE`, `OUT_HEAD_STRIDE`, `NREQ`, `NTOK`, `VOCAB`, `DEPTH`, `NHEAD`, `TOTAL_HEADS`, `MAX_QUERY`, `PAD_ID`, `PAD_TOKEN`, `VISUAL_IDS`, `BLOCK`, `PAD_BLOCK`, `WITH_ROPE`, `ROPE_BLOCK`, `ROPE_DIMS`, `ROPE_STRIDE`, `PREFILL_STRIDE`, `WITH_PACKED_OUTPUT` | `triton.jit` |
| `_target_embedding_prepare_kernel` | `ID_STRIDE`, `WEIGHT_ROW`, `WEIGHT_COL`, `OUTPUT_ROW`, `OUTPUT_COL`, `HIDDEN`, `BLOCK` | `triton.jit` |
| `_prepare_c8_metadata_kernel` | `WIDTH`, `TOPK`, `WINDOW`, `SNAPSHOT_STRIDE`, `SNAPSHOT_COL_STRIDE`, `TABLE_IN_STRIDE`, `TABLE_IN_COL_STRIDE`, `TABLE_OUT_STRIDE`, `TABLE_COLS`, `OUT_WIDTH`, `BLOCK` | `triton.jit(do_not_specialize=['num_reqs'])` |

命名和共享 helper 会导致一次源码 cache-key 更新；不因此声明热态性能收益或特化数下降。共享 helper 在原 kernel 内内联，不增加 launch。现有初始化/dummy/graph 流程负责首次编译；本轮未新增 `AscendTritonJitKernel` warmup 注册，故注册窗口/CompileKey 迁移为 N/A。冷编译、缓存恢复、graph capture 与稳态阶段的实际编译次数尚待 NPU 采集。

## Origin and Differences

- **Origin**: 使用公共 Engram hash primitives、lookback wrapper；保留原融合 kernel、grid、padding program 和选用条件。
- **Differences**: 本轮统一函数/局部变量 snake_case、constexpr UPPER_SNAKE_CASE 和 tensor 指针 `_ptr` 命名；kernel host 调用移到 ops wrapper。保留专用融合的原因在上文约束中说明。
- **Replacement plan**: 上游/公共接口能同时覆盖布局、精度和融合语义并通过对照后，再删除对应专用分支；不以拆成更多 launch 作为复用完成的依据。

## Test Cases

CPU interpreter 覆盖新共享数学片段以及既有 HY4 准备边界：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRITON_INTERPRET=1 pytest -q tests/ut/models/test_hy_v4_flash_prepare_kernels.py
```

NPU 独立参考、实际模型 shape、padding、页/窗口边界和 graph replay 使用下列入口；这是验证命令，**本轮尚未执行 NPU 验证**：

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_prefill_rope.py
```

完整 GPQA/AIME 与 C32 AISBench ITL/TTFT 性能对照仍未完成；历史结果不归属这次代码。算子级通过也不能替代完整模型验证。
