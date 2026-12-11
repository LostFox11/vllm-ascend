# HY4 HyperConnection operators

## Description

- **Function**: 执行首层 embedding/iHC 预处理、pre/post gates、通道加权及 residual；保留精确 CANN mean/sigmoid/reduction。
- **Formula**: pre = sum_c((sigmoid(logit_c)+epsilon) *hidden_c)；post_c = residual_c + gate_c* hidden。首层预计算 gates 使用原通道顺序和舍入边界。
- **Algorithm flow**: wrapper 按输入布局选择既有分支，分配或接收输出，内部构造 grid/tiling，再提交 kernel 或原生算子；调用方不得直接 launch 私有 kernel。
- **Supported modes**: HY4 生产调用保持 Ascend 950DT 现有 guard；Atlas A2/A3、950PR 未在本轮实机验证，不将 CPU mock/interpreter 当作跨设备证明。

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| 输入 tensor、索引及参数 | Input | 实际模型为 BF16 hidden [T,4,3072]、FP32 gate/logits/scales；wrapper 从输入推导 channels/width。连续布局和 strides 遵循各入口；partial tokens 用 store mask，精确行集合来自 host 调度元数据。 | 以各入口和下方约束为准 | 签名保持原有维度及 stride 契约 |
| 返回值或显式 output/out | Output | 返回 reduced hidden、post gates 或 expanded residual；_parallel_precise_mean 可写入 caller-owned means。其 stream cache 以设备为键并由进程持有；主 stream 与辅助 stream 的 wait 是设备事件，不新增 host synchronize。 | 各路径保持原 dtype | 与输入容量及有效长度对应 |
| 长度、offset、ratio、scale、模式选项 | Attribute | 由模型配置或 host metadata 提供，不读取设备 tensor 决定 host 分支 | Python int/float/bool/tuple；device 长度仍为整型 tensor | 缺省值见完整入口签名 |

### Public entry points

以下为完整签名；带缺省值的参数可选，其他参数必需。设备 JIT helper 只供 kernel 内联组合，不是 host launch 接口。

| Entry | Signature |
| --- | --- |
| `first_ihc_pre` | `first_ihc_pre(embedding, token_ids, gates)` |
| `first_ihc_post` | `first_ihc_post(hidden, embedding, post)` |
| `fused_ihc_pre_tail` | `fused_ihc_pre_tail(hidden, mixes, inverse_rms, scales, bias, magnitude, epsilon)` |
| `fused_ihc_post` | `fused_ihc_post(hidden, residual, gates)` |

## Constraints

- 实际模型为 BF16 hidden [T,4,3072]、FP32 gate/logits/scales；wrapper 从输入推导 channels/width。连续布局和 strides 遵循各入口；partial tokens 用 store mask，精确行集合来自 host 调度元数据。
- 返回 reduced hidden、post gates 或 expanded residual；_parallel_precise_mean 可写入 caller-owned means。其 stream cache 以设备为键并由进程持有；主 stream 与辅助 stream 的 wait 是设备事件，不新增 host synchronize。
- in-place 接口不得与未声明的输入/输出别名重叠；映射 host 表必须保持注册到 eager/graph 工作完成，生命周期由模型层管理。
- 保持原 dtype、cast、舍入、causal mask、fallback 和 launch 参数；unsupported path 仍按现有 wrapper/模型 guard 拒绝或回退，编译和执行错误不得吞掉。
- 整型/索引和数据搬运必须精确相等；浮点比较执行项目 [operator quality bar](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md) 的误差门槛，并单独验证模型精度。

### Specialization and warmup

以下逐项列出本模块 JIT 的 constexpr 和装饰器。dtype、指针对齐、运行时 scalar 的默认 specialization class 也会影响缓存；grid 或 tensor 内容变化本身不创建特化。所有已有 `do_not_specialize`、compiler options 和 tile 值保持。

| Kernel / device helper | Compile-time parameters | Decorator |
| --- | --- | --- |
| `_hy4_first_ihc_pre` | `TOKENS`, `VOCAB_SIZE`, `WIDTH`, `CHANNELS`, `TILE`, `ROWS` | `triton.jit` |
| `_hy4_first_ihc_post` | `TOKENS`, `WIDTH`, `CHANNELS`, `HIDDEN_ROW_STRIDE`, `HIDDEN_COL_STRIDE`, `TILE`, `ROWS` | `triton.jit` |
| `_ihc_pre_gate_logits_kernel` | `CHANNELS`, `MIX_ROW_STRIDE`, `MIX_COL_STRIDE`, `BLOCK` | `triton.jit(do_not_specialize=['tokens'])` |
| `_ihc_pre_weighted_channels_kernel` | `CHANNELS`, `HIDDEN_SIZE`, `MAGNITUDE`, `EPSILON`, `GATE_BLOCK`, `BLOCK` | `triton.jit(do_not_specialize=['tokens'])` |
| `_ihc_post_kernel` | `HIDDEN_SIZE`, `CHANNELS`, `BLOCK` | `triton.jit` |

命名和共享 helper 会导致一次源码 cache-key 更新；不因此声明热态性能收益或特化数下降。共享 helper 在原 kernel 内内联，不增加 launch。现有初始化/dummy/graph 流程负责首次编译；本轮未新增 `AscendTritonJitKernel` warmup 注册，故注册窗口/CompileKey 迁移为 N/A。冷编译、缓存恢复、graph capture 与稳态阶段的实际编译次数尚待 NPU 采集。

## Origin and Differences

- **Origin**: 保留 CANN mean/sigmoid 和原逐行精度路径；公共 RMS 不替换该固定 reduction order，避免改变 GPQA 敏感边界。
- **Differences**: 本轮统一函数/局部变量 snake_case、constexpr UPPER_SNAKE_CASE 和 tensor 指针 `_ptr` 命名；kernel host 调用移到 ops wrapper。保留专用融合的原因在上文约束中说明。
- **Replacement plan**: 上游/公共接口能同时覆盖布局、精度和融合语义并通过对照后，再删除对应专用分支；不以拆成更多 launch 作为复用完成的依据。

## Test Cases

CPU interpreter 覆盖新共享数学片段以及既有 HY4 准备边界：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRITON_INTERPRET=1 pytest -q tests/ut/models/test_hy_v4_flash_prepare_kernels.py
```

NPU 独立参考、实际模型 shape、padding、页/窗口边界和 graph replay 使用下列入口；这是验证命令，**本轮尚未执行 NPU 验证**：

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_hy4_decode_batch.py
```

完整 GPQA/AIME 与 C32 AISBench ITL/TTFT 性能对照仍未完成；历史结果不归属这次代码。算子级通过也不能替代完整模型验证。
