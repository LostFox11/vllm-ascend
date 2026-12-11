# HY4 DFly tensor operations

## Description

- **Function**: 压紧 draft 的有效 C8 候选，执行双 RMS/concat、门控 residual 和有舍入边界的 add/RMS。
- **Formula**: 双 RMS 分别计算 (x*rsqrt(mean(x²)+eps))*gamma，再 concat；门控 residual 先将 gate*branch 转为 branch dtype，再与 FP32 anchor 相加。
- **Algorithm flow**: wrapper 按输入布局选择既有分支，分配或接收输出，内部构造 grid/tiling，再提交 kernel 或原生算子；调用方不得直接 launch 私有 kernel。
- **Supported modes**: HY4 生产调用保持 Ascend 950DT 现有 guard；Atlas A2/A3、950PR 未在本轮实机验证，不将 CPU mock/interpreter 当作跨设备证明。

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| 输入 tensor、索引及参数 | Input | 激活通常 BF16 [T,D]；gamma FP32/BF16。C8 rows 为 UINT8 packed records，selected 为 [B,Q,K] 整型且 -1 padding；share_history 必须保持每条请求的因果 query 长度。 | 以各入口和下方约束为准 | 签名保持原有维度及 stride 契约 |
| 返回值或显式 output/out | Output | 返回新张量、紧凑候选和 active mask；原生注意力保留每 tile 最大八个请求的既有调度和部分尾 tile。无额外 CPU 同步。 | 各路径保持原 dtype | 与输入容量及有效长度对应 |
| 长度、offset、ratio、scale、模式选项 | Attribute | 由模型配置或 host metadata 提供，不读取设备 tensor 决定 host 分支 | Python int/float/bool/tuple；device 长度仍为整型 tensor | 缺省值见完整入口签名 |

### Public entry points

以下为完整签名；带缺省值的参数可选，其他参数必需。设备 JIT helper 只供 kernel 内联组合，不是 host launch 接口。

| Entry | Signature |
| --- | --- |
| `compact_draft_c8_rows` | `compact_draft_c8_rows(rows, selected, *, share_history=False)` |
| `dual_rms_concat` | `dual_rms_concat(a, b, norm_a, norm_b)` |
| `gated_residual` | `gated_residual(anchor, branch, gate)` |
| `rounded_add_rms_norm` | `rounded_add_rms_norm(hidden, residual, norm)` |
| `draft_swiglu_quant` | `draft_swiglu_quant(gate_up, scale_alg)` |
| `draft_c8_attention` | `draft_c8_attention(query, rows, selected, sink, scale, *, block_size=None)` |
| `draft_add_rms_norm` | `draft_add_rms_norm(hidden, residual, norm)` |

## Constraints

- 激活通常 BF16 [T,D]；gamma FP32/BF16。C8 rows 为 UINT8 packed records，selected 为 [B,Q,K] 整型且 -1 padding；share_history 必须保持每条请求的因果 query 长度。
- 返回新张量、紧凑候选和 active mask；原生注意力保留每 tile 最大八个请求的既有调度和部分尾 tile。无额外 CPU 同步。
- in-place 接口不得与未声明的输入/输出别名重叠；映射 host 表必须保持注册到 eager/graph 工作完成，生命周期由模型层管理。
- 保持原 dtype、cast、舍入、causal mask、fallback 和 launch 参数；unsupported path 仍按现有 wrapper/模型 guard 拒绝或回退，编译和执行错误不得吞掉。
- 整型/索引和数据搬运必须精确相等；浮点比较执行项目 [operator quality bar](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md) 的误差门槛，并单独验证模型精度。

### Specialization and warmup

以下逐项列出本模块 JIT 的 constexpr 和装饰器。dtype、指针对齐、运行时 scalar 的默认 specialization class 也会影响缓存；grid 或 tensor 内容变化本身不创建特化。所有已有 `do_not_specialize`、compiler options 和 tile 值保持。

| Kernel / device helper | Compile-time parameters | Decorator |
| --- | --- | --- |
| `_compact_c8_indices_kernel` | `QUERIES`, `CANDIDATES`, `BLOCK`, `SHARE_HISTORY` | `triton.jit` |
| `_dual_rms_concat_kernel` | `A_STRIDE`, `B_STRIDE`, `A_COL`, `B_COL`, `WIDTH`, `EPS_A`, `EPS_B`, `BLOCK` | `triton.jit` |
| `_gated_residual_kernel` | `COUNT`, `WIDTH`, `ANCHOR_ROW`, `ANCHOR_COL`, `BRANCH_ROW`, `BRANCH_COL`, `GATE_STRIDE`, `BLOCK` | `triton.jit` |
| `_rounded_add_rms_kernel` | `WIDTH`, `HS0`, `HS1`, `RS0`, `RS1`, `EPSILON`, `BLOCK` | `triton.jit` |

命名和共享 helper 会导致一次源码 cache-key 更新；不因此声明热态性能收益或特化数下降。共享 helper 在原 kernel 内内联，不增加 launch。现有初始化/dummy/graph 流程负责首次编译；本轮未新增 `AscendTritonJitKernel` warmup 注册，故注册窗口/CompileKey 迁移为 N/A。冷编译、缓存恢复、graph capture 与稳态阶段的实际编译次数尚待 NPU 采集。

## Origin and Differences

- **Origin**: 双 RMS 使用公共 rms_inverse；保留独立输入 eps、BF16 add 舍入、紧凑索引和 CANN attention 接口。
- **Differences**: 本轮统一函数/局部变量 snake_case、constexpr UPPER_SNAKE_CASE 和 tensor 指针 `_ptr` 命名；kernel host 调用移到 ops wrapper。保留专用融合的原因在上文约束中说明。
- **Replacement plan**: 上游/公共接口能同时覆盖布局、精度和融合语义并通过对照后，再删除对应专用分支；不以拆成更多 launch 作为复用完成的依据。

## Test Cases

CPU interpreter 覆盖新共享数学片段以及既有 HY4 准备边界：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRITON_INTERPRET=1 pytest -q tests/ut/models/test_hy_v4_flash_prepare_kernels.py
```

NPU 独立参考、实际模型 shape、padding、页/窗口边界和 graph replay 使用下列入口；这是验证命令，**本轮尚未执行 NPU 验证**：

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_hy4_decode_c8.py
```

完整 GPQA/AIME 与 C32 AISBench ITL/TTFT 性能对照仍未完成；历史结果不归属这次代码。算子级通过也不能替代完整模型验证。
