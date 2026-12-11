# Shared local-expert weight mask

## Description

- **Function**: 为公共 token dispatcher 的 local_expert_weight_mask hook 生成本地专家权重，融合 mask 与输出 dtype 转换。
- **Formula**: output = weights * (expert_map[ids] != -1)；负 ids 按 Torch 索引语义加 num_experts 后访问。
- **Algorithm flow**: wrapper 按输入布局选择既有分支，分配或接收输出，内部构造 grid/tiling，再提交 kernel 或原生算子；调用方不得直接 launch 私有 kernel。
- **Supported modes**: HY4 生产调用保持 Ascend 950DT 现有 guard；Atlas A2/A3、950PR 未在本轮实机验证，不将 CPU mock/interpreter 当作跨设备证明。

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| 输入 tensor、索引及参数 | Input | expert_map 为连续 INT32 [E]；ids 为连续 INT32/INT64 且 -E <= ids < E；weights 同 shape 的浮点张量。各 tensor 同设备。输出 dtype 缺省与 weights 一致，允许 BF16。空输入不 launch。 | 以各入口和下方约束为准 | 签名保持原有维度及 stride 契约 |
| 返回值或显式 output/out | Output | 返回新分配的 weights-shaped tensor，不修改 expert_map、ids 或 weights；非法 expert ID 属于调用者契约，不进行 device-to-host 检查。 | 各路径保持原 dtype | 与输入容量及有效长度对应 |
| 长度、offset、ratio、scale、模式选项 | Attribute | 由模型配置或 host metadata 提供，不读取设备 tensor 决定 host 分支 | Python int/float/bool/tuple；device 长度仍为整型 tensor | 缺省值见完整入口签名 |

### Public entry points

以下为完整签名；带缺省值的参数可选，其他参数必需。设备 JIT helper 只供 kernel 内联组合，不是 host launch 接口。

| Entry | Signature |
| --- | --- |
| `mask_local_experts` | `mask_local_experts(expert_map, ids, weights, *, dtype=None)` |

## Constraints

- expert_map 为连续 INT32 [E]；ids 为连续 INT32/INT64 且 -E <= ids < E；weights 同 shape 的浮点张量。各 tensor 同设备。输出 dtype 缺省与 weights 一致，允许 BF16。空输入不 launch。
- 返回新分配的 weights-shaped tensor，不修改 expert_map、ids 或 weights；非法 expert ID 属于调用者契约，不进行 device-to-host 检查。
- in-place 接口不得与未声明的输入/输出别名重叠；映射 host 表必须保持注册到 eager/graph 工作完成，生命周期由模型层管理。
- 保持原 dtype、cast、舍入、causal mask、fallback 和 launch 参数；unsupported path 仍按现有 wrapper/模型 guard 拒绝或回退，编译和执行错误不得吞掉。
- 整型/索引和数据搬运必须精确相等；浮点比较执行项目 [operator quality bar](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md) 的误差门槛，并单独验证模型精度。

### Specialization and warmup

以下逐项列出本模块 JIT 的 constexpr 和装饰器。dtype、指针对齐、运行时 scalar 的默认 specialization class 也会影响缓存；grid 或 tensor 内容变化本身不创建特化。所有已有 `do_not_specialize`、compiler options 和 tile 值保持。

| Kernel / device helper | Compile-time parameters | Decorator |
| --- | --- | --- |
| `_mask_local_experts` | `EXPERTS`, `BLOCK` | `triton.jit(do_not_specialize=['elements'])` |

命名和共享 helper 会导致一次源码 cache-key 更新；不因此声明热态性能收益或特化数下降。共享 helper 在原 kernel 内内联，不增加 launch。现有初始化/dummy/graph 流程负责首次编译；本轮未新增 `AscendTritonJitKernel` warmup 注册，故注册窗口/CompileKey 迁移为 N/A。冷编译、缓存恢复、graph capture 与稳态阶段的实际编译次数尚待 NPU 采集。

## Origin and Differences

- **Origin**: 公共 TokenDispatcherWithAllGather 的 expert_map[ids] 掩码语义；保留原融合实现并移入公共功能目录，不改变其他模型的默认路由策略。
- **Differences**: 本轮统一函数/局部变量 snake_case、constexpr UPPER_SNAKE_CASE 和 tensor 指针 `_ptr` 命名；kernel host 调用移到 ops wrapper。保留专用融合的原因在上文约束中说明。
- **Replacement plan**: 上游/公共接口能同时覆盖布局、精度和融合语义并通过对照后，再删除对应专用分支；不以拆成更多 launch 作为复用完成的依据。

## Test Cases

CPU interpreter 覆盖新共享数学片段以及既有 HY4 准备边界：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRITON_INTERPRET=1 pytest -q tests/ut/models/test_hy_v4_flash_prepare_kernels.py
```

NPU 独立参考、实际模型 shape、padding、页/窗口边界和 graph replay 使用下列入口；这是验证命令，**本轮尚未执行 NPU 验证**：

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_vocab_and_local_expert_mask.py
```

完整 GPQA/AIME 与 C32 AISBench ITL/TTFT 性能对照仍未完成；历史结果不归属这次代码。算子级通过也不能替代完整模型验证。
