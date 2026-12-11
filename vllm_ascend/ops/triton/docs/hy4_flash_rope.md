# HY4 RoPE and IndexPool rotary preparation

## Description

- **Function**: 准备文本/多模态位置、收集 cos/sin、组合 rotary 输入并旋转 IndexPool 行。
- **Formula**: rotated_even = even*cos - odd*sin；rotated_odd = odd*cos + even*sin。IndexPool 行保留前 64 NoPE 和后 64 RoPE，并保持归一化后的 BF16 rounding。
- **Algorithm flow**: wrapper 按输入布局选择既有分支，分配或接收输出，内部构造 grid/tiling，再提交 kernel 或原生算子；调用方不得直接 launch 私有 kernel。
- **Supported modes**: HY4 生产调用保持 Ascend 950DT 现有 guard；Atlas A2/A3、950PR 未在本轮实机验证，不将 CPU mock/interpreter 当作跨设备证明。

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| 输入 tensor、索引及参数 | Input | 位置为 INT64，可含 3 轴 mRoPE；IndexPool vector width=128、rotary width=64，factor half-width=32。group_map 负值指向历史 factors；normalization 可选且不得拆掉原 BF16 边界。 | 以各入口和下方约束为准 | 签名保持原有维度及 stride 契约 |
| 返回值或显式 output/out | Output | 输出是位置/factors、打包输入或旋转后新张量；positions 入口会写入指定位置缓冲。factor cache 按设备、stream、theta 和布局键复用，生命周期属于进程。 | 各路径保持原 dtype | 与输入容量及有效长度对应 |
| 长度、offset、ratio、scale、模式选项 | Attribute | 由模型配置或 host metadata 提供，不读取设备 tensor 决定 host 分支 | Python int/float/bool/tuple；device 长度仍为整型 tensor | 缺省值见完整入口签名 |

### Public entry points

以下为完整签名；带缺省值的参数可选，其他参数必需。设备 JIT helper 只供 kernel 内联组合，不是 host launch 接口。

| Entry | Signature |
| --- | --- |
| `mrope_channel_bits` | `mrope_channel_bits(section)` |
| `gather_mrope_factors` | `gather_mrope_factors(cache, positions, channel_bits)` |
| `pack_rope_inputs` | `pack_rope_inputs(even, odd, cos, sin)` |
| `rope_constants` | `rope_constants(device, stream, theta, rotary_dim, sections, interleaved)` |
| `make_indexpool_rope_factors` | `make_indexpool_rope_factors(positions, theta, rotary_dim, sections, interleaved, stream)` |
| `apply_indexpool_rope_factors` | `apply_indexpool_rope_factors(vectors, factors, start=0, step=1, *, group_map=None, history_factors=None, normalization=None)` |
| `pack_decode_rotary_inputs` | `pack_decode_rotary_inputs(query, key)` |
| `pack_indexpool_rope_output` | `pack_indexpool_rope_output(nope, rotary)` |

## Constraints

- 位置为 INT64，可含 3 轴 mRoPE；IndexPool vector width=128、rotary width=64，factor half-width=32。group_map 负值指向历史 factors；normalization 可选且不得拆掉原 BF16 边界。
- 输出是位置/factors、打包输入或旋转后新张量；positions 入口会写入指定位置缓冲。factor cache 按设备、stream、theta 和布局键复用，生命周期属于进程。
- in-place 接口不得与未声明的输入/输出别名重叠；映射 host 表必须保持注册到 eager/graph 工作完成，生命周期由模型层管理。
- 保持原 dtype、cast、舍入、causal mask、fallback 和 launch 参数；unsupported path 仍按现有 wrapper/模型 guard 拒绝或回退，编译和执行错误不得吞掉。
- 整型/索引和数据搬运必须精确相等；浮点比较执行项目 [operator quality bar](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md) 的误差门槛，并单独验证模型精度。

### Specialization and warmup

以下逐项列出本模块 JIT 的 constexpr 和装饰器。dtype、指针对齐、运行时 scalar 的默认 specialization class 也会影响缓存；grid 或 tensor 内容变化本身不创建特化。所有已有 `do_not_specialize`、compiler options 和 tile 值保持。

| Kernel / device helper | Compile-time parameters | Decorator |
| --- | --- | --- |
| `has_prefill_rope_row` | N/A | `triton.jit` |
| `prefill_rope_position` | N/A | `triton.jit` |
| `_prepare_hy4_rope_positions` | `DIMS`, `STRIDE`, `ROW`, `BLOCK` | `triton.jit` |
| `_gather_mrope_factors` | `POS_SIZE`, `POS_AXIS`, `POS_ROW`, `HEIGHT_BITS`, `WIDTH_BITS`, `BLOCK` | `triton.jit(do_not_specialize=['rows'])` |
| `_pack_rope_inputs` | `HEADS`, `HALF`, `EVEN_ROW`, `EVEN_HEAD`, `EVEN_COL`, `ODD_ROW`, `ODD_HEAD`, `ODD_COL`, `COS_ROW`, `COS_COL`, `SIN_ROW`, `SIN_COL`, `BLOCK` | `triton.jit` |
| `_index_pool_rope_phase` | `ROW_STRIDE`, `AXIS_STRIDE`, `HEIGHT_LIMIT`, `WIDTH_LIMIT`, `ROW_TILE` | `triton.jit(do_not_specialize=['rows'])` |
| `_index_pool_rotate_rows` | `HEADS`, `STEP`, `BLOCK`, `MAPPED`, `WITH_HISTORY`, `APPLY_NORM` | `triton.jit(do_not_specialize=['rows', 'start'])` |
| `_pack_decode_rotary_inputs` | `ROWS`, `HEADS`, `WIDTH`, `Q_ROW`, `Q_HEAD`, `Q_COL`, `K_ROW`, `K_COL`, `HEAD_BLOCK` | `triton.jit` |

命名和共享 helper 会导致一次源码 cache-key 更新；不因此声明热态性能收益或特化数下降。共享 helper 在原 kernel 内内联，不增加 launch。现有初始化/dummy/graph 流程负责首次编译；本轮未新增 `AscendTritonJitKernel` warmup 注册，故注册窗口/CompileKey 迁移为 N/A。冷编译、缓存恢复、graph capture 与稳态阶段的实际编译次数尚待 NPU 采集。

## Origin and Differences

- **Origin**: 与公共 rope.py 共用 rotate_pair_component device helper；HY4 的按请求映射、历史位置和融合归一化保留在原 kernel 内。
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
