# HY4 operator reuse and contribution audit

本轮基于 `a006d90a`，逐项复查之前的静态复用清单。原清单的九个 compute 候选包含局部分支，另有一个三行指针 helper；它们不是九个可以不经验证直接替换的完整算子。

## Reuse decisions

| 原候选 | 当前实现 | 保留专用部分的原因 |
| --- | --- | --- |
| Engram Prefill hash 两个入口 | 共用公共 `engram_hash.update_ngram_hash`、`bucket_ngram_hash` 和 request-index wrapper；融合 Decode hash 也使用同一数学片段 | HY4 当前 token 的 -1 mask、有符号 floor modulo、request lookback 和 layer-first 输出不能直接套其他模型的整套 hash kernel |
| BF16 mapped lookup 两个分支 | 与 Qwen PLE 共用 `engram_lookup.gather_bf16_row`；普通、批量、四层 Decode 和 adaptive-reuse 分支保持原调度 | 保留 FP32 输出、正越界 clamp、负 ID mask、指针解析位置及每核多行读取，避免增加 launch 或重复 pointer load |
| Lookup normalization 两条路径 | 与公共 Q-RMS、DFly 共用 `rms_norm.rms_inverse` | 显式区分 sum/width 与 sum*(1/width)，以及 rsqrt 与 sqrt + 校正倒数；不统一有差异的舍入顺序 |
| IndexPool rotation | 与公共 RoPE 共用 `rope.rotate_pair_component` | 历史位置映射、NoPE/RoPE 输出顺序和归一化后 BF16 rounding 留在原融合 kernel |
| 词表索引 | 通用入口位于 `ops/triton/vocab_parallel_embedding.py`，由现有公共 embedding 的 sharded-lookup hook 调用 | 库上对应逻辑是 Torch 表达式；保留单 launch、padding 零行选择和 INT32/INT64 返回契约，不拆成多段 eager Torch |
| 本地专家 mask | 通用入口位于 `ops/triton/local_expert_mask.py`，由现有公共 token-dispatcher hook 调用 | 保留负索引语义以及 mask/dtype conversion 融合，不改变其他模型默认路由 |
| Block-table pointer helper | 已随旧 `prefill.py` 融合入口删除，无剩余调用 | 不为复用一个已删除 helper 重新引入入口 |

前四项实际复用了公共 device helper；后两项把仍需要的融合实现提升到公共功能目录。后两项没有宣称替换成库上不存在的等价 Triton 算子。共享 device helper 在原 kernel 内内联，不新增 launch、host 同步或中间张量。

## Contribution rules applied

对照仓库的 [Triton 合入规范](contribution/triton_operators.md)、[算子质量要求](contribution/operator_quality_bar.md) 和 [warmup 规范](Design_Documents/triton_jit_warmup.md)：

- 108 个现有 JIT 定义统一 runtime 参数/局部变量的 snake_case、constexpr 的 UPPER_SNAKE_CASE 及 tensor 指针命名；所有原有 specialization exclusions 和 compiler options 保持。
- 模型及 DFly worker 不再直接 launch Triton kernel；输入检查、grid、tiling 和 launch 进入 ops 的公共 Python wrapper。共享 lookback/request-index 也通过 wrapper 调用。
- 算子库存逐文件列出；11 组算子文档按模板列出完整公共入口、输入输出、支持条件、原地修改、外部状态、特化参数和测试入口。详见源代码树的 `vllm_ascend/ops/triton/README.md`。
- 保留 IndexPool 批量选择条件、CATLASS 默认策略、Engram CPU offload/UVA guard；不修改功能开关、权重、KV 传输格式或 `setup.py`。
- 没有新增 JIT warmup 注册或改动已有公共 RMS 注册。现有初始化/dummy/graph 流程负责首编；共享 helper 的固定 constexpr 不会新增根 kernel 的运行时配置项。
- 重命名及源码变化会更新 Triton cache key，需要重新冷编译；实际冷编译/稳态特化次数必须由后续 NPU 采集确认，静态检查不能代替该证据。

## Verification scope

命名整理阶段的 108 个定义通过 AST alpha-equivalence 检查。对最终代码再与 `a006d90a` 比较：99 个 JIT body 在还原标识符后完全一致，另外九个仅涉及上述公共数学片段的接入，使用独立参考测试覆盖。该证明不等于 NPU 二进制或性能等价证明。

新增/更新的 CPU interpreter 检查覆盖 INT64 溢出、正/负取模、RMS 精度分支、RoPE 配对和 BF16 masked load。公共 mask 的 NPU nightly 检查覆盖实际 TopK=16、512 experts、空输入、非整 tile、负索引、dtype 和 graph replay。新测试位于 nightly 目录，不新增 pull-request 测试调度条目。

在配套 vLLM `9d86a6a3`、Torch 2.13/CANN 9.3 环境隐藏 NPU 后，最终代码使用仓库内 fixture、无需外部 plugin，合并 CPU 套件通过 745 项、跳过 8 项。跳过项依赖 NPU、未合入 loader 或不同上游 dispatcher。关闭 interpretation、保留默认 runtime mock 的额外检查通过 96 项。已逐文件核对测试快照与最终 Python 文件；格式检查和本地文档链接检查通过。

本轮没有运行 NPU 算子精度、完整 GPQA/AIME 或 AISBench 性能对照；没有把历史分数归属到这版代码，也没有宣称 ITL 收益或性能不变。入库前仍需完成对应验证。
