# HY4 Flash DFly 独立适配

本变更将模型 PR #24524 的 DFly 适配原样拆出，固定来源为 `a006d90aaf4895c44d41609d31c1710e2959164a`，配套 vLLM 为 `9d86a6a39254f81fc16a0d45b6c1c4c6162f9d27`。

这是叠加在 `codex/hy4-model-base-no-dfly-1211` 上的依赖 PR。基线包含 HY4 目标模型、Engram、分页注意力和可选 Top-K 快照接口；本 PR 增加 DFly 的消费者和执行入口。它不以最小模型 PR #25711 为基线，不能直接应用到尚未适配 HY4 的 Ascend main。

## 拆分范围

- 复用上游 DFly 配置派生、输入准备与投机采样协议；补充 ModelSlim 内嵌草拟模型的配置映射。
- 从同一检查点加载草拟层，复用目标 Embedding 和 LM Head，保留加载完整性检查、slot0 融合及 hidden correction。
- 复用目标 Top-K 和分页 KV；草拟查询的 KV 使用临时存储，不覆盖目标历史。
- 保留 BF16/C8 草拟注意力、DFly 张量算子、M-RoPE 位置信息和接受/拒绝后的锚点处理。
- 保留 DP 采样同步、空闲 rank 补齐及草拟 ACLGraph 的独立内存池、捕获和回放。
- 带入目标模型的安全 token ID 处理和 DFly 输入准备接口，不修改公共 model runner、setup 或公共量化实现。

生产 Python 文件与来源提交逐文件一致。本次只调整变更边界，不重新实现算子或调整数值路径。测试额外修复 CPU NPU mock 的隔离，并在未安装 Triton 时明确跳过解释器用例。

## 启动条件

检查点需要包含 `dfly_num_hidden_layers`、`dfly_target_index_layer`、`dfly_target_kv_layers`、`dfly_mask_token_id` 等有效配置及相应草拟层权重。仅有普通目标模型权重无法开启 DFly。

在包含依赖分支、匹配 vLLM、CANN 和算子库的环境中，沿用 `examples/hy4flash/start_hy4flash.sh` 或 PD 示例。最小的配置增量为：

```bash
--speculative-config '{"method":"dfly","num_speculative_tokens":5}'
```

使用现有的 `VLLM_USE_V2_MODEL_RUNNER=1`。ModelSlim 检查点保留 `--quantization ascend`。PD 的 W4A4 Prefill 端不添加投机配置，W4A8 Decode 端添加上述配置。

目标模型使用完整 Decode 图时，满足本地 TP1 等条件的草拟模型自动捕获图；不满足条件的草拟布局保持 eager。不要通过新增开关绕过这些布局检查。

## 验证与限制

CPU 检查覆盖查询 KV 替换且不修改历史、锚点及因果掩码、ModelSlim/FP8 草拟加载映射、DP 空闲补齐、M-RoPE 和图管理边界。相关结果与完整命令记录在 PR 中。

本次拆分没有重新进行 NPU 推理、完整精度或性能测试，不能把旧分支的结果作为新 PR 的实测成绩。正式运行前通过 AISBench 验证真实权重的正常回复，并保存原生结果与日志；开启图时还要确认日志中的草拟图捕获和回放。
