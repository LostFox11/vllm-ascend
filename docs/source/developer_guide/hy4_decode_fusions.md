# HY4 Decode 融合算子

本改动基于 PR #24524 的 `53c34ac9`，面向 Ascend 950、CANN 9.3、
TP1/DP4/EP4、FP8 KV 与 DFly5 的纯 Decode 场景。

## 接入范围

| 算子 | 路径与条件 |
| --- | --- |
| FlashMLA | compact BF16 KV 经分页 ABI 调用，保留 sink 与空候选查询的零输出。 |
| CATLASS | `enable_sparse_decode_catlass=true`，允许 INT32/INT64 索引，进入内核前转换为 INT32。 |
| MegaMhc | 沿用既有跨层与 attention-to-MLP 融合边界。 |
| MegaMoe | `enable_fused_mc2=2`，启用 routed expert 融合；shared expert 保持独立。 |
| 量化 MLA Prolog | 显式设置 `enable_mlapo=true`，适配 MXFP8 投影；非 MXFP8 层保留原路径。 |

此版本的 `enable_fused_mc2=1` 会回退到 dispatch/FFN/combine 路径，
不能作为 MegaMoe 启用值。MegaMoe 与 `multistream_overlap_shared_expert`
互斥，组合配置使用 `false`。

在已有 Decode 服务的 additional config 中合并以下字段：

```json
{
  "enable_sparse_decode_catlass": true,
  "enable_mlapo": true,
  "enable_fused_mc2": 2,
  "multistream_overlap_shared_expert": false
}
```

使用已有 [PD 启动示例](../../../examples/hy4flash/pd_118/README.md) 的环境与配对引擎。
CATLASS 路径需要在同一 Python 环境安装 `ascend-catlass==2.3.0`。
启用后重启服务，重新捕获 Decode 和 DFly 图。

## Prolog 适配

当前 CANN Prolog 接受 Q LoRA rank 1536/2048；HY4 checkpoint 为 1024。
适配器将 Q-A 输出和 Q-B 输入补零至 2048，同时将 RMSNorm epsilon
乘以 `1024/2048`、gamma 乘以其平方根。FP32 实数计算下此变换保持
原归一化语义，BF16 与 MXFP8 量化误差仍需整网精度评估。

Prolog 已输出经过 Uk 吸收的 latent query，后续 attention 跳过重复吸收。
Indexer 继续使用原始 1024 维 BF16 query norm；多模态交错 RoPE 和
C8 cache 写入仍由现有路径完成。Prolog 使用每层独立的 BF16 KV 暂存，
不会修改 scheduler 所有的持久 KV 布局。

权重、scale、slot 与 KV 暂存由 attention 层持有；权重重载原地更新，
保留图捕获引用的地址。超过暂存容量的 Decode 批次保留原投影路径。

## 性能记录

2026-12-10，真实 W4A8_MXFP 权重，四张 Ascend 950，TP1/DP4/EP4，
DFly5、FP8 KV、FULL_DECODE_ONLY。使用已有 Prefill KV 回放，
命令参数为输入 131072、输出 1024、128 条请求、全局并发 32；
套用 chat template 后实际输入为 131093 tokens。

| 指标 | FlashMLA + CATLASS 基线 | 加入量化 Prolog 与 MegaMoe |
| --- | ---: | ---: |
| 成功 / 失败 | 128 / 0 | 128 / 0 |
| 输出吞吐 (token/s) | 1069.8738 | 1113.3860 |
| 平均 TPOT (ms) | 26.6 | 25.2 |
| P99 TPOT (ms) | 37.9 | 35.6 |
| 平均 TTFT (ms) | 655.3 | 1109.3 |

本次为组合方案的单轮比较，输出吞吐增加约 4.1%，平均 TTFT 同时升高。
该数据不能用于单算子收益归因。测量对应实验实现；提交整理增加了地址
重载保护和超容量回退，未对整理后的版本重跑性能。

组合方案只执行了性能测试，未做新一轮整网精度评测或 profiling。
原有 FlashMLA 的 16 项与 CATLASS 的 24 项算子检查来自此前验证，
不能替代新 Prolog padding 和 MegaMoe 组合的整网精度结论。

## PR 前验证

运行新增与已有的 Decode 算子、CATLASS、attention context 回归测试，
并执行 `bash format.sh ci`。正式上游合入前仍需补齐组合方案的
整网精度验证与整理后版本的硬件回归。
