# HY4 Decode 融合算子

本文面向 Ascend 950、CANN 9.3、
TP1/DP4/EP4、FP8 KV 与 DFly5 的纯 Decode 场景。

## 接入范围

| 算子 | 路径与条件 |
| --- | --- |
| FlashMLA | compact BF16 KV 经分页 ABI 调用，保留 sink 与空候选查询的零输出。 |
| CATLASS | 按运行条件自动选择，允许 INT32/INT64 索引，进入内核前转换为 INT32。 |
| MegaMhc | 沿用既有跨层与 attention-to-MLP 融合边界。 |
| MegaMoe | `enable_fused_mc2=2`，启用 routed expert 融合；shared expert 保持独立。 |
| 量化 MLA Prolog | 显式设置 `enable_mlapo=true`，适配 MXFP8 投影；非 MXFP8 层保留原路径。 |

此版本的 `enable_fused_mc2=1` 会回退到 dispatch/FFN/combine 路径，
不能作为 MegaMoe 启用值。MegaMoe 与 `multistream_overlap_shared_expert`
互斥，组合配置使用 `false`。

在已有 Decode 服务的 additional config 中合并以下字段：

```json
{
  "hy4_d_swa_bf16": true,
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
适配器重复 Q-A 输出和 gamma 至 2048；Q-B 新增输入通道的权重为零。
epsilon 不变，避免对 BF16 gamma 进行额外缩放舍入。

### 恢复融合的内核前置条件

`project()` 恢复直接调用 CANN Prolog；BF16 不再绕过整个融合算子。
原版 CANN MXFP8 Prolog 会把 FP32 Q-A/KV-A 累加结果直接送入 RMSNorm，
与原路径先输出 BF16 的语义不同。必须先应用
[内核补丁](patches/hy4_prolog_bf16_boundaries.patch)，重编译并部署
**独立 custom OPP 包**。只修改安装目录的头文件不会替换已经编译的二进制。

补丁路径相对于包含 `op_kernel` 的 MLA Prolog 算子源码目录，
V3 入口会引用该共享目录。补丁在现有 UB 临时空间内执行
FP32 → BF16（RINT）→ FP32，覆盖 Q-A 和 KV-A 进入 RMSNorm 的边界；
不新增该边界的 GM 写回或独立算子启动，但新增向量操作的开销需要实测。
构建使用对应 CANN/ops-transformer 版本的完整构建流程，不使用未经验证的通用编译命令。

custom 包保留当前 CANN 9.3.0 的以下相对布局：

- `op_impl/ai_core/tbe/kernel/config/ascend950/ops_transformer/mla_prolog_v3.json`
- `op_impl/ai_core/tbe/kernel/ascend950/ops_transformer/mla_prolog_v3/<kernel>.json`
- `op_impl/ai_core/tbe/kernel/ascend950/ops_transformer/mla_prolog_v3/<kernel>.o`

**完成真实重编译和打包后**，生成部署清单，再把该包放到 custom OPP 搜索路径前面：

```bash
python vllm_ascend/models/hy_v4_flash/prolog_kernel_manifest.py \
  --opp-root /absolute/path/to/custom_opp \
  --source-header /absolute/path/to/patched/mla_prolog/op_kernel/arch35/service_rms_norm_arch35.h
export ASCEND_CUSTOM_OPP_PATH=/absolute/path/to/custom_opp
```

保留现有 `enable_mlapo=true`；没有新增模型配置开关。初始化检查第一个提供
MlaPrologV3 的 custom 包，验证清单中的源码补丁标识、dispatch 配置、kernel metadata
和二进制 SHA256。缺少修正版包或文件被替换时明确报错，不静默切回原生投影，
也不静默运行已知精度有差异的原版内核。清单是部署检查，不是准确率证明；
记录工具不会编译算子，也不能证明打包人员实际使用了指定源码。

### 交付验证状态

本次恢复融合仅做离线审查和 CPU 回归。没有运行 NPU、GPQA、冒烟、探针或性能压测。
此前 BF16 原生路径 GPQA 正式结果为 186/198（93.9394%），该结果
**不能用于证明本次恢复融合版本的精度**。

内核补丁只补齐已发现的两个投影舍入边界，尚未证明充分：
RMSNorm 归约顺序、sqrt/div 与原归一化实现、1024→2048 后的归约及
归一化输出到 MXFP8 的舍入规则仍需验证。请验证人员确认实际加载新 custom 内核，
重启服务并重新捕获图，直接运行同配置全量 GPQA，比较总分和逐题变化；
达到至少 92% 也不自动代表相对于 93.9394% 基线无退化。精度确认后再进行相同负载
吞吐/TPOT/TTFT 对比，确认融合收益保留。验证前此版本属于候选实现。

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

## Paged SWA FlashMLA

Set `hy4_d_swa_bf16=true` on the MooncakeConnectorV2 decode consumer only.
The producer and wire format stay C8. The consumer allocates extra BF16
storage for sliding-window layers and converts received pages before use.
Budget extra device memory for this pool. Sparse layers keep C8.

For DFly5 verification (six queries, 64 heads, window 512), the kernel uses
a cached triangular mask with mode 4 and left span 511. Each layer gathers
only page IDs. Device lengths and FlashMLA metadata are shared within a
forward on the same stream. Set the flag to false to disable the BF16 pool.
For the SWA-only experiment use `enable_mlapo=false` and `enable_fused_mc2=0`.
Enabling quantized Prolog requires the rebuilt kernel described above.
