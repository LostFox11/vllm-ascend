# HY4 Flash operators

模型目录只管理模型适配、权重、请求状态及 graph 生命周期；Triton launch、布局检查和 tiling 留在此目录的公共 Python wrapper。原有专用融合与不支持输入的回退条件保持。

| Source | Responsibility / operator document |
| --- | --- |
| [attention_ops.py](attention_ops.py) | [HY4 attention preparation and native attention dispatch](../docs/hy4_flash_attention_ops.md) |
| [cache.py](cache.py) | [HY4 packed C8 cache operations](../docs/hy4_flash_cache.md) |
| [indexpool_ops.py](indexpool_ops.py) | [HY4 IndexPool page operations](../docs/hy4_flash_indexpool_ops.md) |
| [engram_kernels.py](engram_kernels.py) | [HY4 Engram hash, lookup and gate operators](../docs/hy4_flash_engram_kernels.md) |
| [ihc.py](ihc.py) | [HY4 HyperConnection operators](../docs/hy4_flash_ihc.md) |
| [rope.py](rope.py) | [HY4 RoPE and IndexPool rotary preparation](../docs/hy4_flash_rope.md) |
| [dfly.py](dfly.py) | [HY4 DFly tensor operations](../docs/hy4_flash_dfly.md) |
| [prepare.py](prepare.py) | [HY4 graph input preparation](../docs/hy4_flash_prepare.md) |
| [window_flash256.py](window_flash256.py) | [HY4 expanded-window native attention adapter](../docs/hy4_flash_window_flash256.md) |

公共复用入口：Engram hash/lookup/lookback、RMS 和 RoPE 在各自已有功能模块；词表索引在 `../vocab_parallel_embedding.py`，本地专家 mask 在 `../local_expert_mask.py`。已删除旧 `prefill.py` 入口，不再列为现有算子。

逐项决策与验证范围见 [operator reuse audit](../../../../docs/source/developer_guide/hy4_operator_reuse.md)。

CATLASS 在 `vllm_ascend/ops/catlass/hy_v4_flash/`，其 CANN license、算法和编译锁不属于本轮 Triton 命名重构。CPU lookup 及 loader 在 `vllm_ascend/ops/cpu/`，本轮不变。
