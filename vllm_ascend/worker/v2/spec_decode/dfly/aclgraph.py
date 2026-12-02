# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ACLGraph capture for DFly's persistent C8 query buffers."""

import torch
from vllm.config import CUDAGraphMode
from vllm.distributed.parallel_state import get_dp_group, get_pp_group, get_tp_group
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

from vllm_ascend.distributed.parallel_state import get_lmhead_tp_group
from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode
from vllm_ascend.worker.v2.aclgraph_utils import model_capture_wrapper
from vllm_ascend.worker.v2.utils import communicator_switch

logger = init_logger_ascend(__name__)


class DFlyAclGraphManager(CudaGraphManager):
    def __init__(self, vllm_config, device, cudagraph_mode, decode_query_lens, *, decode_request_sizes, speculator):
        super().__init__(
            vllm_config,
            device,
            cudagraph_mode,
            decode_query_lens,
            decode_request_sizes=decode_request_sizes,
        )
        self.speculator = speculator
        # Target hidden/top-k storage must not share the draft output pool.
        self.pool = torch.npu.graph_pool_handle()

    def _capture_stream(self, desc):
        # vLLM's current_stream() may retain an earlier thread-local stream.
        # Keep the graph body on the stream used by the vocab group contexts.
        if desc.num_ubatches == 1 and self.capture_stream is not None:
            return self.capture_stream
        return super()._capture_stream(desc)

    @staticmethod
    def dp_graph_supported(speculator):
        """Keep draft projections local; allow the shared fine-grained vocab groups."""
        for parallel in (speculator.vllm_config.parallel_config, speculator.speculative_config.draft_parallel_config):
            if any(
                getattr(parallel, field) != 1
                for field in (
                    "tensor_parallel_size",
                    "pipeline_parallel_size",
                    "prefill_context_parallel_size",
                    "decode_context_parallel_size",
                )
            ):
                return False
        embedding = speculator.target.model.embed_tokens
        head = speculator.target.lm_head
        for module in (embedding, head):
            if (
                getattr(module, "tp_size", None) != 1
                and getattr(module, "parallel_mode", None) is not VocabParallelMode.FINE_GRAINED
            ):
                return False
        exchange = getattr(embedding, "token_exchange_group", None)
        if exchange is not None and getattr(embedding, "parallel_mode", None) is not VocabParallelMode.FINE_GRAINED:
            return False
        reduce_group = getattr(embedding, "output_reduce_group", None)
        if reduce_group is not None and reduce_group.world_size > 1:
            return False
        return all(getattr(module, "tp_size", 1) == 1 for module in speculator.model.modules())

    @classmethod
    def create(cls, speculator, cudagraph_mode):
        if not cudagraph_mode.has_full_cudagraphs() or speculator.speculative_config.enforce_eager:
            return None
        enable_dp_graph = speculator.vllm_config.additional_config.get("hy4flash_dfly_dp_graph", False)
        if not isinstance(enable_dp_graph, bool):
            raise ValueError("hy4flash_dfly_dp_graph must be a boolean")
        if speculator.dp_size > 1:
            if not enable_dp_graph:
                return None
            if not cls.dp_graph_supported(speculator):
                logger.warning_once(
                    "HYV4 DFly DP ACLGraph requires a local TP1 draft with local or fine-grained "
                    "Embedding/LMHead groups; keeping eager drafting for this layout."
                )
                return None
        compilation = speculator.vllm_config.compilation_config
        width = speculator.num_query_per_req
        max_reqs = min(speculator.max_num_reqs, speculator.max_num_tokens // width)
        graph_batches = sorted(
            {size for size in compilation.decode_cudagraph_capture_request_sizes or () if 0 < size <= max_reqs}
        )
        if not graph_batches:
            return None
        manager = cls(
            speculator._draft_vllm_config,
            speculator.device,
            CUDAGraphMode.FULL_DECODE_ONLY,
            {width: max_reqs},
            decode_request_sizes=graph_batches,
            speculator=speculator,
        )
        if speculator.dp_size > 1:
            logger.info(
                "HYV4 DFly DP ACLGraph enabled for %d replicas; capture request sizes: %s.",
                speculator.dp_size,
                graph_batches,
            )
        return manager

    def _extra_capture_groups(self):
        """Upstream covers TP/PP/DP; include the independent vocab groups once."""
        speculator = self.speculator
        if not speculator._requires_dp_vocab_sync():
            return []
        defaults = {id(group) for group in (get_tp_group(), get_pp_group(), get_dp_group())}
        candidates = []
        head = speculator.target.lm_head
        if getattr(head, "parallel_mode", None) is VocabParallelMode.FINE_GRAINED and head.tp_size > 1:
            candidates.append(get_lmhead_tp_group())
        exchange = getattr(speculator.target.model.embed_tokens, "token_exchange_group", None)
        if exchange is not None and exchange.world_size > 1:
            candidates.append(exchange)
        groups = []
        seen = set(defaults)
        for group in candidates:
            if id(group) not in seen:
                seen.add(id(group))
                groups.append(group)
        return groups

    @torch.inference_mode()
    def capture(self):
        if not self.needs_capture():
            return
        speculator = self.speculator

        def create_forward_fn(desc, warmup):
            batch = desc.num_tokens // speculator.num_query_per_req
            # Prepare inputs and persistent C8 indices outside capture. The
            # captured model reads their current device values on every replay.
            speculator._prepare_query(None, 0, batch)
            metadata = speculator._query_attention_state(desc, 0, None)
            return lambda mode: speculator._run_query_model(desc.num_tokens, metadata, mode)

        with communicator_switch(), model_capture_wrapper(speculator, False):
            groups = self._extra_capture_groups()
            kwargs = {}
            if groups:
                # Native HCCL operations join NPUGraph on this common stream.
                # GroupCoordinator.graph_capture is CUDA-communicator-specific.
                kwargs["stream"] = torch.npu.Stream(device=self.device)
            super().capture(create_forward_fn, progress_bar_desc="Capturing HYV4 DFly ACLGraphs", **kwargs)
