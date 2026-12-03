# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed, zero-redundancy expert placement for HY4-Flash."""

import json
import re
from pathlib import Path

_EXPERT_NAME = re.compile(
    r"(layers\.(\d+)\.mlp\.experts)\.(?:(\d+)\.)?"
    r"((?:gate_up|gate|up|down)_proj(?:\.weight(?:_scale(?:_inv)?)?|_scale(?:_inv)?)?)"
)


def read_static_maps(path, layer_types, experts, ep_size):
    """Translate the Ascend placement file to logical-to-physical maps keyed by global decoder layer."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    layers = [i for i, kind in enumerate(layer_types) if kind != "dense"]
    records = data["layer_list"]
    if data["moe_layer_count"] != len(layers) or len(records) != len(layers) or experts % ep_size:
        raise ValueError("Static expert placement does not match the HY4 layer count or EP geometry")
    result = {}
    for moe_index, (layer_id, record) in enumerate(zip(layers, records)):
        devices = record["device_list"]
        if record["layer_id"] != moe_index or record["device_count"] != ep_size or len(devices) != ep_size:
            raise ValueError(f"Invalid EP ranks or MoE layer index for decoder layer {layer_id}")
        physical = []
        for rank, device in enumerate(devices):
            ids = device["device_expert"]
            if device["device_id"] != rank or len(ids) != experts // ep_size:
                raise ValueError(f"Invalid expert slots for decoder layer {layer_id}, EP rank {rank}")
            physical.extend(ids)
        if any(type(i) is not int for i in physical) or sorted(physical) != list(range(experts)):
            raise ValueError(f"Expected one physical slot per logical expert in decoder layer {layer_id}")
        inverse = [0] * experts
        for slot, logical in enumerate(physical):
            inverse[logical] = slot
        result[layer_id] = inverse
    return result


def remap_checkpoint_experts(weights, maps):
    """Pass physical slot IDs to the ordinary loader, including for block scales."""
    for name, value in weights:
        match = _EXPERT_NAME.fullmatch(name)
        if match is None:
            yield name, value
            continue
        prefix, layer, expert, leaf = match.groups()
        inverse = maps[int(layer)]
        if expert is not None:
            slot = inverse[int(expert)]
            yield f"{prefix}.{slot}.{leaf}", value
        else:
            if value.ndim != 3 or value.shape[0] != len(inverse):
                raise ValueError(f"Invalid packed expert shape for {name}: {value.shape}")
            for logical, slot in enumerate(inverse):
                yield f"{prefix}.{slot}.{leaf}", value[logical]


def get_worker_placement(worker):
    from vllm.distributed import get_ep_group, get_pp_group

    runner = worker.model_runner
    parallel = runner.parallel_config
    ep = get_ep_group()
    if (
        runner.model_config.hf_text_config.model_type != "hy_v4_flash"
        or not parallel.enable_eplb
        or parallel.eplb_config.num_redundant_experts
        or parallel.data_parallel_size * parallel.tensor_parallel_size != ep.world_size
    ):
        raise ValueError("Expected HY4 dynamic EPLB with TP * DP = EP and zero redundancy")
    state = runner.eplb.state.model_states[runner.model_config.compute_hash()]
    pp = get_pp_group()
    return {
        "rank": pp.rank_in_group * ep.world_size + ep.rank_in_group,
        "world_size": pp.world_size * ep.world_size,
        "local": state.model.num_local_physical_experts,
        "physical_to_logical": state.physical_to_logical_map.tolist(),
    }
