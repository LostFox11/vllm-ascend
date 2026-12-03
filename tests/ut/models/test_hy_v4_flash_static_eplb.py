# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.models.hy_v4_flash.static_eplb import read_static_maps, remap_checkpoint_experts

capture_layout = runpy.run_path(str(Path(__file__).resolve().parents[3] / "examples/eplb/hy4_static_from_snapshot.py"))[
    "capture_layout"
]


def write_layout(path, rows):
    layers = [
        {
            "layer_id": i,
            "device_count": 2,
            "device_list": [{"device_id": rank, "device_expert": ids} for rank, ids in enumerate(row)],
        }
        for i, row in enumerate(rows)
    ]
    path.write_text(json.dumps({"moe_layer_count": len(rows), "layer_list": layers}))
    return path


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("leaf", ["gate_up_proj", "down_proj.weight_scale_inv", "up_proj_scale", "gate_proj.weight"])
def test_static_weights_follow_logical_topk(tmp_path, packed, leaf):
    path = write_layout(tmp_path / "map.json", [[[1, 2], [3, 0]], [[3, 1], [0, 2]]])
    maps = read_static_maps(path, ["dense", "moe", "dense", "moe"], 4, 2)
    weights = torch.arange(16).view(4, 2, 2)
    for layer, physical in ((1, [1, 2, 3, 0]), (3, [3, 1, 0, 2])):
        prefix = f"layers.{layer}.mlp.experts."
        parts = (
            [(prefix + leaf, weights)]
            if packed
            else [(f"{prefix}{i}.{leaf}", value) for i, value in enumerate(weights)]
        )
        loaded = dict(remap_checkpoint_experts(parts, maps))
        assert all(
            torch.equal(loaded[f"{prefix}{slot}.{leaf}"], weights[logical]) for slot, logical in enumerate(physical)
        )
        for logical, slot in enumerate(maps[layer]):
            assert physical[slot] == logical
    gate = ("layers.1.mlp.gate.e_score_correction_bias", weights)
    assert list(remap_checkpoint_experts([gate], maps))[0][1] is weights


@pytest.mark.parametrize("ids", [[[0, 1], [1, 3]], [[0, 1], [2, 4]], [[0], [1, 2, 3]]])
def test_reject_invalid_slots(tmp_path, ids):
    with pytest.raises(ValueError):
        read_static_maps(write_layout(tmp_path / "map.json", [ids]), ["dense", "moe"], 4, 2)


@pytest.mark.parametrize("tp, dp, pp", [(2, 1, 2), (1, 4, 1)])
def test_capture_layout_round_trip(tmp_path, tp, dp, pp):
    maps = [[1, 2, 3, 0], [3, 1, 0, 2]]
    ep = tp * dp
    parallel = SimpleNamespace(
        enable_eplb=True,
        eplb_config=SimpleNamespace(num_redundant_experts=0),
        data_parallel_size=dp,
        tensor_parallel_size=tp,
    )
    model_config = Mock(hf_text_config=SimpleNamespace(model_type="hy_v4_flash"))
    model_config.compute_hash.return_value = "target"

    def collective_rpc(read_worker):
        states = []
        for rank in (3, 1, 2, 0):
            stage, ep_rank = divmod(rank, ep)
            state = SimpleNamespace(
                model=SimpleNamespace(num_local_physical_experts=4 // ep),
                physical_to_logical_map=torch.tensor([maps[stage]] if pp > 1 else maps),
            )
            controller = SimpleNamespace(state=SimpleNamespace(model_states={"target": state}))
            runner = SimpleNamespace(eplb=controller, parallel_config=parallel, model_config=model_config)
            with (
                patch(
                    "vllm.distributed.get_ep_group", return_value=SimpleNamespace(rank_in_group=ep_rank, world_size=ep)
                ),
                patch(
                    "vllm.distributed.get_pp_group", return_value=SimpleNamespace(rank_in_group=stage, world_size=pp)
                ),
            ):
                states.append(read_worker(SimpleNamespace(model_runner=runner)))
        return states

    path = tmp_path / "map.json"
    path.write_text(json.dumps(capture_layout(SimpleNamespace(collective_rpc=collective_rpc))))
    inverse = read_static_maps(path, ["dense", "moe", "moe"], 4, ep)
    for layer, placement in enumerate(maps, start=1):
        assert [inverse[layer][logical] for logical in placement] == list(range(4))


def test_capture_rejects_missing_pipeline_stage():
    states = [{"rank": rank, "world_size": 4} for rank in (0, 1)]
    with pytest.raises(ValueError, match="Incomplete"):
        capture_layout(Mock(collective_rpc=Mock(return_value=states)))
