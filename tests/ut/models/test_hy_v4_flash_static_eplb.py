# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
import torch

from vllm_ascend.models.hy_v4_flash.static_eplb import read_static_maps, remap_checkpoint_experts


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
    path = write_layout(tmp_path/"map.json", [[[1, 2], [3, 0]], [[3, 1], [0, 2]]])
    maps = read_static_maps(path, ["dense", "moe", "dense", "moe"], 4, 2)
    weights = torch.arange(16).view(4, 2, 2)
    for layer, physical in ((1, [1, 2, 3, 0]), (3, [3, 1, 0, 2])):
        prefix = f"layers.{layer}.mlp.experts."
        parts = [(prefix + leaf, weights)] if packed else [
            (f"{prefix}{i}.{leaf}", value) for i, value in enumerate(weights)
        ]
        loaded = dict(remap_checkpoint_experts(parts, maps))
        assert all(torch.equal(loaded[f"{prefix}{slot}.{leaf}"], weights[logical]) for slot, logical in enumerate(physical))
        for logical, slot in enumerate(maps[layer]):
            assert physical[slot] == logical
    gate = ("layers.1.mlp.gate.e_score_correction_bias", weights)
    assert list(remap_checkpoint_experts([gate], maps))[0][1] is weights


@pytest.mark.parametrize("ids", [[[0, 1], [1, 3]], [[0, 1], [2, 4]], [[0], [1, 2, 3]]])
def test_reject_invalid_slots(tmp_path, ids):
    with pytest.raises(ValueError):
        read_static_maps(write_layout(tmp_path/"map.json", [ids]), ["dense", "moe"], 4, 2)
