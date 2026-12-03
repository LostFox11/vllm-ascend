# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Export a zero-redundancy HY4 layout (TP * DP = EP).

After a representative workload completes on an offline vLLM instance, call
`layout = capture_layout(llm)` and write `json.dumps(layout)` to the file
configured as `additional_config.eplb_config.expert_map_path` on the next
launch. Disable dynamic EPLB on that launch and retain the EP geometry.
For separate DP engines, drain all engines, call
`engine.collective_rpc(get_worker_placement)` on each via its trusted driver,
and save each returned record as placement-{rank}.json in a fresh directory.
Import get_worker_placement from vllm_ascend.models.hy_v4_flash.static_eplb.
The command-line entry point combines the files and checks rank agreement.
"""

import argparse
import json
from pathlib import Path


def capture_layout(llm):
    """Collect the current target placement in one worker RPC on a drained engine."""
    from vllm_ascend.models.hy_v4_flash.static_eplb import get_worker_placement

    states = llm.collective_rpc(get_worker_placement)
    snapshots = {state["rank"]: state for state in states}
    if len(snapshots) != len(states):
        raise ValueError("Incomplete or duplicate worker placements")
    return _build_layout(snapshots)


def export_layout(directory: Path) -> dict:
    snapshots = {}
    for path in directory.glob("placement-*.json"):
        rank = int(path.stem.removeprefix("placement-"))
        state = json.loads(path.read_text(encoding="utf-8"))
        if state["rank"] != rank or rank in snapshots:
            raise ValueError(f"Inconsistent rank in {path}")
        snapshots[rank] = state
    return _build_layout(snapshots)


def _build_layout(snapshots):
    if any(s.get("world_size", len(snapshots)) != len(snapshots) for s in snapshots.values()):
        raise ValueError("Incomplete worker placements")
    if not snapshots or sorted(snapshots) != list(range(len(snapshots))):
        raise ValueError("Expected a contiguous set of placement snapshots starting at rank 0")
    local = snapshots[0]["local"]
    experts = next((len(row) for state in snapshots.values() for row in state["physical_to_logical"]), 0)
    if local <= 0 or not experts or experts % local:
        raise ValueError("Invalid physical expert count in the snapshot")
    ep_size = experts // local
    if len(snapshots) % ep_size:
        raise ValueError("Incomplete EP group in the snapshot")
    layers = []
    for first in range(0, len(snapshots), ep_size):
        rows = snapshots[first]["physical_to_logical"]
        for rank in range(first, first + ep_size):
            if snapshots[rank]["local"] != local or snapshots[rank]["physical_to_logical"] != rows:
                raise ValueError(f"Inconsistent placement within EP group starting at rank {first}")
        for row in rows:
            if any(type(x) is not int for x in row) or sorted(row) != list(range(experts)):
                raise ValueError("HY4 static placement requires one slot per logical expert")
            devices = [
                {"device_id": rank, "device_expert": row[rank * local : (rank + 1) * local]} for rank in range(ep_size)
            ]
            layers.append({"layer_id": len(layers), "device_count": ep_size, "device_list": devices})
    return {"moe_layer_count": len(layers), "layer_list": layers}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    layout = export_layout(args.snapshot_directory)
    args.output.write_text(json.dumps(layout), encoding="utf-8")
