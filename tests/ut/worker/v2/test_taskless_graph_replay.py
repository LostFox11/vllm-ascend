# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU lifecycle checks for graph replay, without importing a device runtime."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[4]


class Parent:
    def run_fullgraph(self, desc):
        self.calls.append("replay")
        if self.replay_error:
            raise RuntimeError("replay failed")
        return self.output


class Graph:
    def __init__(self, calls, tasks=(), providers=None):
        self.calls = calls
        self.tasks = tasks
        self.provider_sizes = providers or {}

    def resolve_tasks(self, source):
        self.calls.append(("resolve", source))
        return self.tasks

    def update(self, stream, tasks):
        assert tasks is self.tasks
        self.calls.append("update")


def load_manager():
    path = ROOT / "vllm_ascend/worker/v2/aclgraph_utils.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelAclGraphManager")
    cls.bases = [ast.Name(id="Parent", ctx=ast.Load())]
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_updatable_graph_replay"]
    namespace = {
        "Parent": Parent,
        "UpdatableGraph": Graph,
        "ContextSource": lambda metadata: metadata,
        "torch": SimpleNamespace(npu=SimpleNamespace(current_stream=lambda: "caller")),
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(path), "exec"), namespace)
    return namespace["ModelAclGraphManager"]


Manager = load_manager()


def manager(tasks=(), providers=None, replay_error=False):
    state = Manager()
    state.calls = []
    state.output = object()
    state.replay_error = replay_error
    state.graphs = {"desc": Graph(state.calls, tasks, providers)}
    state.update_stream = SimpleNamespace(wait_stream=lambda stream: state.calls.append(("wait", stream)))
    return state


def test_empty_graph_only_replays_and_preserves_parent_output():
    state = manager()
    # An empty graph must not even inspect the update stream.
    del state.update_stream
    assert state._updatable_graph_replay("desc", "metadata") is state.output
    assert state.calls == ["replay"]


@pytest.mark.parametrize("tasks,providers", [(["task"], {"provider": 1}), (["task"], {}), ([], {"provider": 1})])
def test_nonempty_update_contract_keeps_resolve_wait_replay_update_order(tasks, providers):
    state = manager(tasks, providers)
    assert state._updatable_graph_replay("desc", "metadata") is state.output
    assert state.calls == [("resolve", "metadata"), ("wait", "caller"), "replay", "update"]


@pytest.mark.parametrize("tasks", [[], ["task"]])
def test_parent_replay_errors_propagate_without_update(tasks):
    state = manager(tasks, replay_error=True)
    with pytest.raises(RuntimeError, match="replay failed"):
        state._updatable_graph_replay("desc", "metadata")
    assert "update" not in state.calls
