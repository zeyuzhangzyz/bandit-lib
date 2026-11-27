"""User plugins: agents, environments and metrics registered from outside the library."""

from pathlib import Path

import pytest

from bandit_lib.experiment import campaign
from bandit_lib.experiment.plugins import load_plugins, resolve_plugin
from bandit_lib.experiment.registry import Registry, unregister_agent, unregister_tracker

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "plugin" / "my_methods.py"

PLUGIN = """
import numpy as np
from bandit_lib import BaseBanditAgent, BaseTracker, register_agent, register_tracker

@register_agent("{agent}")
class First(BaseBanditAgent):
    def __init__(self, n_arms, dim, offset=0):
        super().__init__(n_arms, dim)
        self.offset = offset
    def reset(self):
        pass
    def select_arm(self, ctx):
        return self.offset % len(ctx.features)
    def update(self, ctx, action, reward):
        pass

@register_tracker("{tracker}")
class Count(BaseTracker):
    name = "{tracker}"
    def __init__(self, n_steps):
        self.n_steps = n_steps
        self.reset()
    def reset(self):
        self.k = 0
    def on_step(self, step, ctx, action, result):
        self.k += 1
    def get_results(self):
        return {{"seen": self.k, "planned": self.n_steps}}
"""


def _spec(plugin, agent, tracker, metrics=None):
    return {
        "name": "p",
        "plugins": [str(plugin)],
        "steps": 50,
        "seeds": 1,
        "metrics": metrics or ["regret", tracker],
        "env": {
            "name": "clustering",
            "n_arms": 5,
            "dim": 3,
            "params": {"n_users": 4, "n_clusters": 2},
        },
        "agents": {agent: {"offset": 1}},
    }


@pytest.fixture
def plugin(tmp_path, request):
    agent, tracker = f"first_{request.node.name}"[:40], f"count_{request.node.name}"[:40]
    path = tmp_path / "plug.py"
    path.write_text(PLUGIN.format(agent=agent, tracker=tracker))
    yield path, agent, tracker
    unregister_agent(agent)
    unregister_tracker(tracker)


def test_example_plugin_registers_all_three():
    load_plugins([str(EXAMPLE)])
    assert "ridge_egreedy" in Registry.list_agents()
    assert "two_clusters" in Registry.list_envs()
    assert "best_arm_rate" in Registry.list_trackers()


def test_campaign_runs_plugin_agent_and_metric(plugin, tmp_path):
    path, agent, tracker = plugin
    state = campaign.run_campaign(_spec(path, agent, tracker), tmp_path / "out", log=lambda _: None)
    assert state.done == state.total == 1
    record = campaign.load_records(tmp_path / "out" / "p")[0]
    assert record["final"][tracker] == {"seen": 50.0, "planned": 50.0}


def test_task_id_follows_plugin_code_not_path(plugin, tmp_path):
    path, agent, tracker = plugin
    first = campaign.expand(_spec(path, agent, tracker))[0]
    moved = tmp_path / "elsewhere"
    moved.mkdir()
    (moved / "plug.py").write_text(path.read_text())
    same = campaign.expand(_spec(moved / "plug.py", agent, tracker))[0]
    assert same.task_id == first.task_id
    path.write_text(path.read_text() + "\n# edited\n")
    from bandit_lib.experiment import plugins as plugins_module

    plugins_module._LOADED.pop(str(path.resolve()), None)
    edited = campaign.expand(_spec(path.resolve(), agent, tracker))[0]
    assert edited.task_id != first.task_id


def test_worker_refuses_changed_plugin(plugin):
    path, agent, tracker = plugin
    data = campaign.expand(_spec(path.resolve(), agent, tracker))[0].to_dict()
    data["plugins"][0]["sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="plugin changed"):
        campaign.run_task(data)


def test_unknown_metric_is_rejected(plugin):
    path, agent, tracker = plugin
    with pytest.raises(ValueError, match="unknown metric"):
        campaign.expand(_spec(path, agent, tracker, metrics=["regret", "no_such_metric"]))


def test_no_plugins_keeps_task_ids():
    spec = {
        "name": "q",
        "steps": 10,
        "seeds": 1,
        "env": {"name": "synthetic"},
        "agents": {"linucb": {}},
    }
    task = campaign.expand(spec)[0]
    assert "plugins" not in task.computation


def test_relative_plugin_is_found_next_to_campaign(tmp_path, monkeypatch):
    (tmp_path / "conf").mkdir()
    (tmp_path / "conf" / "m.py").write_text("X = 1\n")
    monkeypatch.chdir(tmp_path)
    assert resolve_plugin("m.py", [tmp_path / "conf"]) == str(
        (tmp_path / "conf" / "m.py").resolve()
    )
    with pytest.raises(FileNotFoundError):
        resolve_plugin("missing.py", [tmp_path / "conf"])
