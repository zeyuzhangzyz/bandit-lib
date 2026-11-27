"""Config-file campaigns: expansion, resumable runs, shards and reports."""

import json
import sys

import pytest

from bandit_lib.experiment.campaign import (
    apply_overrides,
    expand,
    load_records,
    parse_seeds,
    report_campaign,
    run_campaign,
    select_shard,
    summarise,
)


def _spec(**changes):
    spec = {
        "name": "unit",
        "steps": 60,
        "seeds": [0, 1],
        "curve_points": 6,
        "metrics": ["regret", "reward"],
        "env": {
            "name": "clustering",
            "n_arms": 5,
            "dim": 3,
            "params": {"n_users": 6, "n_clusters": 2},
        },
        "agents": {"linucb": {}, "club": {}},
        "sweep": {"env.params.arrival": ["uniform", "zipf"]},
    }
    spec.update(changes)
    return spec


def _quiet(_message):
    return None


def test_parse_seeds_forms():
    assert parse_seeds(3) == [0, 1, 2]
    assert parse_seeds("10-12") == [10, 11, 12]
    assert parse_seeds("1,4,7-8") == [1, 4, 7, 8]
    assert parse_seeds([5, 2]) == [5, 2]


def test_expand_grid_labels_and_agent_sweep():
    spec = _spec(sweep={
        "env.params.arrival": ["uniform", "zipf"],
        "agents.club.alpha_cluster": [1.0, 1.75],
    })
    tasks = expand(spec)
    assert len(tasks) == 2 * (1 + 2) * 2
    assert {t.setting for t in tasks} == {"arrival=uniform", "arrival=zipf"}
    assert {t.agent for t in tasks} == {
        "linucb", "club[alpha_cluster=1]", "club[alpha_cluster=1.75]"
    }
    club = [t for t in tasks if t.agent.startswith("club")]
    assert {t.agent_params["alpha_cluster"] for t in club} == {1.0, 1.75}
    assert all(t.env["params"]["n_users"] == 6 for t in tasks)


def test_agent_alias_and_errors():
    tasks = expand(_spec(agents={"small": {"agent": "club", "alpha": 0.25}}, sweep={}))
    assert {t.agent_name for t in tasks} == {"club"}
    assert {t.agent for t in tasks} == {"small"}
    with pytest.raises(ValueError, match="known label"):
        expand(_spec(sweep={"agents.nope.alpha": [1]}))
    with pytest.raises(ValueError, match="unknown campaign keys"):
        expand(_spec(stepz=5))


def test_task_id_ignores_labels_but_not_parameters():
    a = expand(_spec(agents={"linucb": {}}, sweep={}))[0]
    b = expand(_spec(agents={"renamed": {"agent": "linucb"}}, sweep={}))[0]
    c = expand(_spec(agents={"linucb": {"alpha": 2.0}}, sweep={}))[0]
    assert a.task_id == b.task_id
    assert a.task_id != c.task_id


def test_overrides_parse_yaml_and_sweeps():
    spec = apply_overrides(
        _spec(), ["env.params.n_users=10", "seeds=0-3", "sweep.agents.club.alpha=[0.5, 1]"]
    )
    assert spec["env"]["params"]["n_users"] == 10
    assert parse_seeds(spec["seeds"]) == [0, 1, 2, 3]
    assert spec["sweep"]["agents.club.alpha"] == [0.5, 1]


def test_shards_partition_the_tasks():
    tasks = expand(_spec(seeds="0-6"))
    ids = [t.task_id for t in tasks]
    parts = [select_shard(tasks, f"{i}/3") for i in (1, 2, 3)]
    joined = [t.task_id for part in parts for t in part]
    assert sorted(joined) == sorted(ids)


def test_run_resume_and_parallel_equivalence(tmp_path):
    spec = _spec()
    first = run_campaign(spec, tmp_path / "serial", log=_quiet)
    assert first.done == first.total == 8
    messages = []
    again = run_campaign(spec, tmp_path / "serial", log=messages.append)
    assert again.done == 8
    assert any("to run 0" in m for m in messages)

    run_campaign(spec, tmp_path / "parallel", jobs=2, log=_quiet)
    serial = {r["task"]["task_id"]: r for r in load_records(tmp_path / "serial" / "unit")}
    parallel = {r["task"]["task_id"]: r for r in load_records(tmp_path / "parallel" / "unit")}
    assert serial.keys() == parallel.keys()
    for task_id, record in serial.items():
        assert record["final"]["regret"] == parallel[task_id]["final"]["regret"]
        assert record["curves"] == parallel[task_id]["curves"]
    some = next(iter(serial.values()))
    assert some["curves"]["rounds"][-1] == 60
    assert len(some["curves"]["regret.cumulative_regret"]) == len(some["curves"]["rounds"])
    assert some["schema"] == "bandit-campaign-task/v1"


def test_misspelled_parameters_are_rejected():
    with pytest.raises(ValueError, match="no parameter"):
        expand(_spec(agents={"linucb": {"alpah": 2.0}}))
    with pytest.raises(ValueError, match="no parameter"):
        expand(_spec(sweep={"agents.club.alpha_clsuter": [1.0]}))
    with pytest.raises(ValueError, match="environment 'clustering' has no parameter"):
        expand(_spec(sweep={"env.params.arival": ["zipf"]}))
    with pytest.raises(ValueError, match="unknown agent"):
        expand(_spec(agents={"x": {"agent": "no_such_agent"}}))


def test_failed_tasks_are_kept_apart_and_retried(tmp_path):
    # A parameter value the agent rejects at construction time.
    spec = _spec(agents={"broken": {"agent": "egreedy", "epsilon": "not-a-number"}},
                 sweep={}, seeds=[0])
    state = run_campaign(spec, tmp_path, log=_quiet)
    assert state.done == 0 and len(state.pending) == 1
    assert list((tmp_path / "unit" / "tasks").glob("*.failed.json"))
    assert load_records(tmp_path / "unit") == []


def test_report_uses_only_the_last_specification(tmp_path, capsys):
    run_campaign(_spec(steps=40), tmp_path, log=_quiet)
    run_campaign(_spec(steps=60), tmp_path, log=_quiet)
    summary = report_campaign(tmp_path / "unit", baseline="linucb", log=print)
    out = capsys.readouterr().out
    assert "8 record(s) from earlier specifications were not included" in out
    assert summary["settings"] == ["arrival=uniform", "arrival=zipf"]
    assert summary["agents"] == ["linucb", "club"]
    cell = summary["cells"][("arrival=zipf", "club")]
    assert cell["n"] == 2 and cell["paired_n"] == 2
    assert "change_pct" not in summary["cells"][("arrival=zipf", "linucb")]


def test_summarise_rejects_duplicate_seeds():
    record = {"task": {"setting": "s", "agent": "a", "seed": 0},
              "final": {"regret": {"cumulative_regret": 1.0}}}
    with pytest.raises(ValueError, match="two records"):
        summarise([record, record])


def test_cli_campaign_dry_run_and_report(tmp_path, monkeypatch, capsys):
    from bandit_lib import cli

    config = tmp_path / "exp.json"
    config.write_text(json.dumps(_spec()), encoding="utf-8")
    out = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["bandit-lib", "run", str(config), "-o", str(out),
                                      "--dry-run"])
    cli.main()
    assert "= 8 task(s)" in capsys.readouterr().out
    assert not (out / "unit").exists()

    monkeypatch.setattr(sys, "argv", ["bandit-lib", "run", str(config), "-o", str(out),
                                      "--set", "seeds=[0]"])
    cli.main()
    monkeypatch.setattr(sys, "argv", ["bandit-lib", "report", str(out / "unit"),
                                      "--csv", str(tmp_path / "t.csv")])
    cli.main()
    assert "| linucb |" in capsys.readouterr().out
    assert (tmp_path / "t.csv").read_text().startswith("setting,agent,n,mean,se")


def test_cli_rejects_campaign_flags_without_a_file(monkeypatch, capsys):
    from bandit_lib import cli

    monkeypatch.setattr(sys, "argv", ["bandit-lib", "run", "--dry-run"])
    with pytest.raises(SystemExit):
        cli.main()
    assert "need a campaign file" in capsys.readouterr().err
