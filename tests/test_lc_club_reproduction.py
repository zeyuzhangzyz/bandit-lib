"""Compass budget semantics, held-out evaluation and paper driver commands."""

import json
from pathlib import Path

import pytest

from bandit_lib.experiment import campaign
from bandit_lib.experiment.compass import compass_search, tune_campaign
from bandit_lib.experiment.lc_club import _commands, reproduce_lc_club

CONFIG = Path(__file__).parents[1] / "configs/lc_club.yaml"


def test_compass_order_cache_and_convergence():
    def score(point):
        return {110: abs(point["coefficient"] - 0.0625)}

    trials = compass_search({"coefficient": 0.5}, score, 15)
    assert [t["params"]["coefficient"] for t in trials] == [
        0.5,
        1.0,
        0.25,
        0.125,
        0.0625,
        0.03125,
        0.088388,
        0.044194,
        0.074325,
        0.052556,
    ]
    assert compass_search({"coefficient": 0.5}, score, 5) == trials[:5]


def test_compass_polls_each_axis_and_respects_a_partial_budget():
    trials = compass_search({"a": 1, "b": 2}, lambda p: {110: 1}, 4)
    assert [list(t["params"].values()) for t in trials] == [[1, 2], [2, 2], [0.5, 2], [1, 4]]
    with pytest.raises(ValueError, match="finite"):
        compass_search({"a": 1}, lambda p: {110: float("nan")}, 2)


def test_tune_campaign_freezes_validation_winner_and_resumes(tmp_path):
    spec = campaign.load_spec(CONFIG)
    spec["steps"] = 60
    spec["curve_points"] = 5
    spec["agents"] = {k: spec["agents"][k] for k in ("lc_club_l", "lc_club_l_pw", "linucb_ind")}
    spec["compass"]["parameters"] = {"lc_club_l": ["coefficient"]}
    options = dict(budget=3, validation_seeds="110-111", test_seeds="210-211", output=tmp_path)
    test = tune_campaign(spec, **options)
    result = json.loads((test.parent / "selection.json").read_text())
    trials = result["trials"]["lc_club_l"]
    assert len(trials) == 3 and all(set(t["regrets"]) == {"110", "111"} for t in trials)
    best = min(trials, key=lambda trial: trial["mean"])["params"]
    assert result["selected"] == {"lc_club_l": best, "lc_club_l_pw": best}
    records = campaign.load_records(test)
    assert len(records) == 6 and {r["task"]["seed"] for r in records} == {210, 211}
    for record in records:
        if record["task"]["agent"] != "linucb_ind":
            assert record["task"]["agent_params"]["coefficient"] == best["coefficient"]
    assert spec["agents"]["lc_club_l"].get("coefficient") is None
    before = {p: p.stat().st_mtime_ns for p in test.parent.glob("*/tasks/*.json")}
    assert len(before) == 12
    tune_campaign(spec, **options)
    assert all(p.stat().st_mtime_ns == ts for p, ts in before.items())
    with pytest.raises(ValueError, match="Different tuning protocol"):
        tune_campaign(spec, **{**options, "budget": 4})


def test_tune_rejects_seed_leakage_before_execution(tmp_path):
    with pytest.raises(ValueError, match="disjoint"):
        tune_campaign(
            campaign.load_spec(CONFIG), validation_seeds=[1, 2], test_seeds=[2], output=tmp_path
        )
    assert not list(tmp_path.iterdir())


def test_paper_compass_keeps_quick_runs_out_of_full_tables(tmp_path):
    quick = list(_commands("compass", tmp_path, 2, False))
    full = list(_commands("compass", tmp_path, 2, True))
    assert [c[2] for c in full[1:5]] == ["run", "run", "test", "transfer"]
    assert [c[c.index("--arrival") + 1] for c in full[1:3]] == ["zipf_1", "zipf_0"]
    assert all("LC-CLUB-L-PW" in c[c.index("--methods") + 1].split(",") for c in full[1:3])
    assert all("--seeds" in c and "--rounds" in c for c in quick[1:5])
    assert all("--seeds" not in c and "--rounds" not in c for c in full)
    assert full[-1][1].endswith(".phase_path") and quick[-1][1].endswith(".render")


def test_paper_reference_and_fresh_runs_do_not_mix(tmp_path):
    ref = list(_commands("reference", tmp_path, 1, False))
    assert len(ref) == 2 and "--reference" in ref[-1]
    full = list(_commands("main", tmp_path, 1, True))
    assert full[1][0] == "campaigns/run_group.py" and "--plan" in full[1]
    assert all("--reference" not in cmd and "--smoke" not in cmd for cmd in full)
    assert "--extensions" in full[-1]
    with pytest.raises(ValueError, match="paper-dir"):
        reproduce_lc_club(tmp_path, output=tmp_path / "out")
    assert not (tmp_path / "out").exists()
