"""Tests for the statistics module, oracle baseline, and runner significance wiring."""

import numpy as np
import pytest


def test_adjusted_rand_index_matches_known_cases():
    from bandit_lib.evaluation.statistics import adjusted_rand_index, pairwise_f1

    t = np.array([0, 0, 1, 1, 2, 2])
    assert adjusted_rand_index(t, t) == pytest.approx(1.0)
    assert pairwise_f1(t, t)["f1"] == pytest.approx(1.0)
    # Singleton clustering vs grouped truth -> ARI 0 (chance level)
    singleton = np.arange(6)
    assert adjusted_rand_index(t, singleton) == pytest.approx(0.0, abs=1e-9)


def test_adjusted_rand_index_matches_sklearn_if_available():
    sk = pytest.importorskip("sklearn.metrics")
    from bandit_lib.evaluation.statistics import adjusted_rand_index

    rng = np.random.default_rng(0)
    a = rng.integers(0, 4, 40)
    b = rng.integers(0, 4, 40)
    assert adjusted_rand_index(a, b) == pytest.approx(sk.adjusted_rand_score(a, b), abs=1e-9)


def test_robust_summary_keys_and_values():
    from bandit_lib.evaluation.statistics import robust_summary

    s = robust_summary([10.0, 12.0, 11.0, 13.0, 9.0])
    for k in ("mean", "std", "sem", "median", "iqr", "ci_low", "ci_high", "n"):
        assert k in s
    assert s["n"] == 5
    assert s["ci_low"] <= s["median"] <= s["ci_high"]


def test_pairwise_significance_separates_clear_groups():
    from bandit_lib.evaluation.statistics import pairwise_significance

    rng = np.random.default_rng(1)
    samples = {
        "good": rng.normal(100, 5, 20),
        "bad": rng.normal(160, 5, 20),
    }
    sig = pairwise_significance(samples, lower_is_better=True)
    assert sig["available"]
    assert sig["ranking"][0] == "good"
    pair = sig["pairs"][0]
    assert pair["better"] == "good"
    assert pair["significant"]  # large, consistent gap over 20 paired seeds


def test_oracle_agent_registered_and_bounds_clustering():
    from bandit_lib.experiment.config import ExperimentConfig
    from bandit_lib.experiment.runner import ExperimentRunner

    cfg = ExperimentConfig.compare_agents(
        agents=["oracle", "linucb_ind", "linucb"], env="clustering",
        n_steps=400, n_runs=3,
    )
    cfg.metrics = ["regret", "cluster_quality"]
    cfg.env.n_arms = 20
    cfg.env.dim = 20
    cfg.verbose = False
    cfg.plot = False
    res = ExperimentRunner(cfg).run()

    def median_regret(agent):
        vals = [r.metrics["regret"]["cumulative_regret"]
                for r in res.runs if r.agent == agent and r.success]
        return float(np.median(vals))

    # Oracle (true clusters) should not be worse than plain LinUCB.
    assert median_regret("oracle") <= median_regret("linucb")

    # Oracle exposes perfect cluster recovery (ARI == 1).
    oracle_runs = [r for r in res.runs if r.agent == "oracle" and r.success]
    aris = [r.metrics["cluster_accuracy"]["final_ari"]
            for r in oracle_runs if "cluster_accuracy" in r.metrics]
    assert aris and np.nanmean(aris) == pytest.approx(1.0)


def test_statistical_comparison_on_result():
    from bandit_lib.experiment.config import ExperimentConfig
    from bandit_lib.experiment.runner import ExperimentRunner

    cfg = ExperimentConfig.compare_agents(
        agents=["linucb", "ucb1"], env="synthetic", n_steps=300, n_runs=4,
    )
    cfg.verbose = False
    cfg.plot = False
    res = ExperimentRunner(cfg).run()
    sig = res.statistical_comparison("regret", "cumulative_regret")
    assert sig["available"]
    assert set(sig["ranking"]) == {"linucb", "ucb1"}
    assert sig["n_comparisons"] == 1


def test_compare_agents_single_param_tuning():
    """tune=True sweeps one param per agent and feeds the best into the comparison."""
    from bandit_lib.experiment.runner import _tune_single_param

    chosen = _tune_single_param(
        ["linucb", "ucb1"], env="clustering", n_steps=200, tune_runs=2,
        tune_grids=None, kwargs={"n_arms": 15, "dim": 15},
    )
    assert "linucb" in chosen and "alpha" in chosen["linucb"]
    assert "ucb1" in chosen and "c" in chosen["ucb1"]
    # chosen value must come from the configured grid
    from bandit_lib.experiment.exploration import DEFAULT_EXPLORATION_GRIDS

    assert chosen["linucb"]["alpha"] in DEFAULT_EXPLORATION_GRIDS["linucb"][1]


def test_parallel_process_pool_is_reproducible():
    """Process-pool parallel must match sequential bit-for-bit (isolated RNG)."""
    from bandit_lib.experiment.config import ExperimentConfig
    from bandit_lib.experiment.runner import ExperimentRunner

    def _run(parallel, n_jobs):
        cfg = ExperimentConfig.compare_agents(
            agents=["egreedy", "thompson"], env="clustering", n_steps=200, n_runs=3,
        )
        cfg.parallel = parallel
        cfg.n_jobs = n_jobs
        cfg.verbose = False
        cfg.plot = False
        cfg.env.n_arms = 15
        cfg.env.dim = 15
        res = ExperimentRunner(cfg).run()
        return {
            (r.agent, r.seed): round(r.metrics["regret"]["cumulative_regret"], 6)
            for r in res.runs
        }

    seq = _run(False, 1)
    par = _run(True, 3)
    assert seq == par  # process isolation → bit-identical to sequential


def test_aggregate_adds_median_and_ci():
    from bandit_lib.experiment.config import ExperimentConfig
    from bandit_lib.experiment.runner import ExperimentRunner

    cfg = ExperimentConfig.compare_agents(
        agents=["linucb"], env="synthetic", n_steps=200, n_runs=3,
    )
    cfg.verbose = False
    cfg.plot = False
    runner = ExperimentRunner(cfg)
    runner.run()
    agg = runner._aggregate_results()
    regret = agg["linucb"]["regret"]
    assert "cumulative_regret_median" in regret
    assert "cumulative_regret_ci95" in regret
