"""Tests for ARI/F1 cluster quality and the post-hoc significance script."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


def test_cluster_accuracy_is_a_supported_runtime_and_config_perspective():
    from bandit_docker_eval.config import VALID_PERSPECTIVES
    from bandit_docker_eval.runtime import ALL_PERSPECTIVES

    assert "cluster_accuracy" in ALL_PERSPECTIVES
    assert "cluster_accuracy" in VALID_PERSPECTIVES


def test_ari_f1_helpers_match_known_cases():
    from bandit_docker_eval.core.tracker import adjusted_rand_index, cluster_pairwise_f1

    t = np.array([0, 0, 1, 1, 2, 2])
    assert adjusted_rand_index(t, t) == pytest.approx(1.0)
    assert cluster_pairwise_f1(t, t) == pytest.approx(1.0)
    assert adjusted_rand_index(t, np.arange(6)) == pytest.approx(0.0, abs=1e-9)


def test_ari_matches_sklearn_if_available():
    sk = pytest.importorskip("sklearn.metrics")
    from bandit_docker_eval.core.tracker import adjusted_rand_index

    rng = np.random.default_rng(2)
    a, b = rng.integers(0, 3, 30), rng.integers(0, 3, 30)
    assert adjusted_rand_index(a, b) == pytest.approx(sk.adjusted_rand_score(a, b), abs=1e-9)


def test_cluster_accuracy_tracker_records_ari_f1():
    from bandit_docker_eval.core.tracker import ClusterAccuracyTracker

    true = np.array([0, 0, 1, 1])

    class _Agent:
        def get_cluster_labels(self):
            return np.array([0, 0, 1, 1])  # perfect

    tr = ClusterAccuracyTracker(true_labels=true, agent=_Agent(), eval_interval=1)

    class _Res:
        info = {}

    tr.on_step(1, None, 0, _Res())
    out = tr.get_results()
    assert out["final_ari"] == pytest.approx(1.0)
    assert out["final_f1"] == pytest.approx(1.0)


def test_significance_script_runs_on_synthetic_report(tmp_path):
    # Build a tiny report with per-seed _samples and run the standalone script.
    report = {
        "results": {
            "good": {"_samples": {"cumulative_regret": [100, 102, 99, 101, 100]}},
            "bad": {"_samples": {"cumulative_regret": [160, 158, 162, 159, 161]}},
        }
    }
    import json

    rp = tmp_path / "report.json"
    rp.write_text(json.dumps(report), encoding="utf-8")

    script = Path(__file__).resolve().parents[1] / "scripts" / "analyze_significance.py"
    spec = importlib.util.spec_from_file_location("_analyze_sig", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    samples = {k: v["_samples"]["cumulative_regret"] for k, v in report["results"].items()}
    sig = mod.pairwise_significance(samples, lower_is_better=True)
    assert sig["available"]
    assert sig["ranking"][0] == "good"
    assert sig["pairs"][0]["better"] == "good"


def test_significance_pairwise_unpaired_unequal_samples_without_scipy_reports_no_test():
    # Arrange: load the script fresh and force the no-scipy fallback path,
    # then give it two agents with different sample counts (e.g. one had a
    # run fail partway through), so neither the paired nor the unpaired
    # fallback test is eligible to run for that pair.
    script = Path(__file__).resolve().parents[1] / "scripts" / "analyze_significance.py"
    spec = importlib.util.spec_from_file_location("_analyze_sig_no_scipy", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._stats = None
    samples = {"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0]}

    # Act
    sig = mod.pairwise_significance(samples, lower_is_better=True)

    # Assert: the pair must not claim a test ran when none did — regression
    # test for a bug where the pair silently inherited the top-level
    # "paired_sign_test" label despite p_value being NaN.
    pair = sig["pairs"][0]
    assert pair["test"] is None
    assert not np.isfinite(pair["p_value"])
    assert not pair["significant"]
    assert "unequal" in sig["note"]
