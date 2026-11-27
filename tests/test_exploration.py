import unittest

from bandit_lib.experiment.exploration import (
    DEFAULT_EXPLORATION_GRIDS,
    run_exploration_benchmark,
    run_exploration_scan,
)


class ExplorationTests(unittest.TestCase):
    def test_exploration_scan_returns_trials(self):
        trials = run_exploration_scan(
            agent="linucb",
            param_name="alpha",
            param_values=[0.1, 1.0],
            env="synthetic",
            n_steps=40,
            n_runs=2,
            verbose=False,
        )
        self.assertEqual(len(trials), 2)
        for t in trials:
            self.assertEqual(t.agent, "linucb")
            self.assertEqual(t.param, "alpha")
            self.assertIn("regret_cumulative_regret_mean", t.summary)

    def test_exploration_benchmark_best_by_agent(self):
        report = run_exploration_benchmark(
            agents=["linucb", "egreedy"],
            env="synthetic",
            n_steps=40,
            n_runs=2,
            verbose=False,
        )
        self.assertIn("linucb", report.best_by_agent)
        self.assertIn("egreedy", report.best_by_agent)
        self.assertEqual(
            report.best_by_agent["linucb"]["param"], DEFAULT_EXPLORATION_GRIDS["linucb"][0]
        )
        self.assertGreaterEqual(len(report.trials), 4)


if __name__ == "__main__":
    unittest.main()
