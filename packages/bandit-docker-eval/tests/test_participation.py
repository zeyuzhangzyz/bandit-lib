"""Tests for participation models and the registry."""

import unittest

import numpy as np

from bandit_docker_eval.envs.participation import (
    PARTICIPATION_REGISTRY,
    BernoulliDistribution,
    BernoulliUniform,
    EmpiricalFrequency,
    ParticipationModel,
    ScriptedArrival,
    create_participation,
    get_participation,
    register_participation,
    unregister_participation,
)


class BernoulliUniformTests(unittest.TestCase):
    def test_returns_subset_of_users(self):
        m = BernoulliUniform(n_users=20, p=0.5, seed=0)
        ids = m.next_round()
        self.assertTrue(all(0 <= u < 20 for u in ids))
        self.assertEqual(len(ids), len(set(ids)))

    def test_p_zero_yields_empty_round(self):
        m = BernoulliUniform(n_users=20, p=0.0, seed=0)
        for _ in range(5):
            self.assertEqual(m.next_round(), [])

    def test_p_one_returns_all_users(self):
        m = BernoulliUniform(n_users=10, p=1.0, seed=1)
        self.assertEqual(m.next_round(), list(range(10)))

    def test_invalid_p_raises(self):
        with self.assertRaises(ValueError):
            BernoulliUniform(n_users=10, p=1.5)
        with self.assertRaises(ValueError):
            BernoulliUniform(n_users=10, p=-0.1)

    def test_seed_reproducibility(self):
        a = BernoulliUniform(n_users=50, p=0.3, seed=42)
        b = BernoulliUniform(n_users=50, p=0.3, seed=42)
        for _ in range(20):
            self.assertEqual(a.next_round(), b.next_round())


class BernoulliDistributionTests(unittest.TestCase):
    def test_beta_distribution_in_unit_interval(self):
        m = BernoulliDistribution(
            n_users=200, distribution="beta", params={"alpha": 2.0, "beta": 5.0}, seed=0
        )
        probs = m.get_probabilities()
        self.assertTrue(np.all(probs >= 0.0))
        self.assertTrue(np.all(probs <= 1.0))
        self.assertEqual(probs.shape[0], 200)

    def test_uniform_distribution_respects_bounds(self):
        m = BernoulliDistribution(
            n_users=500,
            distribution="uniform",
            params={"low": 0.2, "high": 0.4},
            seed=0,
        )
        probs = m.get_probabilities()
        self.assertGreaterEqual(probs.min(), 0.2)
        self.assertLessEqual(probs.max(), 0.4)

    def test_logit_normal_in_unit_interval(self):
        m = BernoulliDistribution(
            n_users=200,
            distribution="logit_normal",
            params={"mu": 0.0, "sigma": 1.0},
            seed=0,
        )
        probs = m.get_probabilities()
        self.assertTrue(np.all(probs > 0.0))
        self.assertTrue(np.all(probs < 1.0))

    def test_unknown_distribution_raises(self):
        with self.assertRaises(ValueError):
            BernoulliDistribution(n_users=10, distribution="laplace_or_something")

    def test_average_participants_matches_expectation(self):
        # Beta(2, 5) has mean 2/7 ≈ 0.2857, so over many rounds expected
        # participation per round ≈ n * 0.2857.
        n = 500
        m = BernoulliDistribution(
            n_users=n, distribution="beta", params={"alpha": 2.0, "beta": 5.0}, seed=7
        )
        rounds = [m.next_round() for _ in range(200)]
        observed = np.mean([len(r) for r in rounds])
        expected = n * (2.0 / 7.0)
        # Loose check — sample variance.
        self.assertLess(abs(observed - expected) / expected, 0.05)


class EmpiricalFrequencyTests(unittest.TestCase):
    def test_uniform_counts_yield_uniform_probs(self):
        m = EmpiricalFrequency(n_users=10, counts=[5] * 10, n_rounds=50, seed=0)
        probs = m.get_probabilities()
        self.assertEqual(probs.shape[0], 10)
        self.assertTrue(np.allclose(probs, probs[0]))

    def test_skewed_counts_produce_skewed_probs(self):
        counts = [100, 100, 1, 1, 1]
        m = EmpiricalFrequency(n_users=5, counts=counts, n_rounds=200, seed=0)
        probs = m.get_probabilities()
        self.assertGreater(probs[0], probs[2])
        self.assertGreater(probs[1], probs[3])

    def test_floor_lifts_low_probability_users(self):
        counts = [100, 0, 0, 0]
        m = EmpiricalFrequency(
            n_users=4, counts=counts, n_rounds=100, floor=0.1, seed=0
        )
        probs = m.get_probabilities()
        self.assertGreaterEqual(probs.min(), 0.1)

    def test_cap_clips_high_probability_users(self):
        counts = [10000, 1, 1]
        m = EmpiricalFrequency(n_users=3, counts=counts, n_rounds=10, cap=0.7, seed=0)
        probs = m.get_probabilities()
        self.assertLessEqual(probs.max(), 0.7)

    def test_temperature_changes_sharpness(self):
        counts = [10, 5, 1]
        sharp = EmpiricalFrequency(
            n_users=3, counts=counts, n_rounds=100, temperature=0.5, seed=0
        ).get_probabilities()
        flat = EmpiricalFrequency(
            n_users=3, counts=counts, n_rounds=100, temperature=2.0, seed=0
        ).get_probabilities()
        # Lower temperature should yield a more peaked distribution
        # (largest user gets a larger share of the total).
        self.assertGreater(sharp[0] / sharp.sum(), flat[0] / flat.sum())

    def test_invalid_counts_length_raises(self):
        with self.assertRaises(ValueError):
            EmpiricalFrequency(n_users=4, counts=[1, 2, 3])

    def test_invalid_temperature_raises(self):
        with self.assertRaises(ValueError):
            EmpiricalFrequency(n_users=3, counts=[1, 1, 1], temperature=0)


class RegistryTests(unittest.TestCase):
    def test_builtins_present(self):
        for name in ("bernoulli_uniform", "bernoulli_distribution", "empirical_frequency"):
            self.assertIn(name, PARTICIPATION_REGISTRY)

    def test_register_and_lookup_via_decorator(self):
        @register_participation("custom_alternating")
        class _Alt(ParticipationModel):
            def __init__(self, n_users, seed=None):
                super().__init__(n_users=n_users, seed=seed)
                self._toggle = False

            def next_round(self):
                self._toggle = not self._toggle
                return list(range(self.n_users)) if self._toggle else []

        try:
            self.assertIs(get_participation("custom_alternating"), _Alt)
            m = create_participation("custom_alternating", n_users=4)
            self.assertEqual(m.next_round(), [0, 1, 2, 3])
            self.assertEqual(m.next_round(), [])
        finally:
            unregister_participation("custom_alternating")

    def test_unknown_name_raises(self):
        with self.assertRaises(KeyError):
            get_participation("definitely_not_registered_xyz")


class ScriptedArrivalTests(unittest.TestCase):
    def test_pop_returns_pushed_user(self):
        s = ScriptedArrival(n_users=10)
        s.push(3)
        s.push(7)
        self.assertEqual(s.next_user(), 3)
        self.assertEqual(s.next_user(), 7)

    def test_empty_queue_raises(self):
        s = ScriptedArrival(n_users=10)
        with self.assertRaises(RuntimeError):
            s.next_user()

    def test_reset_clears_queue(self):
        s = ScriptedArrival(n_users=10)
        s.push(1)
        s.reset()
        with self.assertRaises(RuntimeError):
            s.next_user()


if __name__ == "__main__":
    unittest.main()
