"""Smoke tests for the per-time-slot user-participation models.

Covers the three built-ins (``bernoulli_uniform``, ``bernoulli_distribution``,
``empirical_frequency``) plus the registry/factory and a custom subclass to
make sure third-party participation models plug in cleanly.
"""

from __future__ import annotations

import unittest

import numpy as np

from bandit_lib.core.types import ArmContext, TaskSet
from bandit_lib.envs.participation import (
    AllTasks,
    BernoulliDistribution,
    BernoulliUniform,
    EmpiricalFrequency,
    ParticipationModel,
    ScriptedTaskSets,
    SequentialTasks,
    TaskSetSchedule,
    create_participation,
    create_task_schedule,
    get_participation,
    list_participation,
    register_participation,
    register_task_schedule,
    unregister_participation,
    unregister_task_schedule,
)


class BernoulliUniformTests(unittest.TestCase):
    def test_p_zero_means_no_users(self):
        m = BernoulliUniform(n_users=20, p=0.0, seed=0)
        for _ in range(50):
            self.assertEqual(m.next_round(), [])

    def test_p_one_means_everyone(self):
        m = BernoulliUniform(n_users=8, p=1.0, seed=0)
        users = m.next_round()
        self.assertEqual(users, list(range(8)))

    def test_p_value_is_reflected_in_get_probabilities(self):
        m = BernoulliUniform(n_users=5, p=0.3, seed=0)
        np.testing.assert_allclose(m.get_probabilities(), 0.3 * np.ones(5))

    def test_invalid_p_raises(self):
        with self.assertRaises(ValueError):
            BernoulliUniform(n_users=5, p=1.5)
        with self.assertRaises(ValueError):
            BernoulliUniform(n_users=5, p=-0.1)

    def test_seed_is_deterministic(self):
        a = BernoulliUniform(n_users=10, p=0.3, seed=123)
        b = BernoulliUniform(n_users=10, p=0.3, seed=123)
        for _ in range(20):
            self.assertEqual(a.next_round(), b.next_round())


class BernoulliDistributionTests(unittest.TestCase):
    def test_beta_distribution_yields_per_user_probs_in_unit_interval(self):
        m = BernoulliDistribution(
            n_users=64,
            distribution="beta",
            params={"alpha": 2.0, "beta": 5.0},
            seed=0,
        )
        probs = m.get_probabilities()
        self.assertEqual(probs.shape, (64,))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

    def test_uniform_bounds_validated(self):
        with self.assertRaises(ValueError):
            BernoulliDistribution(
                n_users=4,
                distribution="uniform",
                params={"low": 0.6, "high": 0.4},
            )

    def test_unknown_distribution_raises(self):
        with self.assertRaises(ValueError):
            BernoulliDistribution(n_users=4, distribution="cauchy")

    def test_logit_normal_runs(self):
        m = BernoulliDistribution(
            n_users=16,
            distribution="logit_normal",
            params={"mu": 0.0, "sigma": 1.0},
            seed=0,
        )
        probs = m.get_probabilities()
        self.assertTrue(np.all((probs > 0.0) & (probs < 1.0)))


class EmpiricalFrequencyTests(unittest.TestCase):
    def test_heavy_users_have_higher_probability(self):
        m = EmpiricalFrequency(
            n_users=4,
            counts=[100, 50, 10, 1],
            n_rounds=200,
            seed=0,
        )
        probs = m.get_probabilities()
        self.assertGreater(probs[0], probs[3])

    def test_count_length_must_match(self):
        with self.assertRaises(ValueError):
            EmpiricalFrequency(n_users=4, counts=[1, 2, 3])

    def test_zero_total_falls_back_to_uniform(self):
        m = EmpiricalFrequency(n_users=5, counts=[0, 0, 0, 0, 0])
        np.testing.assert_allclose(m.get_probabilities(), 0.2 * np.ones(5))

    def test_floor_and_cap_enforced(self):
        m = EmpiricalFrequency(
            n_users=3,
            counts=[1000, 0, 0],
            n_rounds=10,
            floor=0.05,
            cap=0.5,
        )
        probs = m.get_probabilities()
        self.assertTrue(np.all(probs >= 0.05))
        self.assertTrue(np.all(probs <= 0.5))


class RegistryTests(unittest.TestCase):
    def test_built_ins_are_registered(self):
        names = list_participation()
        self.assertIn("bernoulli_uniform", names)
        self.assertIn("bernoulli_distribution", names)
        self.assertIn("empirical_frequency", names)

    def test_create_participation_factory(self):
        m = create_participation("bernoulli_uniform", n_users=10, p=0.5, seed=0)
        self.assertIsInstance(m, BernoulliUniform)

    def test_get_participation_unknown_name_raises(self):
        with self.assertRaises(KeyError):
            get_participation("not_real")

    def test_register_and_unregister_decorator(self):
        @register_participation("_test_always_first")
        class _AlwaysFirst(ParticipationModel):
            def next_round(self):
                self._round += 1
                return [0]

        try:
            self.assertIn("_test_always_first", list_participation())
            m = create_participation("_test_always_first", n_users=4)
            self.assertEqual(m.next_round(), [0])
        finally:
            unregister_participation("_test_always_first")
        self.assertNotIn("_test_always_first", list_participation())


class GeneralTaskScheduleTests(unittest.TestCase):
    def test_integer_task_identity_does_not_imply_user_semantics(self):
        generic = ArmContext(np.ones((1, 1)), task_id=7)
        self.assertEqual(generic.task_id, 7)
        self.assertIsNone(generic.user_id)
        legacy = ArmContext(np.ones((1, 1)), user_id=7)
        self.assertEqual(legacy.task_id, 7)

    def test_sequential_and_blocked_schedules(self):
        schedule = SequentialTasks(task_ids=("a", "b"), rounds_per_task=2, cycle=False)
        observed = [schedule.next_task_set().task_ids for _ in range(4)]
        self.assertEqual(observed, [("a",), ("a",), ("b",), ("b",)])
        with self.assertRaises(StopIteration):
            schedule.next_task_set()

    def test_scripted_schedule_supports_arbitrary_and_empty_sets(self):
        schedule = ScriptedTaskSets(
            task_ids=("a", "b", "c", "d", "e"),
            task_sets=(("a", "c", "e"), (), ("b", "d")),
        )
        self.assertEqual(schedule.next_task_set().task_ids, ("a", "c", "e"))
        self.assertEqual(schedule.next_task_set().task_ids, ())
        self.assertEqual(schedule.next_task_set().task_ids, ("b", "d"))

    def test_all_tasks_uses_declared_task_order(self):
        schedule = AllTasks(task_ids=("east", "west"))
        self.assertEqual(schedule.next_task_set().task_ids, ("east", "west"))

    def test_native_factory_forwards_custom_task_ids(self):
        schedule = create_task_schedule(
            "scripted",
            n_tasks=2,
            task_ids=("a", "b"),
            task_sets=(("b",),),
        )
        self.assertEqual(schedule.next_task_set().task_ids, ("b",))

    def test_legacy_factory_rejects_non_default_task_ids(self):
        with self.assertRaisesRegex(ValueError, "default integer task ids"):
            create_task_schedule(
                "bernoulli_uniform",
                n_tasks=2,
                task_ids=("a", "b"),
                p=1.0,
            )

    def test_legacy_factory_accepts_explicit_default_task_ids(self):
        schedule = create_task_schedule(
            "bernoulli_uniform",
            n_tasks=2,
            task_ids=(0, 1),
            p=1.0,
        )
        self.assertEqual(schedule.next_task_set().task_ids, (0, 1))

    def test_native_default_only_schedule_keeps_constructor_compatibility(self):
        @register_task_schedule("_test_default_only")
        class _DefaultOnly(TaskSetSchedule):
            def __init__(self, n_tasks, seed=None):
                super().__init__(n_tasks=n_tasks, seed=seed)

            def next_task_set(self):
                return TaskSet((self.task_ids[0],))

        try:
            schedule = create_task_schedule("_test_default_only", n_tasks=2, task_ids=(0, 1))
            self.assertEqual(schedule.next_task_set().task_ids, (0,))
            with self.assertRaisesRegex(ValueError, "does not accept task_ids"):
                create_task_schedule("_test_default_only", n_tasks=2, task_ids=("a", "b"))
        finally:
            unregister_task_schedule("_test_default_only")

    def test_factory_injects_only_explicit_structural_parameters(self):
        @register_task_schedule("_test_strict_n_tasks")
        class _StrictNTasks(TaskSetSchedule):
            def __init__(self, n_tasks):
                super().__init__(n_tasks=n_tasks)

            def next_task_set(self):
                return TaskSet((self.task_ids[0],))

        @register_task_schedule("_test_task_ids_only")
        class _TaskIdsOnly(TaskSetSchedule):
            def __init__(self, task_ids):
                self.task_ids = tuple(task_ids)
                self.n_tasks = len(self.task_ids)

            def next_task_set(self):
                return TaskSet(self.task_ids)

        @register_task_schedule("_test_forwarding")
        class _Forwarding(TaskSetSchedule):
            def __init__(self, n_tasks, **kwargs):
                self.seen_kwargs = dict(kwargs)
                super().__init__(n_tasks=n_tasks)

            def next_task_set(self):
                return TaskSet((self.task_ids[0],))

        try:
            strict = create_task_schedule(
                "_test_strict_n_tasks", n_tasks=2, task_ids=(0, 1), seed=99
            )
            self.assertEqual(strict.n_tasks, 2)
            opaque = create_task_schedule(
                "_test_task_ids_only", n_tasks=2, task_ids=("north", "south"), seed=99
            )
            self.assertEqual(opaque.task_ids, ("north", "south"))
            forwarding = create_task_schedule(
                "_test_forwarding", n_tasks=2, task_ids=(0, 1), seed=99
            )
            self.assertEqual(forwarding.seen_kwargs, {})
        finally:
            for name in ("_test_strict_n_tasks", "_test_task_ids_only", "_test_forwarding"):
                unregister_task_schedule(name)


if __name__ == "__main__":
    unittest.main()
