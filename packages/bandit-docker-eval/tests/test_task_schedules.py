"""Focused tests for general task identities and task-set schedules."""

import pytest

from bandit_docker_eval.core.types import ArmContext, TaskSet
from bandit_docker_eval.envs.participation import (
    AllTasks,
    ScriptedTaskSets,
    SequentialTasks,
    TaskSetSchedule,
    create_task_schedule,
    register_task_schedule,
    unregister_task_schedule,
)


def test_arm_context_keeps_generic_and_legacy_identity_views_aligned():
    import numpy as np

    legacy = ArmContext(np.ones((1, 2)), user_id=3)
    assert legacy.task_id == 3

    generic = ArmContext(np.ones((1, 2)), task_id="tenant-a")
    assert generic.task_id == "tenant-a"
    assert generic.user_id is None

    integer_task = ArmContext(np.ones((1, 2)), task_id=4)
    assert integer_task.user_id is None


def test_task_set_rejects_duplicate_or_unhashable_ids():
    with pytest.raises(ValueError, match="duplicate"):
        TaskSet(("a", "a"))
    with pytest.raises(TypeError, match="hashable"):
        TaskSet((["not-hashable"],))


def test_sequential_blocks_recover_singleton_and_meta_learning_streams():
    schedule = SequentialTasks(task_ids=("a", "b"), rounds_per_task=2, cycle=False, seed=7)
    assert [schedule.next_task_set().task_ids for _ in range(4)] == [
        ("a",),
        ("a",),
        ("b",),
        ("b",),
    ]
    with pytest.raises(StopIteration):
        schedule.next_task_set()

    schedule.reset()
    assert schedule.next_task_set().task_ids == ("a",)


def test_scripted_and_all_tasks_cover_arbitrary_and_concurrent_sets():
    scripted = ScriptedTaskSets(
        task_ids=("a", "b", "c"),
        task_sets=(("c", "a"), (), ("b",)),
    )
    assert [scripted.next_task_set().task_ids for _ in range(3)] == [
        ("c", "a"),
        (),
        ("b",),
    ]
    with pytest.raises(StopIteration):
        scripted.next_task_set()

    concurrent = AllTasks(task_ids=("x", "y"))
    assert concurrent.next_task_set().task_ids == ("x", "y")
    assert concurrent.next_task_set().task_ids == ("x", "y")


def test_factory_preserves_opaque_ids_but_guards_legacy_participation():
    native = create_task_schedule("sequential", task_ids=("north", "south"), rounds_per_task=1)
    assert native.next_task_set().task_ids == ("north",)

    legacy = create_task_schedule(
        "bernoulli_uniform",
        n_tasks=3,
        task_ids=(0, 1, 2),
        p=1.0,
        seed=0,
    )
    assert legacy.next_task_set().task_ids == (0, 1, 2)

    with pytest.raises(ValueError, match="opaque ids"):
        create_task_schedule(
            "bernoulli_uniform",
            n_tasks=2,
            task_ids=("a", "b"),
            p=1.0,
        )


def test_factory_never_leaks_framework_fields_through_var_kwargs():
    @register_task_schedule("_strict_forwarder")
    class StrictForwarder(TaskSetSchedule):
        def __init__(self, n_tasks, **kwargs):
            self.seen_kwargs = dict(kwargs)
            super().__init__(n_tasks=n_tasks)

        def next_task_set(self):
            return TaskSet((self.task_ids[0],))

    @register_task_schedule("_task_ids_only")
    class TaskIdsOnly(TaskSetSchedule):
        def __init__(self, task_ids):
            self.task_ids = tuple(task_ids)
            self.n_tasks = len(self.task_ids)

        def next_task_set(self):
            return TaskSet(self.task_ids)

    try:
        forwarder = create_task_schedule("_strict_forwarder", n_tasks=2, task_ids=(0, 1), seed=123)
        assert forwarder.seen_kwargs == {}
        opaque = create_task_schedule("_task_ids_only", n_tasks=2, task_ids=("a", "b"), seed=123)
        assert opaque.task_ids == ("a", "b")
    finally:
        unregister_task_schedule("_strict_forwarder")
        unregister_task_schedule("_task_ids_only")


def test_task_set_surface_is_exported_from_the_package_root():
    import bandit_docker_eval as package

    assert package.TaskSet is TaskSet
    assert package.TaskSetSchedule is not None
    assert package.TaskSetEvaluator is not None
    assert callable(package.create_task_schedule)
