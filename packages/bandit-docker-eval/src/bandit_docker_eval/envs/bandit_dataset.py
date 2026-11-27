"""Wrap an official-style bandit dataset loader as an online environment."""

from numbers import Integral
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from ..core.env import BaseEnvironment
from ..core.types import ArmContext, ObservationBatch, StepResult, TaskSet
from ..data.bandit_datasets import create_bandit_dataset
from ._task_set import TaskSetBatchToken, public_context, validate_token, validated_actions
from .arrival import BaseArrival, create_arrival


class BanditDatasetEnv(BaseEnvironment):
    """Environment backed by an official-style sequential dataset loader.

    Multiple users may share the reward vector yielded by each dataset event, or
    ``reward_matrix`` may provide a fixed global ``(n_arms,)`` vector / explicit
    user-by-arm ``(n_users, n_arms)`` table. Native task-set preparation consumes
    and stores one loader event per requested task before any action is resolved.
    """

    def __init__(
        self,
        dataset: str = "mnist",
        data_dir: Optional[str] = None,
        dataset_kwargs: Optional[Dict[str, Any]] = None,
        n_users: int = 1,
        reward_matrix: Optional[np.ndarray] = None,
        arrival: Any = "uniform",
        arrival_params: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
        arrival_seed: Optional[int] = None,
        **kwargs: Any,
    ):
        if isinstance(n_users, bool) or not isinstance(n_users, (int, np.integer)) or n_users <= 0:
            raise ValueError(f"n_users must be a positive integer, got {n_users!r}")
        loader_kwargs = dict(dataset_kwargs or {})
        loader_kwargs.update(kwargs)
        if data_dir is not None:
            loader_kwargs["data_dir"] = data_dir
        self._loader_kwargs = loader_kwargs
        self._loader = create_bandit_dataset(dataset, **loader_kwargs)
        self._dataset_name = dataset
        self._n_arms = int(self._loader.n_arm)
        self._dim = int(self._loader.dim)
        self._n_users = int(n_users)

        self._reward_matrix: Optional[np.ndarray] = None
        self._reward_scope = "dataset_event"
        if reward_matrix is not None:
            rewards = np.asarray(reward_matrix, dtype=float)
            if rewards.shape == (self._n_arms,):
                self._reward_scope = "global"
            elif rewards.shape == (self._n_users, self._n_arms):
                self._reward_scope = "per_user"
            else:
                raise ValueError(
                    "reward_matrix must have shape "
                    f"({self._n_arms},) or ({self._n_users}, {self._n_arms}), got {rewards.shape}"
                )
            if np.any(~np.isfinite(rewards)):
                raise ValueError("reward_matrix must contain only finite rewards")
            self._reward_matrix = rewards.copy()

        if isinstance(arrival, BaseArrival):
            if arrival.n_users != self._n_users:
                raise ValueError("arrival.n_users must match n_users")
            self._arrival = arrival
        else:
            self._arrival = create_arrival(
                str(arrival),
                n_users=self._n_users,
                seed=seed if arrival_seed is None else arrival_seed,
                **(arrival_params or {}),
            )

        self._current_user = -1
        self._current_payload: Optional[Tuple[ArmContext, np.ndarray]] = None
        self._generation = 0

    @property
    def n_arms(self) -> int:
        return self._n_arms

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def n_users(self) -> int:
        return self._n_users

    @property
    def current_user_id(self) -> int:
        return self._current_user

    def get_protocol_spec(self) -> Dict[str, Any]:
        reward_source = (
            f"fixed_{self._reward_scope}_reward_table"
            if self._reward_matrix is not None
            else "dataset_event_reward_vector"
        )
        return {
            "evaluation_type": "direct_replay",
            "reward_spec": {
                "expected_reward_mode": reward_source,
                "observed_reward_mode": "deterministic_table_value",
                "feedback_type": (
                    "matrix" if self._reward_matrix is not None else "dataset"
                ),
                "noise_model": "none",
                "noise_scale": 0.0,
                "clipped": False,
                "regret_definition": "realized",
                "comparator": "maximum_reward_in_dataset_event_menu",
            },
            "candidate_spec": {
                "policy": "replayed_dataset_event_menu",
                "scope": "dataset_event",
                "n_arms": self._n_arms,
                "replacement": None,
                "identity": "dataset_local_arm_index",
                "source": f"dataset_loader:{self._dataset_name}",
            },
            "cluster_spec": {
                "labels_available": False,
                "label_source": "unavailable",
                "labels_hash_scope": "none",
            },
        }

    def reset(self) -> None:
        self._generation += 1
        self._current_user = -1
        self._current_payload = None
        self._loader = create_bandit_dataset(self._dataset_name, **self._loader_kwargs)
        self._arrival.reset()

    def _validate_task_id(self, task_id: Any) -> int:
        if isinstance(task_id, bool) or not isinstance(task_id, Integral):
            raise TypeError("BanditDatasetEnv task ids must be integer user ids")
        user_id = int(task_id)
        if not 0 <= user_id < self._n_users:
            raise ValueError(f"task_id={user_id} out of [0, {self._n_users})")
        return user_id

    def _rewards_for_user(self, user_id: int, loader_rewards: np.ndarray) -> np.ndarray:
        if self._reward_scope == "dataset_event":
            return loader_rewards
        assert self._reward_matrix is not None
        if self._reward_scope == "global":
            return self._reward_matrix
        return self._reward_matrix[user_id]

    def _draw_for_task(self, task_id: Any) -> Tuple[ArmContext, np.ndarray]:
        user_id = self._validate_task_id(task_id)
        raw_context, raw_rewards = self._loader.step()
        context = np.asarray(raw_context)
        loader_rewards = np.asarray(raw_rewards, dtype=float)
        if context.ndim < 2 or context.shape[0] != self._n_arms:
            raise ValueError(
                f"dataset context must have first dimension n_arms={self._n_arms}, got {context.shape}"
            )
        if loader_rewards.shape != (self._n_arms,):
            raise ValueError(
                f"dataset reward vector must have shape ({self._n_arms},), got {loader_rewards.shape}"
            )
        if np.any(~np.isfinite(loader_rewards)):
            raise ValueError("dataset reward vector must contain only finite values")
        rewards = self._rewards_for_user(user_id, loader_rewards)
        private_context = ArmContext(
            features=context.copy(),
            user_id=user_id,
            meta={
                "dataset": self._dataset_name,
                "feedback_type": "matrix" if self._reward_matrix is not None else "dataset",
                "reward_scope": self._reward_scope,
            },
        )
        return private_context, rewards.copy()

    def prepare_task_set(self, task_set: TaskSet) -> ObservationBatch:
        payloads = tuple(self._draw_for_task(task_id) for task_id in task_set.task_ids)
        token = TaskSetBatchToken(self, self._generation, task_set, payloads)
        return ObservationBatch(
            task_set=task_set,
            contexts=tuple(public_context(context) for context, _ in payloads),
            token=token,
        )

    def _resolve_payload(
        self, payload: Tuple[ArmContext, np.ndarray], action: int
    ) -> StepResult:
        context, rewards = payload
        user_id = self._validate_task_id(context.task_id)
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("action must be an integer arm index")
        action = int(action)
        if not 0 <= action < self._n_arms:
            raise ValueError(f"action={action} out of [0, {self._n_arms})")
        opt_action = int(np.argmax(rewards))
        return StepResult(
            reward=float(rewards[action]),
            opt_reward=float(rewards[opt_action]),
            opt_action=opt_action,
            info={
                "dataset": self._dataset_name,
                "feedback_type": "matrix" if self._reward_matrix is not None else "dataset",
                "reward_scope": self._reward_scope,
                "mean_reward": float(rewards[action]),
                "expected_reward": float(rewards[action]),
                "observed_reward": float(rewards[action]),
                "mean_arm_reward": float(np.mean(rewards)),
                "user_id": user_id,
            },
        )

    def resolve_task_set(
        self, batch: ObservationBatch, actions: Sequence[int]
    ) -> Sequence[StepResult]:
        token = validate_token(self, self._generation, batch)
        payloads = tuple(token.payloads)
        contexts = tuple(context for context, _ in payloads)
        normalized = validated_actions(actions, contexts)
        token.resolved = True
        return tuple(
            self._resolve_payload(payload, action)
            for payload, action in zip(payloads, normalized)
        )

    def get_context(self) -> ArmContext:
        self._current_user = self._validate_task_id(self._arrival.next_user())
        self._current_payload = self._draw_for_task(self._current_user)
        return public_context(self._current_payload[0])

    def step(self, action: int) -> StepResult:
        if self._current_payload is None:
            raise RuntimeError("Call get_context() before step().")
        result = self._resolve_payload(self._current_payload, action)
        self._current_payload = None
        return result

    def get_ground_truth(self) -> Dict[str, Any]:
        return {
            "dataset": self._dataset_name,
            "n_users": self._n_users,
            "reward_scope": self._reward_scope,
            "reward_matrix": (
                None if self._reward_matrix is None else self._reward_matrix.copy()
            ),
        }
