"""
Multi-perspective evaluation metrics for bandit algorithms.

Grounded in the MAB and RecSys literature, this module provides seven
metric families that evaluate algorithms from complementary angles:

=== Bandit-native (from MAB literature) ===
- **Reward**:      Cumulative reward, average reward, CTR
                   [Li et al. WWW 2010; Auer et al. 2002]
- **Regret**:      Cumulative/avg pseudo-regret, normalized regret ratio
                   [Auer 2002; CLUB (Gentile ICML 2014)]
- **Efficiency**:  Wall-clock time, per-step latency
                   [Abbasi-Yadkori NeurIPS 2011]

=== RecSys-native (from recommender systems literature) ===
- **Ranking**:     Precision@K, Recall@K, NDCG@K, HitRate@K
                   [RecBole, Elliot, Microsoft Recommenders]
- **Diversity**:   Arm coverage, entropy, Gini-Simpson, ILD
                   [Elliot; DC2B (Liu 2019)]
- **Fairness**:    User reward Gini, item exposure Gini, bottom-10%
                   [Patil AAAI 2020; Jurity framework]
- **Cold-start**:  Cold-phase reward/regret, convergence step
                   [Ma et al. 2025; warm-start bandits]
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ..core.tracker import BaseTracker, instantaneous_pseudo_regret

# ============================================================================
# Helper: Gini coefficient (shared by fairness trackers)
# ============================================================================


def _gini_coefficient(values: np.ndarray) -> float:
    """Gini coefficient: 0 = perfect equality, 1 = max inequality.

    Standard formulation used in Elliot, Jurity, and fairness-of-exposure
    literature (Wang et al. ICML 2021).
    """
    if len(values) == 0:
        return 0.0
    v = np.abs(values).astype(float)
    if v.sum() == 0:
        return 0.0
    sorted_v = np.sort(v)
    n = len(sorted_v)
    index = np.arange(1, n + 1)
    return float(
        (2.0 * np.sum(index * sorted_v) - (n + 1) * np.sum(sorted_v)) / (n * np.sum(sorted_v))
    )


# ============================================================================
# 1. RANKING TRACKER — RecSys accuracy metrics
#    Adapts standard @K metrics to the bandit setting where each round
#    has a single selected arm and a known optimal arm.
#
#    References:
#    - NDCG: Järvelin & Kekäläinen, TOIS 2002
#    - Precision/Recall@K: RecBole (CIKM 2021), Elliot (SIGIR 2021)
#    - Standard K values: K=5,10,20 (survey consensus)
# ============================================================================


class RankingTracker(BaseTracker):
    """Per-round ranking quality viewed as a single-item recommendation.

    In the bandit setting each round selects one arm.  We evaluate:
    - **hit**: 1 if the selected arm is the optimal arm for that round
    - **precision@1**: same as hit rate (single selection)
    - **ndcg@1**: gain of the selected arm / gain of the optimal arm

    Aggregate metrics:
    - HitRate = mean of per-round hits  (= fraction of optimal selections)
    - CTR = mean reward when reward is binary {0, 1}

    Note: MRR (Mean Reciprocal Rank) was removed because with list
    size = 1 it is always identical to hit_rate.

    These map directly to the RecSys evaluation standards:
    - K=1 is the natural case for single-arm bandit selection
    - CTR is the primary metric from Li et al. (WWW 2010, LinUCB)
    """

    name = "ranking"

    def __init__(self):
        # Running counters instead of per-step lists (memory optimisation)
        self._n: int = 0
        self._hit_sum: int = 0
        self._reward_positive_count: int = 0
        self._ndcg_sum: float = 0.0
        self._ndcg_valid: bool = True
        self._binary_feedback_only: bool = True

    def on_step(self, step, ctx, action, result):
        self._n += 1

        opt_action = getattr(result, "opt_action", None)
        if opt_action is not None and action == opt_action:
            self._hit_sum += 1

        if result.reward > 0:
            self._reward_positive_count += 1

        info = getattr(result, "info", {}) or {}
        feedback_type = str(info.get("feedback_type", "")).lower()
        self._binary_feedback_only &= feedback_type in {"binary", "bernoulli"}

        # NDCG@1: gain(selected) / gain(optimal), clamped to [0, 1].
        # Clamping is necessary because with noisy continuous rewards the
        # realized sample can exceed the noiseless oracle value.
        opt_r = getattr(result, "opt_reward", None)
        reward = float(result.reward)
        if opt_r is None or not np.isfinite(reward) or not np.isfinite(opt_r):
            self._ndcg_valid = False
        elif reward < 0 or opt_r < 0:
            self._ndcg_valid = False
        elif opt_r > 0:
            self._ndcg_sum += min(1.0, reward / float(opt_r))
        else:
            self._ndcg_sum += 1.0 if reward == 0 else 0.0

    def get_results(self) -> Dict[str, Any]:
        if self._n == 0:
            return {
                "hit_rate": 0.0,
                "positive_reward_rate": 0.0,
                "ctr": None,
                "ctr_unavailable_reason": "no_observations",
                "ndcg_at_1": None,
                "ndcg_at_1_unavailable_reason": "no_observations",
                "precision_at_1": 0.0,
            }

        hit_rate = self._hit_sum / self._n

        positive_reward_rate = self._reward_positive_count / self._n
        ctr = positive_reward_rate if self._binary_feedback_only else None
        ndcg = self._ndcg_sum / self._n if self._ndcg_valid else None

        # NOTE: MRR removed — with list size=1, MRR is always identical to
        # hit_rate (reciprocal rank is 1 when hit, 0 otherwise).  Keeping a
        # separate key added no information and could confuse downstream
        # consumers.  See precision_at_1 for the same equivalence.
        result = {
            "hit_rate": float(hit_rate),
            "precision_at_1": float(hit_rate),
            "positive_reward_rate": float(positive_reward_rate),
            "ctr": float(ctr) if ctr is not None else None,
            "ndcg_at_1": float(ndcg) if ndcg is not None else None,
            "pct_optimal": float(hit_rate),  # Sutton & Barto style
        }
        if ctr is None:
            result["ctr_unavailable_reason"] = "requires_explicit_binary_feedback"
        if ndcg is None:
            result["ndcg_at_1_unavailable_reason"] = "requires_nonnegative_rewards"
        return result

    def reset(self):
        self._n = 0
        self._hit_sum = 0
        self._reward_positive_count = 0
        self._ndcg_sum = 0.0
        self._ndcg_valid = True
        self._binary_feedback_only = True


# ============================================================================
# 2. DIVERSITY TRACKER — Exploration breadth
#    References:
#    - Shannon entropy: information-theoretic standard
#    - Gini-Simpson: ecology diversity index
#    - ILD: Intra-List Diversity (Elliot, SIGIR 2021)
#    - Item coverage: RecBole, Microsoft Recommenders
# ============================================================================


class DiversityTracker(BaseTracker):
    """Track arm selection diversity during evaluation.

    Metrics
    -------
    arm_coverage : int
        Number of distinct arms selected (|unique arms|).
        In RecSys terms: catalog coverage = arm_coverage / n_arms.
    entropy : float
        Shannon entropy H = -sum(p_i * log(p_i)).
    normalized_entropy : float
        H / log(n_unique) — comparable across different arm counts.
    gini_simpson : float
        1 - sum(p_i^2) — probability two random selections differ.
    ild : float
        Intra-List Diversity: average pairwise distance between
        consecutively selected arms' feature vectors (when context
        features are available).  [Ziegler et al., WWW 2005]
    """

    name = "diversity"

    def __init__(self, ild_window: int = 50):
        self._arm_counts: Dict[int, int] = {}
        self._total: int = 0
        self._recent_features: List[np.ndarray] = []
        self._ild_window = ild_window

    def on_step(self, step, ctx, action, result):
        self._arm_counts[action] = self._arm_counts.get(action, 0) + 1
        self._total += 1

        # Collect arm features for ILD computation
        features = getattr(ctx, "features", None)
        if features is not None:
            try:
                feat = np.asarray(features)
                if feat.ndim == 2 and 0 <= action < feat.shape[0]:
                    self._recent_features.append(feat[action].copy())
                    if len(self._recent_features) > self._ild_window:
                        self._recent_features.pop(0)
            except (ValueError, IndexError):
                pass

    def get_results(self) -> Dict[str, Any]:
        if self._total == 0:
            return {
                "arm_coverage": 0,
                "entropy": 0.0,
                "normalized_entropy": 0.0,
                "gini_simpson": 0.0,
                "ild": 0.0,
            }

        n_unique = len(self._arm_counts)
        counts = np.array(list(self._arm_counts.values()), dtype=float)
        probs = counts / counts.sum()

        entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
        max_entropy = np.log(max(n_unique, 2))
        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
        gini_simpson = float(1.0 - np.sum(probs**2))

        # ILD: Intra-List Diversity (average pairwise cosine distance)
        ild = self._compute_ild()

        return {
            "arm_coverage": n_unique,
            "entropy": float(entropy),
            "normalized_entropy": float(normalized_entropy),
            "gini_simpson": float(gini_simpson),
            "ild": float(ild),
        }

    def _compute_ild(self) -> float:
        """ILD = (2 / n(n-1)) * sum_{i<j} (1 - cos_sim(f_i, f_j))."""
        feats = self._recent_features
        n = len(feats)
        if n < 2:
            return 0.0
        mat = np.array(feats)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normed = mat / norms
        sim = normed @ normed.T
        # Extract upper triangle (i < j)
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        pairwise_dist = 1.0 - sim[mask]
        return float(np.mean(pairwise_dist))

    def reset(self):
        self._arm_counts.clear()
        self._total = 0
        self._recent_features.clear()


# ============================================================================
# 3. FAIRNESS TRACKER — Multi-stakeholder equity
#    References:
#    - User fairness: Patil et al. AAAI 2020 (Fair-MAB)
#    - Item exposure: Wang et al. ICML 2021 (fair exposure bandits)
#    - Gini index: Elliot framework (SIGIR 2021), Jurity (Fidelity)
#    - Bottom-K%: welfare economics standard
# ============================================================================


class FairnessTracker(BaseTracker):
    """Track fairness across users (demand side) and arms (supply side).

    User-side metrics (Patil et al. 2020; Jurity):
    - reward_gini: Gini coefficient of per-user cumulative rewards
    - reward_cv: Coefficient of variation across users
    - bottom_10_pct_reward: Average reward for worst-served 10% of users

    Item/arm-side metrics (Wang et al. 2021; Elliot PopREO):
    - exposure_gini: Gini coefficient of per-arm selection counts
    - exposure_entropy: Shannon entropy of arm exposure distribution
    """

    name = "fairness"

    def __init__(self, n_users: int = 50, n_arms: int = 0):
        # n_users kept in signature for API compatibility; actual user
        # count is determined dynamically from incoming data.
        # n_arms: total arm pool size, used to include zero-exposure items
        # in exposure_gini/entropy (Codex review finding).
        self._n_arms_hint: int = n_arms
        self._user_rewards: Dict[Any, List[float]] = {}
        self._arm_counts: Dict[int, int] = {}
        self._total: int = 0

    def on_step(self, step, ctx, action, result):
        # User-side tracking
        info = getattr(result, "info", {})
        task_id = info.get("task_id")
        if task_id is None:
            task_id = getattr(ctx, "task_id", None)
        if task_id is None:
            task_id = info.get("user_id")
        if task_id is None:
            task_id = getattr(ctx, "user_id", 0)
        self._user_rewards.setdefault(task_id, []).append(result.reward)

        # Item/arm-side tracking
        self._arm_counts[action] = self._arm_counts.get(action, 0) + 1
        self._total += 1

    def get_results(self) -> Dict[str, Any]:
        # --- User-side fairness ---
        if not self._user_rewards:
            user_metrics = {
                "reward_gini": 0.0,
                "reward_cv": 0.0,
                "bottom_10_pct_reward": 0.0,
                "n_users_served": 0,
            }
        else:
            per_user_cum = np.array([sum(rewards) for rewards in self._user_rewards.values()])
            mean_r = np.mean(per_user_cum)
            sorted_r = np.sort(per_user_cum)
            bottom_n = max(1, len(sorted_r) // 10)

            user_metrics = {
                "reward_gini": _gini_coefficient(per_user_cum),
                "reward_cv": float(np.std(per_user_cum) / mean_r) if mean_r != 0 else 0.0,
                "bottom_10_pct_reward": float(np.mean(sorted_r[:bottom_n])),
                "n_users_served": len(self._user_rewards),
            }

        # --- Item/arm-side fairness ---
        # Include zero-exposure items so that Gini/entropy reflect the full
        # catalog, not just the selected subset (Codex review P1 finding).
        if not self._arm_counts:
            item_metrics = {"exposure_gini": 0.0, "exposure_entropy": 0.0}
        else:
            selected_counts = list(self._arm_counts.values())
            n_selected = len(selected_counts)
            # Pad with zeros for arms that were never selected
            n_total = max(self._n_arms_hint, n_selected)
            n_zero = n_total - n_selected
            all_counts = np.array(selected_counts + [0] * n_zero, dtype=float)

            item_metrics = {
                "exposure_gini": _gini_coefficient(all_counts),
            }
            # Entropy: only over non-zero entries (log(0) undefined), but
            # the denominator uses the full count so the value decreases
            # when many items have zero exposure.
            total = all_counts.sum()
            if total > 0:
                probs = all_counts[all_counts > 0] / total
                raw_entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
            else:
                raw_entropy = 0.0
            item_metrics["exposure_entropy"] = raw_entropy

        return {**user_metrics, **item_metrics}

    def reset(self):
        self._user_rewards.clear()
        self._arm_counts.clear()
        self._total = 0


# ============================================================================
# 4. COLD-START TRACKER — Early-round performance
#    References:
#    - Cold-start bandits: Ma et al. 2025 (warm-start contextual MAB)
#    - Convergence analysis: standard in bandit textbooks (Slivkins 2019)
#    - Percentage optimal over time: Sutton & Barto (2018)
# ============================================================================


class ColdStartTracker(BaseTracker):
    """Track performance in early rounds (cold-start phase).

    Metrics
    -------
    cold_start_reward : float
        Total reward in the first ``cold_steps`` rounds.
    cold_start_regret : float
        Total regret in the first ``cold_steps`` rounds.
    convergence_step : int
        Step at which rolling avg reward stabilizes (< 1% change over window).
        -1 if not detected.
    learning_rate : float
        Slope of cumulative reward curve at the end vs. beginning.
        > 1 means accelerating; < 1 means decelerating.
    """

    name = "cold_start"

    def __init__(self, cold_steps: int = 200, window: int = 50):
        self._cold_steps = cold_steps
        self._window = window
        # Only keep the first _keep_steps entries for convergence detection
        # and early-window learning-rate computation.  Beyond that, maintain
        # running sums and a ring buffer for the late window.
        self._keep_steps: int = max(cold_steps, 2 * window)
        self._rewards: List[float] = []  # kept up to _keep_steps
        self._regrets: List[float] = []  # kept up to _keep_steps
        self._count: int = 0
        self._total_reward: float = 0.0
        self._total_regret: float = 0.0
        # Ring buffer for late-window learning-rate computation
        self._late_buffer: List[float] = []  # fixed size = window

    def on_step(self, step, ctx, action, result):
        reward = result.reward
        regret = instantaneous_pseudo_regret(result)
        self._count += 1
        self._total_reward += reward
        self._total_regret += regret

        if self._count <= self._keep_steps:
            # Still in the retained prefix -- append to lists
            self._rewards.append(reward)
            self._regrets.append(regret)
        # Always maintain the late ring buffer (size = window)
        if len(self._late_buffer) < self._window:
            self._late_buffer.append(reward)
        else:
            self._late_buffer[(self._count - 1) % self._window] = reward

    def get_results(self) -> Dict[str, Any]:
        if self._count == 0:
            return {
                "cold_start_reward": 0.0,
                "cold_start_regret": 0.0,
                "convergence_step": -1,
                "learning_rate": 0.0,
            }

        k = min(self._cold_steps, len(self._rewards))
        cold_reward = float(np.sum(self._rewards[:k]))
        cold_regret = float(np.sum(self._regrets[:k]))
        convergence_step = self._detect_convergence()

        # Learning rate: compare late avg reward to early avg reward
        if self._count >= 2 * self._window and len(self._late_buffer) > 0:
            early_avg = float(np.mean(self._rewards[: self._window]))
            late_avg = float(np.mean(self._late_buffer))
            learning_rate = late_avg / early_avg if early_avg != 0 else 0.0
        else:
            learning_rate = 0.0

        return {
            "cold_start_reward": cold_reward,
            "cold_start_regret": cold_regret,
            "convergence_step": convergence_step,
            "learning_rate": float(learning_rate),
        }

    def _detect_convergence(self) -> int:
        """Detect when rolling average reward stabilizes.

        Uses only the retained prefix (first _keep_steps entries).
        """
        if len(self._rewards) < 2 * self._window:
            return -1
        arr = np.array(self._rewards)
        rolling = np.convolve(arr, np.ones(self._window) / self._window, mode="valid")
        for i in range(self._window, len(rolling)):
            prev_avg = np.mean(rolling[i - self._window : i])
            curr = rolling[i]
            if prev_avg != 0 and abs(curr - prev_avg) / abs(prev_avg) < 0.01:
                return int(i + self._window)
        return -1

    def reset(self):
        self._rewards.clear()
        self._regrets.clear()
        self._count = 0
        self._total_reward = 0.0
        self._total_regret = 0.0
        self._late_buffer.clear()


# ============================================================================
# 5. Normalized Regret Ratio tracker
#    Reference: CLUB (Gentile et al. ICML 2014)
#    NRR = cumulative_regret(algorithm) / cumulative_regret(random)
#    Provides a scale-invariant comparison; lower is better.
# ============================================================================


class NormalizedRegretTracker(BaseTracker):
    """Track normalized regret ratio (CLUB-style).

    NRR = R_alg(T) / R_random(T)

    where R_random(T) is estimated from the oracle reward minus the
    average arm reward at each round (the expected regret of random selection).
    """

    name = "normalized_regret"

    def __init__(self):
        self._regrets: List[float] = []
        self._random_regrets: List[float] = []
        self._missing_random_baseline = False

    def on_step(self, step, ctx, action, result):
        self._regrets.append(instantaneous_pseudo_regret(result))

        # Random policy regret = opt_reward - E[reward | random pick]
        # This metric is defined only when the environment supplies the exact
        # mean arm reward.  Guessing it from the best arm silently changes the
        # random-policy baseline and can materially distort NRR.
        # Reference: CLUB (Gentile et al. ICML 2014)
        info = getattr(result, "info", {}) or {}
        mean_arm_r = info.get("mean_arm_reward")
        if mean_arm_r is None or not np.isfinite(mean_arm_r):
            self._missing_random_baseline = True
            return
        random_regret = result.opt_reward - float(mean_arm_r)
        self._random_regrets.append(max(0.0, random_regret))

    def get_results(self) -> Dict[str, Any]:
        if not self._regrets:
            return {
                "normalized_regret_ratio": None,
                "normalized_regret_ratio_unavailable_reason": "no_observations",
                "cumulative_regret": 0.0,
            }

        cum_regret = float(np.sum(self._regrets))
        if self._missing_random_baseline:
            return {
                "normalized_regret_ratio": None,
                "normalized_regret_ratio_unavailable_reason": "mean_arm_reward_unavailable",
                "cumulative_regret": cum_regret,
            }
        cum_random = float(np.sum(self._random_regrets))
        if cum_random <= 0:
            return {
                "normalized_regret_ratio": None,
                "normalized_regret_ratio_unavailable_reason": "zero_random_policy_regret",
                "cumulative_regret": cum_regret,
            }
        return {
            "normalized_regret_ratio": float(cum_regret / cum_random),
            "cumulative_regret": cum_regret,
        }

    def reset(self):
        self._regrets.clear()
        self._random_regrets.clear()
        self._missing_random_baseline = False


# ============================================================================
# Post-hoc perspective computation (aggregation layer)
# ============================================================================


def compute_perspectives(
    raw_metrics: Dict[str, Any],
    perspectives: List[str],
) -> Dict[str, Dict[str, Any]]:
    """Compute perspective-specific metrics from raw tracker output.

    Parameters
    ----------
    raw_metrics : dict
        Output from ``Evaluator.run()`` — keyed by tracker name.
    perspectives : list of str
        Which perspectives to compute.

    Returns
    -------
    dict
        ``{perspective_name: {metric: value}}``
    """
    result: Dict[str, Dict[str, Any]] = {}

    if "reward" in perspectives:
        reward_data = raw_metrics.get("reward", {})
        result["reward"] = {
            "cumulative_reward": reward_data.get("cumulative_reward", 0),
            "avg_reward": reward_data.get("avg_reward", 0),
        }

    if "regret" in perspectives:
        regret_data = raw_metrics.get("regret", {})
        nrr_data = raw_metrics.get("normalized_regret", {})
        result["regret"] = {
            "cumulative_regret": regret_data.get("cumulative_regret", 0),
            "avg_regret": regret_data.get("avg_regret", 0),
            "normalized_regret_ratio": nrr_data.get("normalized_regret_ratio"),
            "normalized_regret_ratio_unavailable_reason": nrr_data.get(
                "normalized_regret_ratio_unavailable_reason"
            ),
        }

    if "efficiency" in perspectives:
        time_data = raw_metrics.get("time", {})
        result["efficiency"] = {
            "total_seconds": time_data.get("total_seconds", 0),
        }

    if "ranking" in perspectives:
        rank_data = raw_metrics.get("ranking", {})
        result["ranking"] = {
            "hit_rate": rank_data.get("hit_rate", 0),
            "positive_reward_rate": rank_data.get("positive_reward_rate", 0),
            "ctr": rank_data.get("ctr"),
            "ctr_unavailable_reason": rank_data.get("ctr_unavailable_reason"),
            "ndcg_at_1": rank_data.get("ndcg_at_1"),
            "ndcg_at_1_unavailable_reason": rank_data.get(
                "ndcg_at_1_unavailable_reason"
            ),
            "pct_optimal": rank_data.get("pct_optimal", 0),
        }

    if "fairness" in perspectives:
        fair_data = raw_metrics.get("fairness", {})
        result["fairness"] = {
            "reward_gini": fair_data.get("reward_gini", 0),
            "reward_cv": fair_data.get("reward_cv", 0),
            "bottom_10_pct_reward": fair_data.get("bottom_10_pct_reward", 0),
            "exposure_gini": fair_data.get("exposure_gini", 0),
            "exposure_entropy": fair_data.get("exposure_entropy", 0),
            "n_users_served": fair_data.get("n_users_served", 0),
        }

    if "diversity" in perspectives:
        div_data = raw_metrics.get("diversity", {})
        result["diversity"] = {
            "arm_coverage": div_data.get("arm_coverage", 0),
            "entropy": div_data.get("entropy", 0),
            "normalized_entropy": div_data.get("normalized_entropy", 0),
            "gini_simpson": div_data.get("gini_simpson", 0),
            "ild": div_data.get("ild", 0),
        }

    if "cold_start" in perspectives:
        cs_data = raw_metrics.get("cold_start", {})
        result["cold_start"] = {
            "cold_start_reward": cs_data.get("cold_start_reward", 0),
            "cold_start_regret": cs_data.get("cold_start_regret", 0),
            "convergence_step": cs_data.get("convergence_step", -1),
            "learning_rate": cs_data.get("learning_rate", 0),
        }

    if "cluster_accuracy" in perspectives:
        ca_data = raw_metrics.get("cluster_accuracy", {})
        unavailable_reason = ca_data.get("unavailable_reason", "cluster_labels_unavailable")
        result["cluster_accuracy"] = {
            "cluster_accuracy_history": ca_data.get("cluster_accuracy_history", []),
            "ari_history": ca_data.get("ari_history", []),
            "f1_history": ca_data.get("f1_history", []),
            "final_accuracy": ca_data.get("final_accuracy"),
            "final_ari": ca_data.get("final_ari"),
            "final_f1": ca_data.get("final_f1"),
            "final_accuracy_unavailable_reason": (
                unavailable_reason if ca_data.get("final_accuracy") is None else None
            ),
            "final_ari_unavailable_reason": (
                unavailable_reason if ca_data.get("final_ari") is None else None
            ),
            "final_f1_unavailable_reason": (
                unavailable_reason if ca_data.get("final_f1") is None else None
            ),
        }

    return result


# ============================================================================
# Factory: create trackers for requested perspectives
# ============================================================================


def create_perspective_trackers(
    perspectives: List[str],
    n_users: int = 50,
    n_arms: int = 0,
    cold_steps: int = 200,
    ild_window: int = 50,
    true_labels: Optional[np.ndarray] = None,
    agent=None,
) -> List[BaseTracker]:
    """Create the appropriate trackers for the requested perspectives.

    This is the canonical way to instantiate trackers — avoids duplicating
    the mapping logic across entrypoint.py and docker_runner.py.
    """
    trackers: List[BaseTracker] = []
    seen: set = set()

    for p in perspectives:
        if p in seen:
            continue
        seen.add(p)
        if p == "ranking":
            trackers.append(RankingTracker())
        elif p == "diversity":
            trackers.append(DiversityTracker(ild_window=ild_window))
        elif p == "fairness":
            trackers.append(FairnessTracker(n_users=n_users, n_arms=n_arms))
        elif p == "cold_start":
            trackers.append(ColdStartTracker(cold_steps=cold_steps))
        elif p == "regret":
            trackers.append(NormalizedRegretTracker())
        elif p == "cluster_accuracy":
            if true_labels is not None and callable(getattr(agent, "get_cluster_labels", None)):
                from ..core.tracker import ClusterAccuracyTracker

                trackers.append(ClusterAccuracyTracker(true_labels=true_labels, agent=agent))

    return trackers


# ============================================================================
# Human-readable report formatter
# ============================================================================


def format_perspective_report(
    results: Dict[str, Dict[str, Any]],
    perspectives: List[str],
) -> str:
    """Format a human-readable multi-perspective comparison.

    Parameters
    ----------
    results : dict
        ``{agent_name: {perspective: {metric: {mean, std}}}}``
    perspectives : list of str
        Perspectives to include.

    Returns
    -------
    str
        Formatted report string.
    """
    lines = []
    agents = sorted(results.keys())

    def _val(data, key, default=0):
        v = data.get(key, default)
        return v.get("mean", default) if isinstance(v, dict) else v

    def _fmt(data, key, width, precision):
        value = _val(data, key, None)
        if value is None or not isinstance(value, (int, float)) or not np.isfinite(value):
            return f"{'N/A':>{width}}"
        return f"{value:>{width}.{precision}f}"

    for perspective in perspectives:
        lines.append(f"\n--- {perspective.upper()} ---")
        p_key = "perspectives"

        if perspective == "reward":
            lines.append(f"  {'Agent':<15} {'Cum.Reward':>14} {'Avg.Reward':>14}")
            lines.append(f"  {'-' * 43}")
            for a in agents:
                p = results[a].get(p_key, {}).get("reward", {})
                lines.append(
                    f"  {a:<15} {_val(p, 'cumulative_reward'):>14.1f}"
                    f" {_val(p, 'avg_reward'):>14.4f}"
                )

        elif perspective == "regret":
            lines.append(f"  {'Agent':<15} {'Cum.Regret':>14} {'NRR':>8} {'Avg.Regret':>12}")
            lines.append(f"  {'-' * 49}")
            for a in agents:
                p = results[a].get(p_key, {}).get("regret", {})
                lines.append(
                    f"  {a:<15} {_val(p, 'cumulative_regret'):>14.1f}"
                    f" {_fmt(p, 'normalized_regret_ratio', 8, 3)}"
                    f" {_val(p, 'avg_regret'):>12.4f}"
                )

        elif perspective == "ranking":
            lines.append(f"  {'Agent':<15} {'HitRate':>10} {'CTR':>8} {'NDCG@1':>8} {'%Opt':>8}")
            lines.append(f"  {'-' * 49}")
            for a in agents:
                p = results[a].get(p_key, {}).get("ranking", {})
                lines.append(
                    f"  {a:<15} {_val(p, 'hit_rate'):>10.4f}"
                    f" {_fmt(p, 'ctr', 8, 4)}"
                    f" {_fmt(p, 'ndcg_at_1', 8, 4)}"
                    f" {_val(p, 'pct_optimal'):>8.4f}"
                )

        elif perspective == "efficiency":
            lines.append(f"  {'Agent':<15} {'Time(s)':>10}")
            lines.append(f"  {'-' * 25}")
            for a in agents:
                p = results[a].get(p_key, {}).get("efficiency", {})
                lines.append(f"  {a:<15} {_val(p, 'total_seconds'):>10.2f}")

        elif perspective == "fairness":
            lines.append(
                f"  {'Agent':<15} {'UserGini':>10} {'ItemGini':>10} {'CV':>8} {'Bottom10%':>12}"
            )
            lines.append(f"  {'-' * 55}")
            for a in agents:
                p = results[a].get(p_key, {}).get("fairness", {})
                lines.append(
                    f"  {a:<15} {_val(p, 'reward_gini'):>10.4f}"
                    f" {_val(p, 'exposure_gini'):>10.4f}"
                    f" {_val(p, 'reward_cv'):>8.4f}"
                    f" {_val(p, 'bottom_10_pct_reward'):>12.1f}"
                )

        elif perspective == "diversity":
            lines.append(
                f"  {'Agent':<15} {'Coverage':>10} {'Entropy':>10} {'GiniSimp':>10} {'ILD':>8}"
            )
            lines.append(f"  {'-' * 53}")
            for a in agents:
                p = results[a].get(p_key, {}).get("diversity", {})
                lines.append(
                    f"  {a:<15} {_val(p, 'arm_coverage'):>10.0f}"
                    f" {_val(p, 'normalized_entropy'):>10.4f}"
                    f" {_val(p, 'gini_simpson'):>10.4f}"
                    f" {_val(p, 'ild'):>8.4f}"
                )

        elif perspective == "cold_start":
            lines.append(
                f"  {'Agent':<15} {'ColdReward':>12} {'ColdRegret':>12}"
                f" {'ConvStep':>10} {'LearnRate':>10}"
            )
            lines.append(f"  {'-' * 59}")
            for a in agents:
                p = results[a].get(p_key, {}).get("cold_start", {})
                lines.append(
                    f"  {a:<15} {_val(p, 'cold_start_reward'):>12.1f}"
                    f" {_val(p, 'cold_start_regret'):>12.1f}"
                    f" {_val(p, 'convergence_step', -1):>10.0f}"
                    f" {_val(p, 'learning_rate'):>10.3f}"
                )

    return "\n".join(lines)
