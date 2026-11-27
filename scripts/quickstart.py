"""
Quick Start Examples for bandit_lib

This file demonstrates how to use the enhanced bandit library
for various experiment types.
"""

# =============================================================================
# Example 1: Simple Agent Comparison
# =============================================================================


def example_simple_comparison():
    """Compare multiple agents with minimal code."""
    from bandit_lib import compare_agents

    # Compare classical algorithms
    results = compare_agents(
        agent_names=["linucb", "ucb1", "egreedy", "thompson"],
        env="synthetic",
        n_steps=5000,
        n_runs=5,
    )

    print("\nResults:", results)


# =============================================================================
# Example 2: Custom Experiment Configuration
# =============================================================================


def example_custom_config():
    """Use custom experiment configuration."""
    from bandit_lib import AgentSpec, EnvSpec, ExperimentConfig, ExperimentRunner

    # Build custom config
    config = ExperimentConfig(
        agents=[
            AgentSpec("linucb", {"alpha": 1.0}),
            AgentSpec("linucb", {"alpha": 2.0}),
            AgentSpec("club", {}),
        ],
        env=EnvSpec("clustering", {}, n_arms=25, dim=20),
        n_steps=10000,
        n_runs=5,
        save_dir="results/my_experiment",
        plot=True,
    )

    result = ExperimentRunner(config).run()
    print(f"\nTotal runs: {len(result.runs)}")


# =============================================================================
# Example 3: Ablation Study
# =============================================================================


def example_ablation():
    """Run ablation study on hyperparameters."""
    from bandit_lib import run_ablation

    # Study effect of alpha on LinUCB
    results = run_ablation(
        agent_name="linucb",
        param_name="alpha",
        param_values=[0.1, 0.5, 1.0, 2.0, 5.0],
        env="clustering",
        n_steps=5000,
        n_runs=5,
    )

    print("\nAblation results:")
    for value, summary in results.items():
        print(f"  alpha={value}: regret={summary.get('regret_mean', 0):.2f}")


# =============================================================================
# Example 4: Using Builder Pattern
# =============================================================================


def example_builder():
    """Use the builder pattern for fluent configuration."""
    from bandit_lib import ExperimentConfig, ExperimentRunner

    # Use builder pattern
    config = (
        ExperimentConfig()
        .add_agent("linucb", {"alpha": 1.0})
        .add_agent("club", {})
        .add_agent("sclub", {})
        .set_env("clustering", {}, n_arms=25, dim=20)
    )
    config.n_steps = 5000
    config.n_runs = 5

    result = ExperimentRunner(config).run()


# =============================================================================
# Example 5: Working with Results
# =============================================================================


def example_results():
    """Working with experiment results."""
    from bandit_lib import AgentSpec, EnvSpec, ExperimentConfig, ExperimentRunner
    from bandit_lib.evaluation.visualization import (
        generate_latex_table,
        generate_summary_table,
    )

    config = ExperimentConfig(
        agents=[
            AgentSpec("linucb", {}),
            AgentSpec("club", {}),
        ],
        env=EnvSpec("synthetic", {}),
        n_steps=2000,
        n_runs=3,
    )

    result = ExperimentRunner(config).run()

    # Get summary for specific agent
    linucb_summary = result.get_summary("linucb")
    print(f"LinUCB avg regret: {linucb_summary.get('regret_mean', 0):.2f}")

    # Get all runs for an agent
    linucb_runs = result.get_agent_results("linucb")
    print(f"LinUCB successful runs: {len([r for r in linucb_runs if r.success])}")

    # Generate tables
    print(
        "\n"
        + generate_summary_table({name: result.get_summary(name) for name in ["linucb", "club"]})
    )

    print(
        "\n" + generate_latex_table({name: result.get_summary(name) for name in ["linucb", "club"]})
    )

    # Save results
    result.save("my_results.json")


# =============================================================================
# Example 6: Parallel Execution
# =============================================================================


def example_parallel():
    """Run experiments in parallel."""
    from bandit_lib import AgentSpec, EnvSpec, ExperimentConfig, ExperimentRunner

    config = ExperimentConfig(
        agents=[
            AgentSpec("linucb", {}),
            AgentSpec("club", {}),
            AgentSpec("sclub", {}),
            AgentSpec("locb", {}),
        ],
        env=EnvSpec("clustering", {}),
        n_steps=5000,
        n_runs=5,
        parallel=True,  # Enable parallel execution
        n_jobs=4,  # Use 4 workers
    )

    result = ExperimentRunner(config).run()
    print(f"Completed {len(result.runs)} runs")


# =============================================================================
# Example 7: Custom Agent and Environment
# =============================================================================


def example_custom():
    """Create custom agent and environment."""
    import numpy as np

    from bandit_lib.core.agent import BaseBanditAgent
    from bandit_lib.core.env import BaseEnvironment
    from bandit_lib.core.types import ArmContext, StepResult
    from bandit_lib.experiment.config import AgentSpec, EnvSpec

    # Custom agent
    class RandomAgent(BaseBanditAgent):
        """Random selection agent."""

        def select_arm(self, ctx: ArmContext) -> int:
            return int(np.random.randint(self._resolve_arms(ctx)))

        def update(self, ctx: ArmContext, action: int, reward: float) -> None:
            pass

        def reset(self) -> None:
            pass

    # Custom environment
    class RandomRewardEnv(BaseEnvironment):
        """Environment with random rewards."""

        def __init__(self, n_arms: int = 10, dim: int = 5, seed: int = None):
            self._n_arms = n_arms
            self._dim = dim
            self._rng = np.random.RandomState(seed)
            self._current_context = None

        @property
        def n_arms(self):
            return self._n_arms

        @property
        def dim(self):
            return self._dim

        def reset(self):
            self._current_context = self._rng.randn(self._n_arms, self._dim)

        def get_context(self) -> ArmContext:
            return ArmContext(features=self._current_context)

        def step(self, action: int) -> StepResult:
            reward = float(self._rng.randn())
            return StepResult(reward=reward, opt_reward=0.0)

    # Register custom components for use in ExperimentRunner
    from bandit_lib.agents import AGENT_TABLE
    from bandit_lib.envs import ENV_TABLE

    AGENT_TABLE["random"] = RandomAgent
    ENV_TABLE["random_reward"] = RandomRewardEnv

    # Now use in experiment
    from bandit_lib import ExperimentConfig, ExperimentRunner

    config = ExperimentConfig(
        agents=[AgentSpec("random", {})],
        env=EnvSpec("random_reward", {}, n_arms=10, dim=5),
        n_steps=1000,
        n_runs=2,
    )

    result = ExperimentRunner(config).run()


# =============================================================================
# Run examples
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Example 1: Simple Comparison")
    print("=" * 60)
    example_simple_comparison()

    print("\n" + "=" * 60)
    print("Example 4: Builder Pattern")
    print("=" * 60)
    example_builder()
