# bandit_lib

A Python framework for implementing, testing, and comparing bandit algorithms -- from classical MAB to contextual linear bandits with clustering, non-stationary, and real-data support.

This repository is a monorepo with two Python distributions: `bandit-lib`, the
algorithm library, and [`bandit-docker-eval`](packages/bandit-docker-eval), its
independently versioned evaluation arena.

> **For fair, reproducible benchmarks, use the bundled
> [`bandit-docker-eval`](packages/bandit-docker-eval)** package
> (Docker-isolated arena + frozen contracts + pluggable agent registry).
> This repository is a monorepo: `bandit-lib` is the algorithm playground and
> `bandit-docker-eval` is its independently versioned evaluation harness.
> Install the `benchmark` extra and `bandit-lib` agents auto-register as
> baselines.

## Key Features

- **37 registered agents** across classical, clustering, and neural families
  (`bandit-lib list --agents` prints all of them; the tables below list the main ones)
- **3 environment categories**: MAB, Contextual Linear (with presets), and Real Data
  (MovieLens/Yelp/Last.fm/Amazon Reviews 2023/KuaiRec)
- **Non-stationary support**: smooth drift, abrupt change points, or stationary
- **Data pipeline** with SVD, PCA, NMF, and random projection decompositions
- **Five evaluation loops** across the monorepo: scalar `step`, legacy
  multi-arrival `round`, unique active `task_set`, repeated-arrival
  `event_batch`, and strict logged-feedback `replay` in the evaluation arena.
- **FrequencyArrival** model replicating empirical user traffic from logged datasets
- **Unified web app** at `localhost:8765` with docs, live controls, experiment runner,
  and an Arena report viewer with quality/time/memory Pareto plots
- **350+ tests** (plus 360+ for the arena), ruff linting, GitHub Actions CI (Python 3.9 / 3.11 / 3.12)

## Run an experiment in four commands

```bash
git clone https://github.com/zeyuzhangzyz/bandit-lib.git && cd bandit-lib
uv sync
uv run bandit-lib run configs/clustering_sphere.yaml --jobs 8
uv run bandit-lib report results/clustering_sphere --baseline linucb_ind --plot sphere.png
```

`configs/clustering_sphere.yaml` compares LinUCB (shared and per user), CLUB,
SCLUB, UniCLUB and LOCB on unit-sphere arms (d = 10, 40 candidates per round,
100 users in 10 clusters) under uniform and Zipf(1) arrivals, five seeds each;
it takes a few minutes on a laptop. `report` prints mean ± SE per setting,
the change against the baseline and the number of seeds where it is lower.

- Change the scale from the command line:
  `--set steps=1000000 env.params.n_users=1000 seeds=0-9`
- Rerunning the same command skips finished tasks; `--shard 1/4` splits the
  tasks across machines; `--dry-run` lists them.
- `*_released` agents (`club_released`, `sclub_released`, `unicorn_released`,
  `locb_released`, ...) choose the same arms as the authors' released code
  (checked in `tests/test_reference_parity.py`); the default agents follow the papers.
- `configs/campaign_example.yaml` documents every campaign field.

## Add your own agent, environment or metric

Keep your code in your own file; bandit-lib only imports it. Decorate the
classes and list the file under `plugins:` in a campaign:

```python
# my_methods.py
from bandit_lib import BaseBanditAgent, register_agent

@register_agent("my_agent")
class MyAgent(BaseBanditAgent):
    def __init__(self, n_arms, dim, n_users=1, alpha=1.0, seed=None): ...
    def select_arm(self, ctx): ...        # ctx.features (n_items, dim), ctx.user_id
    def update(self, ctx, action, reward): ...
    def reset(self): ...
```

```yaml
# campaign.yaml
plugins: [my_methods.py]
metrics: [regret, my_metric]
agents:
  my_agent: {alpha: 0.5}
  club: {}
```

```bash
uv run bandit-lib list --plugin my_methods.py     # check the new names are registered
uv run bandit-lib run campaign.yaml --jobs 8
uv run bandit-lib run campaign.yaml --set "metrics=[regret,time,my_metric]"
```

- `@register_environment("name")` on a `BaseEnvironment` subclass and
  `@register_tracker("name")` on a `BaseTracker` subclass work the same way.
  A tracker constructor may declare `checkpoints`, `agent`, `env` or `n_steps`
  and receives each one it declares; numbers in `get_results()` become final
  values that `report --metric name.key` tabulates.
- Constructor arguments are the parameters a campaign may set; `n_arms`, `dim`,
  `n_users` and `seed` are filled in by the framework. A misspelt parameter or
  metric name is an error, not silently ignored.
- The hash of the plugin code is part of every task id, so editing the plugin
  makes new tasks and leaves earlier results in place. `--plugin FILE` adds a
  plugin from the command line; an installed package can instead declare
  entry points in the groups `bandit.agents`, `bandit.environments` and
  `bandit.trackers`.
- A complete example (agent, environment, metric and campaign) is in
  [`examples/plugin/`](examples/plugin).

## Installation

The mainline development workflow uses one `uv` workspace. The frozen Docker
contracts remain isolated in the independently published
[`bandit-docker-eval`](packages/bandit-docker-eval) package.

```bash
uv sync
uv sync --extra dev
uv sync --extra dashboard
uv sync --extra benchmark
uv sync --extra data
uv sync --extra neural
uv sync --extra statistics
```

Equivalent `pip` commands still work:

```bash
pip install -e .            # runtime only (numpy, networkx, matplotlib, pyyaml)
pip install -e ".[dashboard]" # + flask (dashboard backend)
pip install -e ".[benchmark]" # + bandit-docker-eval arena
pip install -e ".[dev]"     # + pytest, pytest-cov, ruff
pip install -e ".[data]"    # + pandas and scikit-learn data utilities
pip install -e ".[neural]"  # + torch (for neural agents)
pip install -e ".[statistics]" # + scipy (significance tests)
```

NumPy support:

- mainline supports `numpy>=1.26,<3`
- the codebase is tested against NumPy 2 on a focused compatibility suite
- the frozen Docker eval `v1` interface is intentionally left on its existing setup

## Quick Start

```python
from bandit_lib import compare_agents

results = compare_agents(
    agent_names=["linucb", "club", "sclub"],
    env="clustering",
    n_steps=5000,
    n_runs=5,
)
```

```python
from bandit_lib import run_experiment

result = run_experiment(
    agents=["linucb", "ucb1", "egreedy", "thompson"],
    env="synthetic",
    n_steps=10000,
    n_runs=5,
    plot=False,
)
```

```python
from bandit_lib import ExperimentConfig, ExperimentRunner

config = ExperimentConfig.compare_agents(
    agents=["linucb", "ucb1"],
    env="synthetic",
    n_steps=5000,
    n_runs=3,
)
result = ExperimentRunner(config).run()
```

### Arena benchmarks and Pareto comparison

`bandit-docker-eval` writes both the ordinary benchmark report and a versioned
`arena_index.json`. One logical Arena contains only records with the same
dataset snapshot, reward semantics, interaction protocol, horizon, seeds,
evaluation contract, and resource limits. This prevents results from unrelated
settings from being placed on one leaderboard.

Current evaluation reports are self-describing. `meta.evaluation_spec` identifies
`simulation`, `semi_synthetic`, or `direct_replay` execution and separately records
the expected reward, observed feedback, candidate generation, regret comparator,
and availability of true cluster labels. `meta.stream_digests` verifies, per seed,
that compared agents received identical pre-action arrival and candidate streams;
`meta.provenance` records the available dataset/config/source/image identities.
Older reports remain readable and are explicitly labelled `legacy` rather than
having their semantics guessed. The report viewer displays these fields above the
Pareto plot and ordinary metric tables.

The configured run seed identifies a replicate. The runner deterministically
derives separate environment, arrival, agent, and schedule streams from it (plus a
replay-source stream in logged evaluation), so paired agents see the same problem
without sharing random state with it. Explicit component seeds still take priority;
the resolved plan is saved in `RunResult.component_seeds` and Arena
`meta.component_seeds`.

```yaml
output:
  dir: results
  filename: benchmark_report.json
  arena_filename: arena_index.json

docker:
  run_isolation: agent_seed  # one capped container per (setting, agent, seed)
  cpus: 2
  memory: 4g
  omp_num_threads: 1
```

Each record reports the primary quality metric, interaction time, algorithm
end-to-end time, and process peak RSS. The index computes quality–time,
quality–memory, and quality–time–memory Pareto frontiers. Local runs use the same
metrics but are marked `local_uncontrolled`; use isolated Docker records for
formal efficiency comparisons. Existing reports remain importable, and records
without memory measurements are excluded only from memory-aware frontiers.

```bash
bandit-eval benchmark --config packages/bandit-docker-eval/configs/docker_benchmark.yaml
bandit-eval arena --reports results --output results/arena_index.json
```

Open `http://127.0.0.1:8765/benchmark.html`, then load the Arena index to filter
by dataset, feedback type, interaction mode, and protocol. The chart uses the
primary quality metric on the vertical axis, selectable time or memory on the
horizontal axis, peak RSS as bubble size, and a distinct outline for the true
three-objective frontier.

## Positioning among open-source bandit libraries

This project is an academic baseline and evaluation library, not a replacement
for every bandit toolkit. Functional overlap is intentionally high for standard
baselines such as UCB1, epsilon-greedy, Thompson sampling, and LinUCB.

| Project | Main emphasis | Deliberate overlap | Main difference here |
|---|---|---|---|
| [MABWiser](https://github.com/fidelity/mabwiser) | Compact scikit-learn-style MAB/contextual API and parallel simulation | UCB1, TS, epsilon-greedy, LinUCB, neighborhood policies | This repository emphasizes clustered-user research agents, explicit feedback/arrival protocols, real-data environments, and a separately versioned evaluation arena. |
| [contextualbandits](https://github.com/david-cortes/contextualbandits) | Classifier-based contextual policies, batch/streaming fitting, and contextual OPE utilities | LinUCB/LinTS, UCB/TS/greedy families, rejection/DR evaluation | This repository uses a smaller common agent protocol but a broader multi-user task-set and environment protocol. |
| [SMPyBandits](https://github.com/SMPyBandits/SMPyBandits) | Very broad classical, non-stationary, and multi-player MAB simulation | Classical MAB policies, repeated simulation, timing and regret | This repository has fewer classical variants and focuses more on contextual recommendation, clustered users, delayed/budgeted feedback, and dataset-backed tasks. |
| [Open Bandit Pipeline](https://github.com/st-tech/zr-obp) | Logged-bandit datasets, off-policy learning, and a deep OPE estimator suite | Replay, IPS/SNIPS, DM/DR, synthetic and logged data | OBP remains substantially stronger for OPE methodology; this repository combines a smaller strict replay path with online simulation, task sets, Docker contracts, and Arena resource comparison. |
| [Vowpal Wabbit](https://github.com/VowpalWabbit/vowpal_wabbit) | High-performance online learning, contextual exploration, ADF/slates, and production use | Contextual exploration and IPS/DR-style evaluation | This repository favors readable Python research baselines and controlled experiment semantics rather than serving throughput or production online learning. |
| [RecSim](https://github.com/google-research/recsim) | Configurable user-state, choice-model, and sequential recommendation simulation | Multi-user recommendation simulation | RecSim models richer long-term user dynamics; this repository keeps the bandit abstraction simpler and concentrates on baseline comparability. |

This table compares capabilities, not source-code similarity. Algorithm names
and equations alone cannot support a meaningful clone percentage. A defensible
source-overlap number would require a separate file/commit-level provenance
audit; [`ACKNOWLEDGMENTS.md`](ACKNOWLEDGMENTS.md) records the projects and direct
reference implementations used during development.

The architectural policy is to learn from those projects without adopting any
one of them as this repository's internal API. Core task, interaction, feedback,
dataset-snapshot, and Arena contracts are designed and versioned here. External
implementations can be exposed as optional comparison adapters; direct ports, if
ever needed, must remain isolated, license-compatible, attributed, and tested.

### Round-mode (per-time-slot stochastic arrivals)

`RoundEvaluator` is the legacy user-participation compatibility loop. It
defers feedback to the round boundary by default, but it patches the historical
arrival interface and does not promise an atomic environment batch. New code
that needs arbitrary or concurrent task sets should use `TaskSetEvaluator`.

```python
from bandit_lib import (
    BernoulliUniform, ParticipationModel, RoundEvaluator,
    register_participation,
)
from bandit_lib.core.tracker import RegretTracker, RewardTracker, TimeTracker
from bandit_lib.envs.clustering import ClusteringBanditEnv
from bandit_lib.agents import AGENT_TABLE

env   = ClusteringBanditEnv(n_arms=8, dim=10, n_users=50, seed=0)
agent = AGENT_TABLE["linucb"](n_arms=8, dim=10, alpha=1.0)

# Built-in: every user independently with the same probability per slot.
participation = BernoulliUniform(n_users=50, p=0.1, seed=0)

result = RoundEvaluator(
    env=env, agent=agent, participation=participation,
    trackers=[RegretTracker(), RewardTracker(), TimeTracker()],
    update_at="round_end",        # feedback is deferred to the slot boundary
).run(n_rounds=2000)

print(result["regret"]["cumulative_regret"], result["round_meta"]["total_steps"])
```

Custom slot-arrival models register exactly like agents:

```python
import numpy as np

@register_participation("diurnal_pulse")
class DiurnalPulse(ParticipationModel):
    """Gaussian rush-hour: every user's p_t peaks at a configurable round."""
    def __init__(self, n_users, peak=500, sigma=80.0, base=0.05, amp=0.6, seed=None):
        super().__init__(n_users=n_users, seed=seed)
        self.peak, self.sigma, self.base, self.amp = peak, sigma, base, amp

    def next_round(self):
        self._round += 1
        p_t = self.base + self.amp * np.exp(-((self._round - self.peak) ** 2) / (2 * self.sigma ** 2))
        return np.where(self._rng.rand(self.n_users) < p_t)[0].tolist()
```

Available built-ins: `BernoulliUniform`, `BernoulliDistribution` (Beta /
Uniform / LogitNormal / TruncatedNormal), `EmpiricalFrequency` (calibrate
per-user `p_i` from the dataset's interaction counts). The same registry is
also wired into the docker harness, so a `register_participation()` block in
your package works against either install — including `--mode round
--participation-name <yours>` in the `bandit-eval` CLI when both packages are
installed.

### General task sets `S_t`

The task-set path separates three independently registered components:

```text
schedule (which tasks are active) -> environment (observations/outcomes)
                                  -> agent (actions/learning)
```

The same executor covers singleton sequential tasks, blocks of repeated tasks,
arbitrary subsets, and all-task concurrency. These are schedule choices rather
than evaluator branches:

```python
from bandit_lib import InteractionSpec, ScheduleSpec, run_experiment

result = run_experiment(
    agents=["linucb"],
    env="clustering",
    env_params={"n_users": 4},
    n_steps=3,  # logical task-set rounds
    n_runs=1,
    plot=False,
    interaction=InteractionSpec(
        schedule=ScheduleSpec(
            "scripted",
            {"task_sets": [[0], [1, 2], [0, 1, 2, 3]]},
        ),
        decision_barrier="task_set",
        feedback_release="task_set_end",
        feedback_policy={
            "delivery": {"kind": "periodic", "period": 2},
            "observation": {"kind": "budgeted", "budget": 100},
        },
        require_native_batch=True,
    ),
)
```

Built-in schedules are `sequential` (`rounds_per_task > 1` gives blocks),
`scripted`, `all_tasks`/`concurrent`, and the legacy Bernoulli/empirical
participation models. Custom environments register with
`register_environment`, expose their task space via `task_ids` or
`problem_spec`, `n_tasks`, or `n_users`, and implement `reset`,
`prepare_task_set`, and `resolve_task_set`. Custom schedules use
`register_task_schedule`. Published plugins can use the neutral entry-point
groups `bandit.agents`, `bandit.environments`, and `bandit.task_schedules`;
the historical `bandit_lib.*` groups remain supported.
An explicit `interaction: {}` in serialized configuration enables this path
and defaults to the `sequential` schedule.

`decision_barrier="task_set"` requires the atomic environment protocol.
Scalar legacy environments can opt into the explicitly reported compatibility
path with `decision_barrier="event"`; `require_native_batch=True` rejects all
environment compatibility downgrades. `task_set_meta.selection_api` and
`feedback_api` show whether the agent used batch APIs or scalar fallbacks.
`native_task_set_environment` means the environment preserves the requested
task-set protocol; it does not claim that an algorithm implementation is
vectorized. Use `agent_batch_selection`, `agent_batch_feedback`, and
`execution_path` to distinguish those capabilities. Schedule parameters may
not replace the environment-owned `n_tasks`, `task_ids`, or framework seed.

Feedback acquisition and delivery are independent. Delivery can be per event,
at each task-set end, or in one unified release every `K` logical rounds.
Observation can acquire all outcomes, only outcomes in every `K`-th round, or
stop after a global budget. The historical `feedback_release` field remains a
compact alias when no `feedback_policy` is supplied; reports always include the
resolved policy plus observed, released, pending, and feedback-cost counts.
There is no per-event random-delay model and no implicit horizon drain: feedback
whose periodic due round lies beyond the horizon remains explicitly pending.

The evaluator detects true batch overrides once and dispatches directly to
them. Agents that only implement scalar `select_arm`/`update` remain compatible
without paying for inherited batch-wrapper allocations. This does not change
task order, feedback barriers, or random-number consumption.

### Repeated arrivals in an event batch

`TaskSet` is a mathematical active set and therefore keeps unique task ids. For
traffic in which one user may arrive more than once in the same time slot, use
`EventBatch`: every occurrence has a unique `event_id`, while its `task_id` may
repeat. Arrival multiplicity and feedback cadence are configured independently.

```python
from bandit_lib import EventInteractionSpec, ScheduleSpec, run_experiment

result = run_experiment(
    agents=["linucb_ind"],
    env="clustering",
    n_arms=5,
    dim=8,
    env_params={
        "n_users": 20,
        "n_clusters": 4,
        "total_arms": 50,
    },
    n_steps=100,  # logical slots when n_slots is omitted
    n_runs=1,
    plot=False,
    interaction=EventInteractionSpec(
        schedule=ScheduleSpec(
            "iid_with_replacement",
            {"arrival_count": {"kind": "poisson", "rate": 4.0}},
        ),
        decision_barrier="slot",
        within_batch_policy="pending_aware",
        feedback_trigger={"kind": "every_slots", "period": 5},
    ),
)
```

The built-in arrival-count models are fixed, inclusive discrete uniform, and
Poisson; an optional `probabilities` vector gives each task/user its own arrival
probability. `decision_barrier="slot"` prepares all contexts and fixes all actions
before resolving the slot; `"event"` is sequential and may let released feedback
affect a later arrival in the same slot. Feedback can be released every `K`
slots or every `M` arrival events. Periodic/budgeted observation still controls
whether an outcome is acquired at all, so feedback cost is distinct from delay.

Under the slot decision barrier, `within_batch_policy="frozen"` gives every
action the same learned state at the slot boundary. `"pending_aware"` commits
each selected action before choosing the next one, allowing exposure counters or
a separate planning covariance to change without exposing reward. Under the
event barrier, any feedback whose event trigger is due may independently update
the learned state before the next event. The built-in disjoint, global, and
per-user LinUCB agents implement the pending planning contract; custom agents opt
in with `record_pending_decisions()` and `resolve_pending_decisions()`. The
evaluator optionally passes `observed=True` after delivered feedback, while
retaining compatibility with the original one-argument resolve hook. Feedback is
routed by `event_id`. There is no implicit horizon drain or per-event random
delay model.

All six built-in environments expose both the atomic task-set protocol and the
direct native event-batch protocol. MAB supports global or per-user arm means,
Synthetic Linear supports global or per-user theta, and Bandit Dataset supports
dataset-event, global, or per-user reward vectors. Third-party environments that
only implement atomic task sets still use the explicit compatibility adapter.

For regular frozen `B x K x d` batches, the three LinUCB variants use bounded-
memory NumPy scoring and aggregate released feedback through `X.T @ X` and
`X.T @ y`. CLUB and SCLUB reuse one posterior factorization per current cluster
for frozen selection. Their feedback, graph checks, split, and merge operations
remain sequential in event order, so this optimization does not redefine the
published algorithms or their structure-update clock. Irregular action masks or
feature shapes fall back to the scalar reference path; no GPU implementation is
implied.

The regular linear-algebra kernels are public and algorithm-neutral. Custom
agents can import bounded context chunking, dense packing, shared/row-wise/grouped
UCB scoring, selected-feature extraction, and batch posterior updates without
changing an evaluator protocol or inheriting CLUB/SCLUB:

```python
from bandit_lib.agents.linear_batch import (
    context_chunks,
    dense_feature_batch,
    grouped_ucb_actions,
)
```

`grouped_ucb_actions` accepts an integer posterior index per context, so the same
kernel can group by user, cluster, neighbor pool, or another agent-owned identity.
The agent remains responsible for defining those identities and for preserving or
declaring its feedback and structure-update semantics.

### Dynamic candidate menus

`ArmContext` supports two unambiguous candidate representations:

- A prefiltered `K x d` feature table omits `meta["available_actions"]` and uses
  local action ids `0, ..., K-1`.
- A legacy fixed/global action table keeps all configured rows and supplies an
  ordered `meta["available_actions"]` subset. The agent returns those global row
  ids; the subset order defines deterministic tie-breaking.

Do not attach global action ids to an already prefiltered table. Empty, duplicate,
boolean, non-integer, negative, and out-of-range masks are rejected. Selection,
pending-decision recording, environment action validation, `opt_action`,
`opt_reward`, and `mean_arm_reward` all use the same candidate set. Packed linear
and CLUB/SCLUB selection falls back to the scalar reference path when a mask is
present, preserving the same mapping. If a `Decision` includes probabilities for
a full-table mask, unavailable rows have probability zero; a prefiltered menu uses
a local length-`K` vector.

The single-menu linear kernels are public alongside the packed kernels:

```python
from bandit_lib.agents.linear_batch import (
    single_disjoint_ucb_action,
    single_ucb_action,
)
```

### Decisions and propensities

`select_arm(context) -> int` remains the minimal agent API. Policies that know
their sampling distribution can additionally return a `Decision` from
`select_decision`, or a sequence of decisions from `select_decisions`:

```python
from bandit_lib import Decision

def select_decision(self, context):
    probabilities = self.policy_distribution(context)
    action = self.rng.choice(len(probabilities), p=probabilities)
    return Decision(action=action, probabilities=probabilities)
```

The probability vector is validated, copied, and stored read-only. Its selected
value is the interaction propensity used by replay/OPE; deterministic and legacy
agents may omit it. `Interaction` retains both the compatibility `action` field
and the full `decision`. The built-in epsilon-greedy baseline exposes its exact
distribution while preserving its historical sampling semantics.

## Environments

The dashboard groups all settings into **3 environment categories**. The Python API preserves backward-compatible env keys (`synthetic`, `clustering`, `heterogeneous`) that map to the same underlying contextual linear model with different parameter presets.

| Dashboard Tab | API env keys | Description |
|---|---|---|
| **MAB** | `mab` | Reward-only stochastic multi-armed bandit with global or per-user arm means. |
| **Contextual Linear** | `synthetic`, `clustering`, `heterogeneous` | Linear reward models with global, per-user, clustered-user, or heterogeneous-item structure. Supports non-stationary drift. |
| **Real Data** | `real_data`, `bandit_dataset` | User-item matrix/lookup simulation or official-style sequential bandit datasets. `real_data` receives a `DataBundle` through Python or the web dashboard. |

### Contextual Linear Presets

All three presets share the same reward model; they differ in user structure and item pool configuration.

| Preset | API key | Users | Item pool | Description |
|---|---|---|---|---|
| **Single User** | `synthetic` | 1 | shared context | Standard contextual bandit with per-arm theta |
| **Clustering** | `clustering` | multi-user | dynamic pool | Users share theta within latent clusters |
| **Heterogeneous** | `heterogeneous` | multi-user | clustered pool | Both users and items have latent cluster structure |
| **Custom** | (dashboard only) | configurable | configurable | Unlock all parameters for manual tuning |

The web dashboard exposes a preset selector that applies these configurations and shows/hides relevant controls (user count, cluster count, item pool size, arrival model, drift type) based on the selected preset.

### Synthetic geometry and candidate menus

User parameters and item/context vectors are configured independently through
`theta_distribution` and `item_distribution`. In addition to the historical
generators, two explicit bias-augmented geometries are available:

- `augmented_unit_sphere`: sample \(v\in\mathbb{R}^{d-1}\) uniformly on the unit
  sphere and expose \((v,1)/\sqrt{2}\);
- `augmented_unit_ball`: sample \(v\) uniformly by volume from the unit ball and
  expose \((v,1)/\sqrt{2}\).

Here `dim=d` is the final dimension seen by the algorithm. The ball sampler keeps
its random radius; it is not normalized back onto the sphere. When both theta and
arms use either augmented geometry with unit scale,

\[
\theta^\top x = \frac{1 + v^\top z}{2}\in[0,1].
\]

`ClusteringBanditEnv(candidate_policy="fixed_pool")` samples each menu from one
persistent item pool. `candidate_policy="fresh"` instead generates an independent
menu for every interaction; its `item_indices` are menu-local positions and
`candidate_ids` are deterministic interaction-unique identities for feedback
routing. `get_ground_truth()["arm_pool"]` is `None`. The dashboard exposes this
choice and visualizes a fresh menu without pretending that it belongs to a global
catalog.

```python
from bandit_lib.envs.clustering import ClusteringBanditEnv

env = ClusteringBanditEnv(
    n_users=50,
    n_clusters=5,
    n_arms=25,
    dim=10,
    theta_distribution="augmented_unit_ball",
    item_distribution="augmented_unit_sphere",
    candidate_policy="fresh",
    noise_std=0.1,
    seed=0,
)
```

Regret trackers use the selected arm's conditional mean (`mean_reward` or
`expected_reward`) when available. Binary samples and continuous observation
noise therefore affect learning, but do not directly contaminate pseudo-regret.

## Agents

### Classical

| Agent | Key | Paper |
|---|---|---|
| Linear UCB | `linucb` | Li et al., WWW 2010 |
| UCB1 | `ucb1` | Auer et al., 2002 |
| Epsilon-Greedy | `egreedy` | Sutton & Barto |
| Thompson Sampling | `thompson` | Thompson, 1933 |

### Periodic offline

| Agent | Key | Description |
|---|---|---|
| Periodic Offline Route | `periodic_offline` | Frozen empirical task-item routing table, rebuilt after each feedback cycle |

This baseline stages released feedback as task-item, item, task, and global
sufficient statistics. Every `update_interval` **released interactions**, it
atomically publishes a new routing table; decisions between publications use the
previous table. Unseen routes fall back from item mean to task mean, global mean,
and finally `prior_reward`. Stable item IDs are read from
`context.meta["item_indices"]`; environments without them use local arm indices.

The agent's refit cadence is independent of the environment's feedback-delivery
cadence. A feedback batch is indivisible: if one batch crosses a refit boundary,
the table is published once after the full batch. This is an offline-style batch
policy baseline, not propensity-aware logged-policy evaluation; use the arena's
`replay` mode for the latter.

### Clustering

| Agent | Key | Paper | Released-code preset |
|---|---|---|---|
| CLUB | `club` | Gentile et al., ICML 2014 | `club_released` |
| LC-CLUB-U | `lc_club_u` | Zhang et al., ICLR 2027 | -- |
| LC-CLUB-L | `lc_club_l` | Zhang et al., ICLR 2027 | -- |
| Phase-LC-CLUB-L | `phase_lc_club_l` | Zhang et al., ICLR 2027 | -- |
| SCLUB | `sclub` | Li, Chen, Li & Leung, IJCAI 2019 | `sclub_released` |
| COFIBA | `cofiba` | Li, Karatzoglou & Gentile, SIGIR 2016 | -- |
| LOCB | `locb` | Ban & He, WWW 2021 | `locb_released` |
| UniCorn (UniCLUB) | `unicorn` | Li et al., ICLR 2025 | `unicorn_released` |
| UniSCorn (UniSCLUB) | `uniscorn` | Li et al., ICLR 2025 | `uniscorn_released` |

### Local certification

In [LC-CLUB](https://openreview.net/forum?id=OTn4LX7KlD), users join a sharing graph
once their own sample count reaches a threshold. An admitted user pools their own
history and those of their direct neighbors. Users two hops apart may have different
pools, so the graph is available as `agent.inner.neighbors` instead of cluster IDs.

```bash
uv run bandit-lib run configs/lc_club.yaml --jobs 4
uv run bandit-lib report results/lc_club --baseline linucb_ind
```

- `lc_club_u` explores uniformly before certification. `lc_club_l` runs a private
  LinUCB. Both require a positive `gap` lower bound on cluster separation.
- `phase_lc_club_l` starts with a gap guess of twice `norm_bound`, refines it by a
  factor of √2 and rebuilds the graph at each stage. Stage lengths grow by 8.
  Personal histories persist. This method takes no gap input.
- All three use the paper's empirical Eq. (12), with ridge 1. Set `lambda_proxy`
  for your context distribution (the default 0.05 is half the minimum second
  moment eigenvalue on the 10-dimensional unit sphere). `noise_bound` and
  `norm_bound` default to 1, and `coefficient` defaults to 0.5. The L variants
  use the configured `n_arms` as K for certification even with a filtered menu.

The [example](configs/lc_club.yaml) uses a small synthetic environment. Its
`linucb_ind` baseline has a constant exploration coefficient, while LC-CLUB uses
a time-dependent width. The paper uses its own streams, fixed centers, baselines
and 100M-round protocol. For sequential comparisons the clock advances on each
feedback update. Delayed feedback and frozen batches change the protocol.

### Fidelity to the reference code

Each clustering baseline was compared round by round with the authors'
released code on shared contexts, rewards, arrivals and exploration draws.

- **Defaults follow the papers.** Every linear agent uses the UCB width
  `alpha * sqrt(x'M^-1x)` and compares raw estimates in its edge tests.
- **`*_released` presets follow the released code.** They choose the same arm
  as that code in every round (`tests/test_reference_parity.py`, recorded from
  the code released with UniCLUB and from github.com/banyikun/LOCB). That code
  uses the quadratic width `alpha * x'M^-1x` (`sqrt_width: false`); its CLUB and
  UniCorn also compare unit-normalised estimates (`normalize_theta: true`), and
  LOCB has three further behaviours (`released_code: true`). The presets
  `linucb_ind_released` and `linucb_global_released` do the same for the LinUCB
  baselines of that code.
- **Choices to know when comparing with published numbers:**
  - CLUB never tests an edge to a user without observations, as in both
    released codes; the paper assigns such a user the width of one observation.
  - SCLUB follows the copy released with UniCLUB (normalised estimates, per-user
    frequency test, checks reset per phase), not the SCLUB authors' code, which
    resets its checks every round.
  - UniCorn and UniSCorn switch from uniform exploration to exploitation when
    every user's radius is below `distances / 4`, so the switch waits for the
    rarest user, as in the released code.
  - LOCB draws its seed users without replacement; the released code draws with
    replacement and can repeat a seed.
  - COFIBA starts from complete user and item graphs; the authors' code
    (which does not run as published) starts from sparse random graphs.

### Neural

| Agent | Key | Paper |
|---|---|---|
| Neural UCB | `neural_ucb` | Zhou et al., ICML 2020 |
| EE-Net | `eenet` | Ban et al., ICLR 2022 |
| Neural TS | `neural_ts` | Zhang et al., ICLR 2021 |
| Neural Epsilon-Greedy | `neural_epsilon` | -- |
| CNN UCB | `cnn_ucb` | Ban et al., 2021 |
| CNN TS | `cnn_ts` | Ban et al., 2021 |
| CNN Epsilon-Greedy | `cnn_epsilon` | -- |

The neural agents follow the reference repositories listed in
`ACKNOWLEDGMENTS.md` (NeuralUCB and its CNN variant: github.com/banyikun/CNN-UCB;
EE-Net: github.com/banyikun/EE-Net-ICLR-2022); `tests/test_neural_reference_parity.py`
pins them to the reference code's arms. Two differences are deliberate:
NeuralTS and CNN-TS update the diagonal design elementwise (the reference adds
||g||^2 to every diagonal entry), and all neural agents retrain every
`train_every` rounds, while the reference scripts retrain every 10 rounds early
in the run and every 100 rounds later.

## Non-stationary Support

The contextual linear environment supports three drift modes via the `drift_type` parameter:

| Mode | Behaviour |
|---|---|
| `none` | Stationary (default). Theta vectors are fixed. |
| `smooth` | Brownian drift. Each step adds Gaussian noise scaled by `drift_rate` to theta. |
| `abrupt` | Piecewise-stationary. At each step, theta is fully re-sampled with probability `drift_rate`. |

```python
run_experiment(
    agents=["linucb", "thompson"],
    env="synthetic",
    env_params={"drift_type": "smooth", "drift_rate": 0.01},
    n_steps=10000,
)
```

## Data Pipeline

### From Logged Data to Bandit Features

MovieLens, Yelp, Last.fm, Amazon Reviews 2023, and KuaiRec enter the library
through the same interaction schema: `(user_id, item_id, reward)` plus an
optional timestamp. The common
preparation path remaps IDs, applies a converged bipartite k-core, creates a
per-user train/evaluation split, and fits user/item factors on training rows
only. If timestamps are present, `split="auto"` holds out each user's latest
events; otherwise it uses a seeded per-user random split.

```python
from bandit_lib.data import (
    load_amazon_reviews_2023,
    load_kuairec,
    load_lastfm_2k,
    prepare_recommendation_data,
)

# Accepts either <root>/lastfm/user_artists.dat or the dataset folder.
lastfm = load_lastfm_2k(
    "data/raw",
    dim=20,
    k_core=5,
    feedback_type="continuous",  # log-count in [0, 1]; or "binary"
)

# One official Amazon Reviews 2023 category (.jsonl or .jsonl.gz).
amazon = load_amazon_reviews_2023(
    "data/raw",
    category="All_Beauty",
    feedback_type="binary",      # rating >= 4; continuous maps 1--5 to [0, 1]
)

# KuaiRec's nearly complete small matrix; big_matrix.csv is also supported.
kuairec = load_kuairec(
    "data/raw",
    matrix="small",
    feedback_type="continuous",  # clip(watch_ratio / 2, 0, 1)
)

# General recommendation logs may use arbitrary raw string or integer IDs.
prepared = prepare_recommendation_data(
    user_ids,
    item_ids,
    rewards,
    timestamps=timestamps,       # optional
    dim=20,
    min_user_interactions=5,
    min_item_interactions=5,
)
```

Both new loaders preserve timestamps, use a chronological per-user holdout, and
fit latent factors on training rows only. `max_interactions` is available for
small parsing/debugging samples; it is not a statistically representative
subsampling method. Download files from the official
[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/main.html) and
[KuaiRec](https://github.com/chongminggao/KuaiRec) pages; the library does not
silently download or redistribute them. `scripts/download_raw_datasets.py`
fetches the files from the official sources on request, and
[`docs/DATA.md`](docs/DATA.md) documents every processing step from the raw
files to the bandit features, with each dataset's terms of use.

MovieLens CSV and LOCB-style MovieLens/Yelp arrays remain supported. The tracked
`scripts/prepare_raw_datasets.py` entry point remains available for its historical
layout. For distributable data, use the tiered snapshot builder:

```bash
uv sync --extra data
uv run python scripts/prepare_recommendation_snapshots.py \
  --raw-root data/raw \
  --output data/processed/snapshots-v1 \
  --datasets movielens yelp lastfm kuairec \
  --user-tiers 1000 10000 100000
```

The builder streams/chunks raw files, applies a source-level k-core, creates
nested active-user tiers, uses a chronological per-user split when timestamps
exist, and fits factors on training rows only. Published interactions use three
columnar arrays (`uint32` user/item ids and `float32` rewards), so a nominal
100k-user snapshot remains a sparse interaction table rather than a dense
100k × 100k matrix. Each ZIP has a SHA-256 checksum in `manifest.json`.

Validate a complete release independently before publishing it. This recomputes
every SHA-256, checks every ZIP CRC, loads every snapshot, and writes a compact
`validation.json` report:

```bash
uv run python scripts/validate_recommendation_snapshots.py \
  --root data/processed/snapshots-v1 \
  --output data/processed/snapshots-v1/validation.json
```

Users can fetch only processed data. Requests between tiers select the smallest
larger artifact and then deterministically sample the exact user count; for
example, 5k uses the 10k tier and 50k uses the 100k tier:

```bash
uv run python scripts/fetch_recommendation_snapshot.py \
  --manifest https://example.org/bandit-data/v1/manifest.json \
  --dataset movielens --variant ml-32m --users 5000 \
  --output data/processed
```

The manifest URL is supplied by the snapshot publisher. The repository does not
silently download raw sources or commit generated matrices.

Ordinary recommendation logs support controlled `lookup`, `linear`, and
`matrix` environments. They are not true logged-bandit replay: unbiased replay
or IPS/SNIPS/DR additionally requires the historical candidate set, logged
action, and behavior propensity for every event.

The resulting user/item factors define the representation available to a
contextual bandit. Different factorization or content models can therefore
change the task as well as the measured algorithm performance.

### Representation fit diagnostics

The snapshot's configured dimension (currently 20 in v1) is an environment
choice, not evidence that 20 factors best predict real feedback. The tracked
diagnostic sweeps a nested train-only randomized-SVD path, carves model-selection
validation rows only from the snapshot training partition, and leaves the
original evaluation rows untouched. Fit and validation are disjoint both by row
and by `(user, item)` matrix entry; repeated entries must be coalesced before the
diagnostic runs:

```bash
uv run python scripts/analyze_recommendation_fit.py \
  --snapshot data/processed/snapshots-v1/snapshots/movielens__ml-32m__continuous__u1000 \
  --output outputs/fit/movielens-continuous-u1000 \
  --dimensions 4 8 16 20 32 64
```

It writes JSON/CSV plus a four-panel figure comparing sparse training-matrix
energy, model-selection validation R², RMSE/MAE, macro-user RMSE, and float32
model size. `--neural` adds an independent neural-matrix-factorization diagnostic
at explicitly selected dimensions: randomly initialized trainable user and item
embeddings `u, v ∈ R^d` are optimized end to end, and a small MLP receives only
their concatenation `[u, v]`. It does not initialize from or reuse the SVD factors.
The default uses the complete inner-training and model-selection partitions so
tail user/item embeddings are not left random by an implicit sample cap; explicit
caps remain available for smoke tests. This comparator is a representation
diagnostic, not NeuralUCB and not an online benchmark result.

For cold-start validation, use the block diagnostic. It partitions only the
snapshot training matrix as

```text
                 core items     held-out items
core users            A              B
held-out users         C              D
```

The model is fitted on `A` alone. An `A` factorization cannot predict all of `B`
or `C` directly because the held-out item/user factors do not yet exist. The
diagnostic therefore divides `B` by held-out item and `C` by held-out user into
support/query rows: support estimates only the new factor, and query measures
one-sided cold-start error. `D` is never fitted; when timestamps exist, it is
scored only after both corresponding support histories. All six roles are
row- and pair-disjoint, and the snapshot's original final evaluation rows remain
untouched.

```bash
uv run --extra neural python scripts/analyze_recommendation_block_fit.py \
  --snapshot data/processed/snapshots-v1/snapshots/movielens__ml-32m__continuous__u1000 \
  --output outputs/fit/movielens-block-u1000 \
  --dimensions 4 8 16 32 --holdout-user-ratio 0.2 --holdout-item-ratio 0.2 \
  --support-ratio 0.5 --min-support 2 --seed 42 --neural --device cuda
```

The linear path is an observed-only dot-product factorization with only two
learned tables, `U` and `V`:

```text
prediction(user, item) = U[user] · V[item]
```

It streams only interaction triples from `A`; an absent `(user, item)` entry is never
materialized as zero and contributes neither reconstruction loss nor
regularization. SparseAdam updates only user/item rows touched by the current
batch, explicit L2 regularizes those rows, and ridge regression estimates new
factors from B/C support. Three optional learned-ID comparators use the same A and
support rows: `concat_mlp` preserves the original `[u, v]` MLP; `bias_dot` adds a
global mean plus user/item biases to the dot model; and `residual_neumf` contains
the bias-dot score and adds a shared residual network over
`[u, v, u * v, abs(u - v)]`. The residual branch is zero-initialized and may use a
dot/bias pretraining phase. Structured models ridge-initialize unseen factors and
biases from B/C support before smaller-batch AdamW adaptation. Reports include A
fit RMSE, B/C support RMSE, and optimizer-step counts so optimization failure is
distinguished from low-support identifiability. The second wrapper compares
`bias_dot` against `residual_neumf`; it does not assume that any improvement comes
from non-linearity unless the residual model also beats the bias-dot ablation. On
CUDA, interaction tensors remain on device and larger core batches avoid
per-mini-batch NumPy-to-Torch copies. Both tracked GPU wrappers are formal
experiment scripts; inspect their data, dimensions, resource use, output, and
overwrite policy before launching either one.

In the first seed-42 MovieLens continuous 1k pilot, the best mean B/C/D RMSE was
0.184051 for pure U/V, 0.179906 for `bias_dot`, and 0.180299 for
`residual_neumf`. This is evidence for bias terms and ridge-initialized fold-in,
not for a nonlinear advantage: the residual model was 0.22% worse than matched
bias-dot. Larger dimensions lowered A/support error while worsening new-item query
error, so this one-seed result remains provisional pending support-stratified and
multi-seed validation.

[PAK-UCB](https://arxiv.org/abs/2410.13287) is also a different object: it learns
one kernel-ridge reward function and uncertainty estimate per fixed arm. Its
[reference implementation](https://github.com/yannxiaoyanhu/dgm-online-select)
supports polynomial/RBF kernels and can expose non-linearity when the same context
is shared by a small stable arm set, but it is not a substitute for the SVD
reconstruction model in a dynamic candidate catalog with tens of thousands of
items. RFF-UCB approximates the per-arm RBF kernel with fixed random Fourier
features when that fixed-arm protocol applies.

```
Raw interactions          Decomposition           Bandit loop
┌─────────────┐    ┌──────────────────┐    ┌─────────────────┐
│ user × item │───>│ SVD / PCA / NMF  │───>│ theta^T x + eps │
│ rating matrix│    │ → user features  │    │ select arm      │
│              │    │ → item features  │    │ observe reward   │
└─────────────┘    └──────────────────┘    └─────────────────┘
     representation used by the online environment
```

### Decomposition Methods

Each method is a different collaborative filtering approach to extract latent features:

| Method | Key | CF Interpretation | When to use |
|---|---|---|---|
| Truncated SVD | `svd_reduce` | Spectral approximation of the sparse, zero-filled interaction matrix (not observed-only Funk SVD) | Fast representation baseline; validate before using it as a reward predictor |
| PCA | `pca_reduce` | Centered SVD, optional whitening | When features need zero-mean alignment |
| NMF | `nmf_reduce` | Parts-based factorization (Lee & Seung 2001) | When non-negative, interpretable factors are preferred |
| Random Projection | `random_projection` | Johnson-Lindenstrauss dimensionality reduction | Fast approximate; preserves distances |
| (Direct replay) | `precomputed` | Use pre-extracted features as-is | When features are already high quality (e.g. from a strong model) |

The `decompose_interactions` transform re-derives user/item features directly from the interaction matrix. For pre-processed `.npy` files (LOCB format), use `precomputed` mode to skip re-decomposition.

**To improve bandit performance on real data**: use a stronger offline model to produce better features before running the bandit loop. The dashboard's "Feature mode" toggle lets you compare `precomputed` (original SVD) vs re-decomposition with different methods.

### Pipeline API

```python
from bandit_lib.data import DataPipeline

pipe = DataPipeline("movielens_npy", data_dir="LOCB/")
pipe.add_transform("normalize")
pipe.add_transform("svd_reduce", target_dim=20)
pipe.add_transform("binarize", threshold=4.0)
pipe.add_transform("subsample_users", n_users=50)
bundle = pipe.run()
```

### Arrival Models

| Model | Key | Description |
|---|---|---|
| Uniform | `uniform` | Each user equally likely each round. |
| Frequency | `frequency` | Arrival proportional to interaction counts from real data. |
| Zipf | `zipf` | Power-law: a few users appear far more often. |
| Round Robin | `round_robin` | Deterministic cycling through users. |
| Periodic | `periodic` | Block-pattern with leak probability. |
| Bursty | `bursty` | Random user becomes "hot" for a burst. |

## Web Dashboard

```bash
python scripts/run_web_dashboard.py              # http://127.0.0.1:8765
python scripts/run_web_dashboard.py --port 9000   # custom port
```

The unified site provides:

- **3 environment tabs**: MAB, Contextual Linear, Real Data
- **Preset selector** for contextual environments (single_user / clustering / heterogeneous / custom)
- **Conditional controls** that show/hide based on selected preset and drift type
- **Live visualizations**: theta geometry, item-pool geometry, reward distributions, similarity heatmaps
- **Data pipeline inspector** with per-stage statistics
- **Experiment runner** with streamed progress and saved local runs
- **Chinese/English evaluation report viewer** for individual `bandit-eval`
  reports, Arena indexes, and complete framework-connectivity matrices, with an
  example Arena, metric definitions, protocol filters, Pareto views,
  protocol-path inspection, and Reward/Regret/CTR/NDCG/feedback comparisons

Open `http://127.0.0.1:8765/benchmark.html` to inspect a Docker evaluation
report. The viewer runs entirely in the browser and accepts an `arena_index.json`,
individual `benchmark_report.json`, or `framework_smoke_summary.json` by drag-and-drop.
Click **Example report / 示例报告** to inspect the expected report structure;
missing metrics are rendered as not applicable rather than numeric zero.

## CLI

```bash
bandit-lib list --agents                 # list available agents
bandit-lib list --envs                   # list available environments
bandit-lib info linucb                   # show agent parameters

bandit-lib run --agents linucb ucb1 --env synthetic --steps 5000 --runs 5
bandit-lib compare linucb club sclub --env clustering --steps 5000
bandit-lib ablation linucb alpha 0.1 0.5 1.0 2.0 --env synthetic
bandit-lib explore --agents linucb ucb1 egreedy thompson --env synthetic --steps 2000
```

### Experiment campaigns from one file

For a series of experiments, describe them in one YAML (or JSON) file and let
`run` expand it into tasks, one per (setting, agent, seed):

```yaml
name: club-vs-linucb
steps: 20000
seeds: 0-9                    # "0-9", [1, 5, 9], or an int n meaning 0..n-1
env:
  name: clustering
  n_arms: 25
  dim: 10
  params: {n_users: 100, n_clusters: 5}
agents:                       # label: parameters ("agent:" picks the registry name)
  linucb: {}
  club: {}
  sclub: {alpha: 0.5}
sweep:                        # dotted path: values; Cartesian product
  env.params.arrival: [uniform, zipf]
  agents.club.alpha_cluster: [1.0, 1.75]
```

```bash
bandit-lib run exp.yaml --dry-run              # list the tasks, run nothing
bandit-lib run exp.yaml --jobs 8               # run; finished tasks are skipped
bandit-lib run exp.yaml --set steps=1e5 env.params.n_users=1000
bandit-lib run exp.yaml --shard 3/20           # 1/20 of the tasks, e.g. per Slurm array task
bandit-lib report results/club-vs-linucb --baseline linucb --csv table.csv --plot curves.png
```

- Each task writes `results/<name>/tasks/<id>.json` with the final metrics, the
  cumulative curves at `curve_points` rounds (`curve_spacing: linear` or `log`),
  the derived component seeds and the code version. Runs record only a running
  sum and its values at those rounds, so memory does not grow with `steps`; the
  recorded values equal the cumulative sums of the per-step values. The id is a hash of everything that determines the result, so an
  interrupted campaign resumes where it stopped, shards never overlap, and
  changing a parameter creates new tasks instead of overwriting old ones.
- Agents compared in one setting and seed receive the same environment and
  arrival streams, so `report --baseline` gives paired changes (mean change and
  the number of seeds where the agent is lower).
- Parameter names are checked against each agent's declared schema and each
  environment's constructor before anything runs, so a misspelt name is an
  error, not a silently ignored setting.
- `report` uses the tasks of the specification run last; records from earlier
  parameters stay on disk but are not mixed in.

See `configs/campaign_example.yaml` for a runnable example.

## Testing

```bash
uv run python -m pytest tests/ -q
uv run python -m pytest packages/bandit-docker-eval/tests/ -q
```

The monorepo currently runs 273 library/integration tests and 358 arena tests,
plus subtests. No network access or secrets are required by the test suites.

CI runs on every push/PR via GitHub Actions across Python 3.9, 3.11, and 3.12 with ruff linting and pytest + coverage.

## Architecture

```
bandit-lib/
├── src/bandit_lib/
│   ├── agents/                 # Algorithm implementations
│   ├── core/                   # Shared abstractions and DTOs
│   ├── envs/                   # Exploratory environments and schedules
│   ├── evaluation/             # Local evaluators and compatibility exports
│   ├── experiment/             # Runner, config, registry, ablations
│   └── dashboard/app.py        # Canonical Flask/SSE web backend
├── packages/bandit-docker-eval/
│   ├── src/bandit_docker_eval/ # Canonical arena and report producer
│   ├── docker/                 # Current and frozen Docker contracts
│   ├── configs/                # Reproducible benchmark configurations
│   └── tests/                  # Arena semantics and smoke matrix
├── docs/web/                   # Docs, explorer, runner, report viewer
├── scripts/                    # Dashboard and profiling entry points
├── tests/                      # Library and cross-package integration tests
├── pyproject.toml              # Root package and uv workspace
└── uv.lock                     # Shared dependency lock
```

## Acknowledgments

This project builds on code, datasets, and ideas from many open-source bandit projects and research groups. See [`ACKNOWLEDGMENTS.md`](ACKNOWLEDGMENTS.md) for the full list, including references to the original algorithm implementations, dataset providers, and related frameworks.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for environment setup, how to add a new agent or environment, and the PR checklist.

## License

MIT -- see [`LICENSE`](LICENSE).
