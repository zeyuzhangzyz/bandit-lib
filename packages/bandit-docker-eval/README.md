# bandit-docker-eval

[![CI](https://github.com/zeyuzhangzyz/bandit-lib/actions/workflows/ci.yml/badge.svg)](https://github.com/zeyuzhangzyz/bandit-lib/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Docker-based **arena** for contextual bandit algorithms.

This distribution is maintained inside the canonical
[`bandit-lib` monorepo](https://github.com/zeyuzhangzyz/bandit-lib), under
`packages/bandit-docker-eval`. The former standalone repository is archived and
must not be used for new changes or issues.

This package owns the fair-comparison machinery — environments, data loaders,
interaction loop, perspective metrics, and Docker resource caps — vendored
under `bandit_docker_eval.{envs,data,core,metrics}`. All the "arena" code is
frozen to the contract version: you can't accidentally change evaluation
semantics by updating `bandit-lib` or installing a new dependency.

**Algorithms are not vendored.** Agents are the variable-under-test; they
live wherever you write them. To plug an agent into the arena, register it:

```python
from bandit_docker_eval import register_agent

@register_agent("my_agent")
class MyAgent:
    def __init__(self, n_arms, dim, **params): ...
    def select_arm(self, context): ...
    def update(self, context, action, reward): ...
```

The `context` passed to `select_arm` / `update` is an `ArmContext` dataclass
(`context.features` is the `(n_arms, dim)` feature matrix, `context.user_id`
is the user, `context.meta` holds item indices / cluster ids). Constructor
kwargs: the arena always passes `n_arms` and `dim`; clustering-style agents
also receive `n_users`; everything else in `agent_params` comes through as
**kwargs — accept `**params` if you want to stay forward-compatible.

If `bandit-lib` is installed in the same environment, its built-in agents
(`linucb`, `club`, `neural_ucb`, …) are auto-registered on import. You only
need `register_agent(...)` for your own algorithms.

### Periodic offline routing baseline

`periodic_offline` is a deliberately simple batch-policy baseline for systems
that periodically rebuild a serving policy from accumulated feedback. It keeps
empirical task-item reward statistics, serves from a frozen routing table, and
publishes a replacement table after every `update_interval` released feedback
interactions. An unseen task-item pair falls back through the published item,
task, and global means, then `prior_reward`.

```yaml
agents:
  periodic_offline:
    params: {update_interval: 100, prior_reward: 0.0}
```

The two clocks are separate: `evaluation.feedback.delivery` controls when the
environment releases outcomes, whereas `update_interval` controls when the agent
refits its deployed table. Each released batch is processed atomically, so a
large batch triggers at most one publication after all its samples are staged.
The agent stores only sufficient statistics, not the full interaction history.
It is not a propensity-aware offline-policy estimator; use `mode: replay` for
logged-bandit OPE.

## Two execution modes

| Mode | Use for | How |
|---|---|---|
| `docker` | **Fair** comparison, paper numbers, reproducibility | By default, each `(setting, agent, seed)` run goes into its own container with `--cpus` / `--memory` / `OMP_NUM_THREADS` caps. Pulls a frozen image tag. |
| `local` | **Fast** iteration while developing algorithms | Same code, same metrics, same CLI — runs in-process, no container overhead, no resource caps. |

Both modes share `bandit_docker_eval.runtime.run_evaluation`, so quality-metric
semantics are identical. Runtime and memory values differ because Docker adds
resource isolation while local mode shares its host process.

Set `docker.run_isolation: dataset` only for compatibility or quick container
smoke tests. It runs all candidates and seeds in one container and therefore
marks efficiency as non-comparable. The default `agent_seed` mode is the formal
Arena path.

## Machine-readable evaluation semantics

Current reports describe the task that was actually executed, rather than asking
downstream code to infer it from a dataset or environment name. The active
`DataBundle.meta` receives `evaluation_type`, `reward_spec`, `candidate_spec`, and
`cluster_spec`; the final report keeps the normalized descriptor at
`meta.evaluation_spec` under schema `bandit-evaluation-spec/v1`.

The three real-data constructions are intentionally distinct:

| Construction | `evaluation_type` | Expected/observed reward and candidates |
|---|---|---|
| Real-data user factors or cluster centres with newly sampled contexts | `semi_synthetic` | Linear factor score; a fresh i.i.d. menu per interaction |
| Fixed real-data user and item factors (`RealDataEnv(reward_mode="linear")`) | `semi_synthetic` | User-factor dot item-factor; candidates come from the fixed dataset item pool |
| Interaction lookup or strict reward matrix (`lookup` / `matrix`) | `direct_replay` | Stored user-item values (with the documented lookup fallback, or no fallback in strict matrix mode) |

`direct_replay` here means direct use of recorded reward-table values. It remains
different from chronological logged-bandit `mode=replay`, which additionally
requires historical menus, actions, and propensities. Every built-in environment
provides the optional `get_protocol_spec()` capability. A third-party environment
without it still runs, but its fields are `unknown`; imported reports that predate
this descriptor are shown as `legacy`, without guessed semantics.

Every resolved interaction exposes both `expected_reward` and `observed_reward`.
For noisy continuous and Bernoulli feedback, learning sees the observation while
pseudo-regret uses the conditional expectation and the best expected reward in the
offered menu. The descriptor also states clipping, noise, comparator, candidate
scope/source, and whether true cluster labels exist. Unavailable cluster labels are
represented explicitly and no cluster-recovery number is fabricated.

For paired multi-agent evaluation, `meta.stream_digests` compares one pre-action
fingerprint per seed. It hashes task/event identities plus candidate identities and
canonical float64 feature bytes, and optionally the true cluster-label vector. It
does not hash the chosen action or observed reward, so it tests equality of the
exogenous problem stream rather than equality of algorithms. Per-agent witnesses
remain at `results.<agent>.protocol_stream.per_seed`; a missing or divergent stream
sets `pairing_verified` to false with an explicit reason. `meta.provenance` and
`arena.provenance` record the config hash, available dataset hash, evaluator Git
revision/dirty state, and image digest.

Each configured seed is a replicate key. The current runtime derives separate,
stable environment, arrival, agent, schedule, and replay-source seeds and records
the resolved per-agent plans under `meta.component_seeds`. Explicit environment,
agent, participation, or task-schedule seed overrides remain authoritative.

The built-in `synthetic` dataset is shared across agents and replicates.
The current Arena defaults `datasets.synthetic.params.seed` to `0` so separate
workers and reruns generate the same dataset. To sample a different dataset,
change this seed independently of `evaluation.seeds`. The Python equivalent is
`dataset_params={"seed": 123}`. The resolved value appears in
`meta.dataset_params` and `meta.dataset_identity.params`. An explicit `null`
requests unseeded generation, which can break pairing across workers.
Registered loaders and frozen v1/v1.1 contracts retain their previous defaults.

## Versioned Arena index and Pareto metrics

Every current-contract report carries deterministic `setting_id` and
`protocol_id` metadata. A setting fixes dataset identity, the normalized
evaluation/reward/candidate/cluster semantics, interaction mode, and candidate-pool
shape. A protocol additionally fixes horizon, seeds, pre-action stream fingerprints,
perspectives, resource limits, hardware identity, image, and evaluation revision.
An Arena record adds the agent configuration and observed result.

The benchmark command maintains `output.arena_filename` (default:
`arena_index.json`) next to the ordinary report. It stores all run records while
using the latest record for each candidate in the current Pareto view:

- primary quality vs interaction time;
- primary quality vs algorithm end-to-end time;
- primary quality vs peak process RSS;
- the joint quality/time/memory frontier.

Timing uses a monotonic clock. Memory is sampled from process RSS during agent
construction and evaluation; Linux containers additionally report the cgroup
peak when available. Old reports without memory remain readable and are omitted
only from memory-aware frontiers. Local/shared-process results are explicitly
marked uncontrolled.

```bash
# A benchmark updates both benchmark_report.json and arena_index.json.
bandit-eval benchmark --config configs/docker_benchmark.yaml

# Rebuild or merge an index from existing reports and report directories.
bandit-eval arena --reports results archived_reports/report.json \
  --output results/arena_index.json
```

## Four evaluation loops

Independently from the execution mode above, the arena offers four interaction
loops controlled by `--mode` (or `evaluation.mode` in the config):

| Loop | What a "step" means | When to use |
|---|---|---|
| `step` (default) | One user arrives per environment step | Compatible with classical regret bounds; each step is a single (user, arms, reward). |
| `round` | Each step is a **time slot**: a random subset of users is processed through the environment's arrival slot | Multi-arrival participation and feedback-cost experiments. |
| `task_set` | Each step is an arbitrary registered task set `S_t` | Singleton/sequential, block/meta, arbitrary multi-task, collaborative, or federated-style execution. |
| `replay` | One chronological event from a historical logged-bandit stream | Rejection replay and propensity-aware offline policy evaluation on real feedback. |

In **round mode**, every user has an independent per-slot participation
probability drawn from a `ParticipationModel`. Built-ins:

* `bernoulli_uniform` — every user has the same p
* `bernoulli_distribution` — per-user p_i ~ Beta / Uniform / LogitNormal / TruncatedNormal
* `empirical_frequency` — p_i calibrated against the dataset's observed counts (MovieLens / Yelp / Last.fm)

Regret is accumulated over **every participant** in the slot (so a busy
slot weighs more than a sparse one — this matches the deployment notion of
regret-per-interaction). Arrival count and the global round clock are separate:
a round may have zero, one, or many arrivals, and an empty round still advances
the clock and can release pending feedback.

An explicit `evaluation.feedback` policy separates two questions:

- `delivery`: when an acquired outcome reaches the learner — `round_end` or
  `periodic` (one unified release every K global rounds);
- `observation`: whether feedback is acquired — `all`, `periodic` (only events
  arriving every K-th global round), or `budgeted`. A non-null `budget` can also
  cap `all` or `periodic`, with unit cost per acquired outcome.

Periodic delivery includes events from the boundary round in that round's
unified release. If the configured horizon ends between release boundaries, the
remaining partial batch stays unreleased; there is no separate post-horizon
drain/censor mode.

The old `update_at: round_end` spelling remains an alias when no explicit
feedback policy is given. Event-level `update_at: immediate` is rejected by the
current runtime; it remains available only inside the frozen v1.1 compatibility
contract so that historical runs do not change semantics.

Example policies:

```yaml
evaluation:
  mode: round
  participation: {name: bernoulli_uniform, params: {p: 0.1}}
  feedback:
    delivery: {kind: periodic, period: 5}
    observation: {kind: periodic, period: 2, budget: 100}
```

Results record observed/unobserved/released/pending counts, unit feedback cost,
batches, and per-round releases.

Custom participation models register exactly like agents:

```python
from bandit_docker_eval import ParticipationModel, register_participation

@register_participation("my_arrivals")
class MyArrivals(ParticipationModel):
    def next_round(self):
        # return list[int] of user ids participating this slot
        ...
```

Round-mode CLI examples:

```bash
# Uniform per-slot Bernoulli, batched updates
bandit-eval benchmark --datasets synthetic --agents linucb ucb1 \
    --steps 1000 --runs 3 \
    --mode round --participation-name bernoulli_uniform \
    --participation-params-json '{"p":0.1}' --update-at round_end --local

# Heterogeneous Beta-distributed activity rates
bandit-eval benchmark --datasets synthetic --agents linucb club \
    --steps 1500 --runs 3 \
    --mode round --participation-name bernoulli_distribution \
    --participation-params-json '{"distribution":"beta","params":{"alpha":2,"beta":12}}' \
    --local

# Empirical-frequency arrivals (calibrated from dataset interactions)
bandit-eval benchmark --datasets movielens --agents linucb club locb \
    --steps 5000 --runs 5 --data-dir ./data \
    --mode round --participation-name empirical_frequency \
    --update-at round_end --local

# A custom arrival model declared in your own package
bandit-eval benchmark --datasets synthetic --agents linucb \
    --mode round --participation-name diurnal_pulse \
    --participation-module my_pkg.arrivals --local
```

The three primary feedback types are `continuous`, `binary`, and `matrix`:

- `continuous` is the standard bounded stochastic reward;
- `binary` models click/success feedback;
- `matrix` reads a real or pre-generated user-item reward table directly.

For controlled baselines and ablations, the environment also exposes
`deterministic`, `deterministic_unclipped`, and `continuous_unclipped`. The
linear-model types are available in contextual clustering/heterogeneous
environments. Set
`feedback_type: binary`; the
linear expected reward is used directly as the Bernoulli probability:

`p = theta_user @ context_arm`, followed by `reward ~ Bernoulli(p)`.

```yaml
evaluation:
  mode: round
  environment:
    name: clustering
    params:
      reward_model: linear
      reward_link: identity
      feedback_type: binary
  participation:
    name: bernoulli_distribution
    params:
      distribution: beta
      params: {alpha: 2, beta: 12}
```

The observed reward is sampled as `Bernoulli(p)` and is always `0` or `1`;
`mean_reward`, optimal reward, and regret continue to use the expected
probability `p`. Gaussian/Laplace/uniform reward noise is not added in this
mode, even when `noise_std`/`noise_scale` is nonzero. Linear scores must lie in
`[0, 1]`; the built-in normalized positive-bias `normal`/`uniform` generators
satisfy this requirement. With `feedback_type: continuous`, `noise_model` and
`noise_scale` control additive continuous noise, and the observed reward is
clipped to `[0, 1]` after noise is added. `noise_std` remains a compatibility
alias for `noise_scale`. With `feedback_type: deterministic`, the noise-free
linear reward is clipped to `[0, 1]`; configured noise is explicitly ignored.
The corresponding raw variants do not clip:

- `deterministic_unclipped`: `reward = theta_user @ context_arm`;
- `continuous_unclipped`: `reward = theta_user @ context_arm + noise`.

The alias `noiseless` and the legacy
`reward_distribution: bernoulli|binary` spelling remains accepted. The
`round_mode_heterogeneous_binary` group in
[`configs/docker_benchmark.yaml`](configs/docker_benchmark.yaml) is a complete
example.

For a nonnegative linear synthetic protocol, theta and item geometry can be
selected independently. `augmented_unit_sphere` samples the random first `d-1`
coordinates on the unit sphere; `augmented_unit_ball` samples them uniformly by
volume from the unit ball. Both append the fixed bias coordinate and return
`(v, 1) / sqrt(2)`. The configured `dim` is therefore the final dimension, and
matching augmented theta/arm choices guarantee
`theta @ arm = (1 + v @ z) / 2` in `[0, 1]`.

The clustering environment also separates latent geometry from candidate-menu
sampling:

```yaml
evaluation:
  environment:
    name: clustering
    params:
      dim: 10
      theta_distribution: augmented_unit_ball
      item_distribution: augmented_unit_sphere
      cluster_theta_gap: 0.4
      candidate_policy: fresh       # or fixed_pool
      feedback_type: binary         # continuous also supported
```

`fixed_pool` draws each menu without replacement from one persistent item pool.
`fresh` samples a new i.i.d. menu for every interaction, including each member of
an atomic task set; menu-local item positions remain available in
`context.meta["item_indices"]`, while `candidate_ids` are deterministic and unique
to each interaction so delayed feedback and item-keyed baselines cannot conflate
unrelated fresh arms. The actual separated cluster centers, candidate policy, and
absence of a persistent arm pool are explicit in ground truth.

`feedback_type: matrix` is the strict table-backed mode in `RealDataEnv`. It
reads `reward_matrix[user_id, item_id]` directly, adds no noise, performs no
Bernoulli sampling, and never falls back to a linear dot product. A dense table
can be supplied as `DataBundle.meta["reward_matrix"]`; preprocessed loaders also
recognize `reward_matrix.npy`. Without a dense table, evaluation interactions
form a sparse matrix and only finite observed entries can become candidates. A
user with fewer than `n_arms` available matrix entries fails explicitly.
`BanditDatasetEnv` separately accepts a fixed global `(n_arms,)` reward vector or
a `(n_users, n_arms)` user-arm table; this overrides only rewards, while each
task still consumes its own dataset context event.

See the runnable example at
[`examples/round_mode.py`](examples/round_mode.py) and the
`round_mode_uniform`/`round_mode_heterogeneous`/
`round_mode_heterogeneous_deterministic`/
`round_mode_heterogeneous_deterministic_unclipped`/
`round_mode_heterogeneous_continuous_unclipped`/
`round_mode_heterogeneous_binary`/`round_mode_empirical`
groups in [`configs/docker_benchmark.yaml`](configs/docker_benchmark.yaml).

### Built-in environment capabilities

All six concrete built-in environments support the scalar `step` loop, native
atomic `task_set` batches, and multi-arrival `round` evaluation. “Legacy” in the
codebase names the scalar compatibility interface and third-party fallback; it
does not mean that any built-in below is restricted to that path.

| Environment name | User-dependent model | Reward source |
|---|---|---|
| `mab` | `arm_mean_scope: global` uses `(n_arms,)`; `per_user` uses `(n_users, n_arms)` | Bernoulli, Gaussian, or deterministic sampling from arm means |
| `synthetic` | `theta_scope: global` uses `(n_arms, dim)`; `per_user` uses `(n_users, n_arms, dim)` | Linear reward plus configured Gaussian noise; `noise_std: 0` is noise-free |
| `clustering` | Per-user theta inherited from a latent user cluster | Five linear feedback variants, including binary and clipped/unclipped continuous |
| `heterogeneous` | User-cluster × item-cluster parameters | Same five linear feedback variants |
| `real_data` | Dataset user features and user-item observations | Linear, sparse lookup, or strict user-item matrix |
| `bandit_dataset` | Event reward by default; optional global or per-user local-arm table | Sequential loader outcome or `reward_matrix` override |

In scalar mode, `arrival: probability` plus
`arrival_params.probabilities: [p_0, ..., p_{U-1}]` controls each user's arrival
weight. In round mode, the participation model independently determines the
zero/one/many users in each time slot. In native task-set mode, the schedule
chooses the users/tasks directly. These are three ways of selecting active
users; they do not change the environment's reward model.

For example, a two-user MAB with different arm means is configured as:

```yaml
evaluation:
  mode: task_set
  environment:
    name: mab
    params:
      n_users: 2
      arm_mean_scope: per_user
      arm_means: [[0.8, 0.2], [0.1, 0.9]]
      reward_distribution: bernoulli
  interaction:
    schedule: {name: all_tasks}
    require_native_batch: true
```

### General task-set mode

Task-set mode has no meta-learning, federated, dataset, or algorithm branches.
A registered schedule chooses `S_t`, a registered environment interprets those
task ids, and the agent receives standard observations/interactions. Built-in
schedules are `sequential` (set `rounds_per_task` for blocks), `scripted`, and
`all_tasks`/`concurrent`; the old participation models remain compatible
integer-task schedules.

```yaml
evaluation:
  mode: task_set
  n_steps: 3                 # fallback when interaction.n_rounds is null
  environment:
    name: clustering
    params: {}
  interaction:
    n_rounds: 3
    schedule:
      name: scripted
      seed: null             # derive the schedule stream from the replicate seed
      params:
        task_sets: [[0], [1, 2], [0, 1, 2, 3]]
    decision_barrier: task_set
    feedback_release: task_set_end
    feedback:
      delivery: {kind: periodic, period: 2}
      observation: {kind: budgeted, budget: 100}
    require_native_batch: true
```

The presence of the canonical `evaluation.interaction` block enables task-set
mode; an empty block defaults to the `sequential` schedule. Explicit
`mode: task_set` remains accepted for older configurations.

`decision_barrier` and `feedback_release` are independent, so all four
`task_set|event × task_set_end|event` combinations are available on native
environments. `task_set` requires atomic `prepare_task_set` /
`resolve_task_set`; a legacy environment may use the explicitly reported
`event` compatibility path. `require_native_batch: true` rejects environment
downgrades; report metadata separately identifies scalar agent selection or
feedback fallbacks. `native_task_set_environment` reports protocol support,
while `agent_batch_selection`, `agent_batch_feedback`, and `execution_path`
report the actual path; native protocol support alone is not a vectorization
or throughput guarantee.

The canonical `feedback` block shape is shared with round mode. Task-set delivery
supports `event`, `round_end` (the task-set boundary), and unified `periodic`
release; round mode supports `round_end` and `periodic`. Observation supports
`all`, `periodic`, and `budgeted`. Delivery period and observation period are
separate clocks. There is no per-event random-delay model and no implicit horizon
drain: feedback whose periodic due round lies beyond the requested horizon remains
pending and is reported. `feedback_release` remains a backward-compatible alias
when no canonical block is supplied.

Plugins use `register_environment` and `register_task_schedule`, or the
neutral `bandit.environments` and `bandit.task_schedules` entry-point groups.
The historical `bandit_docker_eval.*` groups remain supported. Schedule
`params` cannot override the environment-owned `n_tasks`, `task_ids`, or seed.
The current `benchmark` command supports this mode; frozen v1/v1.1 commands
reject task-set and post-contract environment extensions until a separately
pinned v2 contract is published.

### Logged-feedback replay and off-policy evaluation

`mode: replay` is intentionally separate from `RealDataEnv(reward_mode="lookup")`.
The latter is a simulation-style user/item reward table; replay consumes the
actual chronological exposure log and releases a reward to the agent **only**
when its selected action matches the logged action. Counterfactual rewards are
never synthesized.

A valid event contains the candidate contexts, local logged action, observed
reward, and (for IPS/SNIPS/DR) the logging propensity. Dataset plugins attach a
re-iterable source to `DataBundle.logged_feedback`:

```python
from bandit_docker_eval import ItemCandidateLoggedBanditStream, register_dataset
from bandit_docker_eval.data import DataBundle

@register_dataset("my_logged_traffic")
def load_logged_traffic(**_):
    # Load these arrays from your immutable data snapshot.
    stream = ItemCandidateLoggedBanditStream(
        item_features=item_features,              # (n_items, dim)
        candidate_item_ids=candidate_item_ids,    # N candidate lists
        logged_actions=logged_local_actions,      # (N,)
        rewards=rewards,                          # (N,)
        propensities=logging_propensities,        # (N,), optional for replay only
        user_ids=user_ids,
        timestamps=timestamps,
        behavior_probabilities=behavior_probs,    # optional full-support audit
        reward_estimates=cross_fitted_q_hat,      # optional, required by DM/DR
    )
    return DataBundle(
        user_features=user_features,
        item_features=item_features,
        interactions=interaction_triplets,
        name="my_logged_traffic",
        logged_feedback=stream,
    )
```

```yaml
datasets:
  my_logged_traffic: {}
agents:
  linucb: {}
evaluation:
  mode: replay
  n_steps: 100000                 # maximum log events scanned per run
  perspectives: [off_policy, efficiency]
  replay:
    estimators: [replay, ips, snips, dm, dr]
    primary_estimator: snips
    update_mode: matched          # real reward only after a replay match
    weight_clip: 100              # also reports separate clipped estimates
    strict_support: true
    nonstationary:
      enabled: false              # chronological windows are opt-in
      window_size: 10000
      half_life: null
      require_timestamps: false
```

Deterministic agents need only `select_arm`. The primary stochastic-policy API is
`select_decision(context) -> Decision(action, probabilities=...)`, which records
the sampled action and its complete target distribution atomically. The older
pure `action_probabilities(context)` and
`select_arm_with_probabilities(context) -> (action, probabilities)` forms remain
compatibility paths. The report
contains replay acceptance/update counts, IPS/SNIPS/DM/DR values and confidence
intervals, effective sample size, maximum importance weight, clipping mass,
and full/partial support diagnostics.

Plain `(user,item,rating)` data does not contain the historical candidate set
or logging probability. The opt-in `allow_legacy_triplets: true` adapter can
construct deterministic negative candidates for smoke/exploratory comparison,
but marks the report `exploratory_only`; it is not silently treated as valid
randomized traffic. See [the logged replay guide](docs/logged_replay_zh.md) for
the data contract, estimator formulas, preprocessed file layout, validity
checklist, and non-stationary interpretation. Frozen v1/v1.1 commands reject
this new interaction mode.

### Recommendation datasets

MovieLens, Yelp, Last.fm, Amazon Reviews 2023, and KuaiRec use a common
`(user_id, item_id, reward)` simulation contract. Last.fm HetRec 2011 is a
native raw loader: place
`user_artists.dat` at `/data/lastfm/user_artists.dat` (or point `data_dir` at
the dataset folder). Its default continuous feedback is `log1p` listening count
scaled to `[0, 1]`; `params.feedback_type: binary` maps every observed pair to
one. ID remapping, converged k-core filtering, per-user splitting, and sparse
randomized SVD are deterministic under `params.seed`, and factor fitting uses
training rows only.

Amazon Reviews 2023 accepts one category's `.jsonl` or `.jsonl.gz` review file.
It uses `parent_asin` by default, maps 1--5 ratings to `[0, 1]`, or produces
binary feedback at a configurable rating threshold. KuaiRec accepts
`small_matrix.csv` or `big_matrix.csv`; continuous feedback clips
`watch_ratio / 2` to `[0, 1]`, while binary feedback uses the dataset's example
rule `watch_ratio > 2`. Both retain timestamps for chronological per-user
splits and fit factors on training rows only. Obtain the raw files from the
official [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/main.html)
and [KuaiRec](https://github.com/chongminggao/KuaiRec) pages.

The monorepo also provides `scripts/prepare_recommendation_snapshots.py` and
`scripts/fetch_recommendation_snapshot.py`. Published snapshots use 1k/10k/100k
user tiers, columnar sparse interaction arrays, ZIP archives, and SHA-256 entries
in a manifest. An intermediate request uses the smallest ceiling tier and a
seeded local user sample (5k → 10k, 50k → 100k). Extracted snapshot directories
can be passed directly as `data_dir`; both the library and this arena understand
the compact columnar layout as well as the legacy `interactions.npy` layout.

```yaml
datasets:
  lastfm:
    data_dir: /data
    params:
      dim: 20
      k_core: 5
      train_ratio: 0.8
      feedback_type: continuous
      seed: 42

  amazon_reviews_2023:
    data_dir: /data
    params:
      category: All_Beauty
      feedback_type: binary
      positive_rating_threshold: 4.0

  kuairec:
    data_dir: /data
    params:
      matrix: small
      feedback_type: continuous
```

This is a user-item reward simulation source, not a propensity-aware replay
source. Use the logged-feedback contract above when historical candidate sets,
actions, and propensities are available.

## Install

From the monorepo root, install both packages in one workspace:

```bash
uv sync --extra dev --extra benchmark
```

To work on only this distribution, run the following from
`packages/bandit-docker-eval`:

```bash
pip install -e .
# or, once published:
pip install bandit-docker-eval
```

The sibling `bandit-lib` package in the same
[`bandit-lib` monorepo](https://github.com/zeyuzhangzyz/bandit-lib) provides
baseline agents (linucb, club, neural_ucb, …). Install it alongside to
auto-register those baselines:

```bash
pip install bandit-lib   # optional; only needed if you want its baselines
```

Without `bandit-lib`, supply your own agents via `register_agent(...)` or
`--agent-module`.

See a runnable end-to-end example at
[`examples/custom_agent.py`](examples/custom_agent.py).

## Usage — Python API

```python
from bandit_docker_eval import BenchmarkConfig, register_agent, run_benchmark

# Register your own algorithms (or let bandit-lib auto-register its built-ins)
@register_agent("my_agent")
class MyAgent: ...

config = BenchmarkConfig.from_file("configs/docker_benchmark.yaml")

run_benchmark(config, mode="docker")   # fair / reproducible (container + caps)
run_benchmark(config, mode="local")    # fast / exploratory (in-process)
run_benchmark(config, mode="auto")     # honor config, fall back if no daemon
```

### Agent registration in Docker mode

The container is a separate process — registrations made in your host
Python session won't be visible inside it. Two ways to make your agents
available to the container:

1. **List importable modules in the config** (simplest):
   ```yaml
   # docker_benchmark.yaml
   agent_modules:
     - my_pkg.agents        # any module that runs register_agent() at import
   agents: [linucb, my_agent]
   ```
   The harness passes these to the entrypoint via `--agent-module`.

2. **Build your own image** extending `bandit-eval:vX` and `pip install`
   your algorithm package inside it. Recommended when the algorithm has
   heavy deps (custom CUDA kernels, large models, …).

## Usage — CLI

```bash
# Current (unfrozen) contract
bandit-eval benchmark --config configs/docker_benchmark.yaml
bandit-eval benchmark --config configs/docker_benchmark.yaml --local

# Frozen contracts (pinned image digest + Dockerfile)
bandit-eval benchmark-v1   --config configs/docker_benchmark_v1.yaml
bandit-eval benchmark-v1.1 --config configs/docker_benchmark_v1_1.yaml

# Ad-hoc CLI flags (no config file)
bandit-eval benchmark --datasets synthetic --agents linucb ucb1 --steps 5000 --runs 5

# Normalize existing reports into one Arena index
bandit-eval arena --reports results --output results/arena_index.json
```

## Layout

```
bandit-docker-eval/
  pyproject.toml
  src/bandit_docker_eval/
    __init__.py           Public API (BenchmarkConfig, run_benchmark, register_agent, ...)
    registry.py           AGENT_REGISTRY + register_agent decorator
    config.py             BenchmarkConfig / preflight validation
    runtime.py            Shared evaluation runtime
    arena.py              Stable identities, report normalization, Pareto index
    memory.py             Cross-platform process RSS sampler
    docker_runner.py      Host-side DockerBenchmark (fair mode)
    local_runner.py       Local execution
    cli.py                bandit-eval CLI
    util.py               docker_available, repo_root resolver
    # — arena: vendored, frozen to the contract ——
    envs/                 Synthetic, clustering, real-data environments
    data/                 Dataset loaders + feature transforms
    core/                 BaseBanditAgent, trackers, types
    metrics/              Evaluator + perspective trackers
    contracts/
      v1.py               Frozen v1 contract (pip-built image)
      v1_1.py             Frozen v1.1 contract (uv + NumPy 2)
  docker/
    Dockerfile / Dockerfile.v1 / Dockerfile.v1.1
    entrypoint.py / entrypoint_v1.py / entrypoint_v1_1.py
  configs/
    docker_benchmark.yaml / *_v1.yaml / *_v1_1.yaml
  frontend/              Pointer to the monorepo report viewer
  tests/
```

There is **no** `agents/` subdirectory on purpose — agents are your code, not
ours.

## What "frozen" means

For v1 / v1.1, the **authoritative frozen artifact is the Docker image digest**
(`bandit-eval:v1@sha256:...`) plus the matching `Dockerfile.vX` and its pinned
`uv.lock` snapshot. The Python shell under `contracts/vX.py` only orchestrates
runs and stamps `contract_version` metadata onto reports.

Regenerating historical results = `docker pull` the image by digest and re-run.
Source code may evolve freely; the image is the seal.

## Dependencies

- `numpy>=1.26,<3.0`
- `pyyaml>=5.4,<7.0`
- `networkx>=2.6,<4.0` (graph-based clustering agents)
- `torch>=1.9,<3.0` (optional, only for neural agents)

All arena environment and metric code is vendored; `bandit-lib` is not required
at runtime unless its baseline agents are selected.

## What changes evaluation output?

| Change | Affects benchmark results? |
|---|---|
| Edit algorithms in the sibling `bandit-lib` package | **Only if that agent is registered** — no silent leaks, you must re-register. |
| Edit `bandit-lib`'s envs / data / metrics | **No** — the arena uses its own vendored copies in this repo. |
| Install / upgrade `bandit-lib` | **Only agents pick up new versions.** Arena stays put. |
| Edit `src/bandit_docker_eval/{envs,data,core,metrics}/*` | **Yes** — this is the arena source. If it breaks a frozen contract, cut a new `vX`, per `CONTRACTS.md`. |
| Register a new agent via `register_agent` | **Yes** for runs that reference the new name. |

The rule: **the arena is frozen, your algorithms are free.**
