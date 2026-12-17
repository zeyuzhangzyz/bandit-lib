# Changelog

## 2026-08-03 - Round feedback delivery and observation policies

- Added every-K-round unified feedback release to multi-arrival round mode.
- Added periodic and unit-cost budgeted feedback observation.
- Added config/CLI/local/Docker plumbing and auditable feedback metadata while
  preserving legacy `update_at` behavior and frozen v1/v1.1 contracts.

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); the project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Default the current Arena's built-in synthetic dataset seed to 0 and record
  it in the report to reproduce the dataset across reruns and seed shards.
  Explicit seeds, registered loaders and frozen v1/v1.1 defaults are unchanged.

### Machine-readable evaluation semantics

- Added `bandit-evaluation-spec/v1` descriptors for simulation, semi-synthetic,
  direct reward-table replay, logged-feedback replay, and unavailable third-party
  semantics. Reward expectation/observation, noise/clipping, regret comparator,
  candidate generation, and cluster-label availability are explicit.
- All six built-in environments expose the optional descriptor capability and all
  interaction paths retain both expected and observed rewards. Active descriptors
  are also published to `DataBundle.meta`.
- Added pre-action per-seed arrival/candidate fingerprints and optional true-cluster
  hashes. Multi-agent reports verify paired streams and preserve per-agent witnesses;
  actions and rewards are deliberately outside the fingerprint scope.
- Arena identities now include normalized task semantics and common stream hashes,
  while old reports keep stable identities and are displayed as `legacy`. Reports
  also retain config/dataset/evaluator/image provenance, and the bilingual viewer
  shows the semantic definition and pairing status directly.

### Synthetic geometry and fresh candidate menus

- Added explicit bias-augmented unit-sphere and volume-uniform unit-ball
  distributions for independently configuring cluster parameters and item arms.
- Added `candidate_policy: fixed_pool|fresh` to `ClusteringBanditEnv`; fresh mode
  generates an independent menu with interaction-unique candidate IDs while
  retaining native task-set, known-gap, binary, clipped continuous, and unclipped
  feedback semantics.

### Decision and feedback protocol

- Added a validated `Decision` type and decision-valued scalar/batch selection
  APIs while retaining integer `select_arm` and `select_arms` fallbacks.
- Replay now prefers atomic decision probabilities and retains the older
  probability APIs as explicit compatibility paths.
- Round and task-set evaluators now share one feedback policy; opaque task sets
  support periodic delivery and periodic/budgeted observation with pending,
  acquired, released, and cost metadata. Frozen v1/v1.1 behavior is unchanged.

### Monorepo relocation

- Moved the package into `packages/bandit-docker-eval` in the `bandit-lib`
  monorepo without changing its import name, CLI, release version, Docker build
  context, or frozen-contract behavior.
- The benchmark report viewer now lives in the monorepo's unified `docs/web`
  site; arena reports remain the versioned public boundary.

### Metric applicability and report integrity

- Perspective aggregation now filters non-finite values and reports per-metric
  availability coverage instead of allowing cluster-quality NaNs to contaminate
  cross-seed summaries.
- Cluster quality is skipped for agents without a clustering interface; CTR,
  NDCG@1, and NRR now explicitly report when their semantic prerequisites are
  unavailable. General rewards expose `positive_reward_rate` separately from CTR.
- Evaluators now reject environment steps without an oracle reward instead of
  silently treating observed reward as optimal reward, and Docker/local defaults
  consistently include the ranking perspective.

### Environment efficiency

- Removed redundant copies following NumPy fancy indexing while retaining the
  separate public/private context buffers required for mutation isolation.
- Real-data lookup now computes all linear missing-rating fallbacks with one
  vectorized matrix-vector product, then sparsely overwrites observed ratings;
  no dense user-item matrix is introduced.

### Native multi-user environment parity

- `StochasticMABEnv`, `SyntheticLinearEnv`, and `BanditDatasetEnv` now expose
  user catalogs, configurable arrivals, native atomic task-set batches, and the
  arrival slot required by multi-arrival round evaluation.
- MAB arm means can be global `(n_arms,)` or per-user `(n_users, n_arms)`;
  synthetic arm parameters can be global `(n_arms, dim)` or per-user
  `(n_users, n_arms, dim)`.
- `BanditDatasetEnv` consumes one sequential loader event per task and can use
  event rewards, a global local-arm vector, or a user-by-local-arm reward table.
- All six built-in environments are registered through the public environment
  registry and share one private token/context/action-validation implementation.
- Historical single-user defaults and scalar `get_context`/`step` behavior
  remain available.

### Feedback observation models

#### Added

- `ClusteringBanditEnv` and `HeterogeneousItemEnv` now accept the canonical
  `feedback_type=binary` setting (with legacy `reward_distribution` aliases)
  and sample a fresh `0`/`1`
  reward directly from the linear expected reward on every interaction.
- `feedback_type=continuous` applies the configured `noise_model/noise_scale`
  and clips the resulting observed reward to `[0, 1]`.
- `feedback_type=deterministic` provides an explicit noise-free observation
  path, clipped to `[0, 1]`, even when a nonzero legacy noise default exists.
- Added `deterministic_unclipped` for raw linear rewards and
  `continuous_unclipped` for raw additive-noise rewards without `[0, 1]`
  clipping.
- `RealDataEnv(feedback_type="matrix")` reads direct user-item table rewards,
  forbids missing-reward fallback, and ignores configured observation noise.
- Bernoulli rewards retain expected-probability regret semantics, work in both
  scalar and native task-set paths, reject scores outside `[0, 1]`, and expose
  their normalized distribution in step diagnostics and ground truth.
- Added `round_mode_heterogeneous_binary`, combining per-user
  Beta-distributed participation with linear Bernoulli rewards.

### Logged real-feedback replay and off-policy evaluation

#### Added

- Additive `mode=replay` for chronological historical bandit streams. Logged
  rewards reach an adaptive agent only when its selected action matches the
  recorded action; counterfactual rewards are never synthesized.
- Explicit `LoggedBanditEvent`/re-iterable stream contract, in-memory and
  item-candidate adapters, preprocessed `.npy` discovery, context isolation,
  timestamp validation, and an opt-in exploratory rating-triplet adapter.
- Replay, IPS, SNIPS, direct-method, and doubly robust estimates with normal
  approximation intervals, ESS/max-weight diagnostics, full/partial support
  auditing, and separately labelled clipped estimates.
- Optional non-stationary event windows and exponentially recency-weighted
  estimates. They preserve source order and agent state and are disabled by
  default.
- Replay config/CLI/current Docker plumbing, multi-seed aggregation and ranking,
  a dedicated report summary, and a real-data validity guide.

#### Compatibility

- Existing `step`, `round`, and `task_set` behavior and result schemas remain
  unchanged. Replay results do not fabricate reward/regret tracker fields.
- Frozen v1/v1.1 commands reject replay because their published contracts do
  not define logged-feedback semantics.
- `(user,item,rating)` triplets are not silently assigned candidate sets or
  propensities; compatibility replay requires an explicit opt-in and reports
  `exploratory_only` validity.

### General task-set arena support

#### Added

- `mode=task_set` for arbitrary registered active sets `S_t`, with sequential,
  block, scripted, all-task/concurrent, and custom schedule registration.
- Separate `decision_barrier` and `feedback_release` semantics, complete
  interaction feedback, native-batch enforcement, and explicit downgrade
  diagnostics.
- Public environment registry and entry points; registered environments can
  expose opaque task ids and atomic `prepare_task_set`/`resolve_task_set`.
- Native atomic batches for all six built-in environments, including single-use
  opaque tokens and public/private context isolation.
- Neutral cross-repository plugin groups, structural DTO normalization,
  canonical nested interaction config, environment-owned task catalogs,
  reset-generation batch safety, and opaque-task fairness tracking.
- Current config, CLI, local runner, Docker runner, and current Docker
  entrypoint support for task-set mode.

#### Compatibility

- Existing `step` and legacy `round` modes remain available.
- Frozen v1/v1.1 commands reject task-set mode; a separately pinned v2
  contract is required before these semantics are reportable as frozen.
- Registered environments receive dataset-derived defaults only for explicitly
  declared parameters; no environment-name allow-list is used.
- Frozen v1/v1.1 also reject task-set timing/native-batch extension fields when
  supplied independently of `mode=task_set`.
- Current-contract evaluation now calls `agent.reset()` before ground-truth
  injection; frozen v1/v1.1 preserve their historical no-extra-reset lifecycle.
- Native task-set environments reject booleans and non-integral arm indices;
  rebuilt images pick up this stricter validation while published image digests
  remain unchanged.

#### Performance

- Task-set evaluation dispatches directly through the detected agent
  capability, avoiding inherited scalar batch-wrapper allocations while
  preserving genuine plugin batch overrides.
- Heterogeneous expected rewards use an equivalent NumPy `einsum` instead of a
  Python arm loop. RNG consumption, action order, and feedback timing remain
  unchanged.
- Added call-path and scalar-reference equivalence tests; the mirrored
  bandit-lib CPU profile measured 1.36x faster scalar dispatch and 2.11x faster
  heterogeneous native-batch execution on its documented workload.

### Fixed
- Reset Python and NumPy global random streams for every `(agent, seed)` run,
  seed an already-loaded PyTorch runtime, and pass the evaluation seed to
  compatible plugin constructors. Explicit per-agent seed overrides remain
  authoritative.
- Expose the existing `cluster_accuracy` perspective consistently through
  runtime discovery, config validation, and CLI argument choices.
- Put explicitly mounted module paths before the fallback `/app/python`
  package directory so Docker runs use the requested source checkout.
- Preserve optional plugin `get_diagnostics()` output and aggregate scalar
  final-state diagnostics across seeds for auditable parameter searches.

### Cluster-recovery quality + post-hoc significance — landed on `main` 2026-05-28 (commit `0f7fa18`)

Additive, backward-compatible. Existing metrics keep identical values, so no
contract bump (still `docker-eval-v1.1`): all changes only *add* report keys.

#### Added
- **Cluster-recovery quality (ARI / pairwise-F1)** in the `cluster_accuracy`
  perspective. The frozen `ClusterAccuracyTracker` now also records Adjusted
  Rand Index and pairwise-F1 (permutation-invariant; ARI verified bit-equal to
  `sklearn.adjusted_rand_score`) in addition to majority-vote accuracy, and
  exposes `final_ari` / `final_f1` / `ari_history` / `f1_history`. Self-
  contained helpers `adjusted_rand_index` / `cluster_pairwise_f1` live in
  `core/tracker.py` (no dependency on `bandit_lib`).
- `results[agent]["_samples"]` — per-seed scalar lists (`cumulative_reward`,
  `cumulative_regret`) added to each aggregate so downstream tools can run
  statistics without re-running the benchmark.
- `scripts/analyze_significance.py` — **post-processing** CLI (outside the
  frozen arena) that reads a `benchmark_report.json` and runs all-pairs
  paired-Wilcoxon + Bonferroni significance tests with Cliff's delta effect
  size. Respects the frozen-arena contract: it only consumes report output.
- `tests/test_cluster_quality_and_significance.py` (4 tests).

#### Changed
- The runtime now threads the synthetic env's ground-truth labels into the
  cluster-quality tracker and injects them into oracle baselines via
  `set_ground_truth` (so `oracle` acts as a true upper bound, ARI = 1.0).
  `create_perspective_trackers` gained an optional `agent=` parameter; the
  previously-dormant `result.info["_agent_ref"]` path is no longer required.

### Added
- **Round-mode evaluation surfaced through config / CLI / Docker.** Each of
  `n_steps` rounds is treated as a discrete time slot; a *random user subset*
  participates per slot via a registered `ParticipationModel`
  (`bernoulli_uniform`, `bernoulli_distribution`, `empirical_frequency`, or any
  custom subclass). Regret is accumulated over every participant; the agent is
  updated once per non-empty slot via `update_at='round_end'` (default) or
  per-participant via `'immediate'`.
  - `BenchmarkConfig.evaluation` now reads `mode` / `participation` / `update_at`
    in both structured (`participation: { name, params }`) and flat
    (`participation_name`/`participation_params`) forms.
  - `DockerBenchmark` accepts `mode`, `participation_name`,
    `participation_params`, `update_at`, `participation_modules`, forwards them
    through `run_local()` and through the Docker subprocess.
  - `bandit-eval benchmark` host CLI: new `--mode`, `--participation-name`,
    `--participation-params-json`, `--update-at`, `--participation-module`
    flags (all optional; default `--mode step` keeps existing behavior).
  - Docker entrypoint mirrors those flags; the existing `--agent-module` story
    is matched by `--participation-module` so custom slot-arrival models
    register inside the container without rebuilding the image.
  - `validate_config` runs round-mode preflight (model registered? `update_at`
    valid?) and the smoke test exercises the round-mode path when configured.
  - YAML examples: new `round_mode_uniform`, `round_mode_heterogeneous`, and
    `round_mode_empirical` benchmark groups in
    `configs/docker_benchmark.yaml`.
  - `examples/round_mode.py` shows a custom agent and a custom diurnal-pulse
    arrival model registering through the public API.
- `.github/ISSUE_TEMPLATE/` — bug / feature / config templates. Blank issues
  are disabled; usage questions route to Discussions, algorithm requests route
  to the sister `bandit-lib` repo.
- `.github/pull_request_template.md` — scope / reproducibility-impact
  checkboxes so arena-touching PRs can't silently change evaluation output.

### Fixed
- `pyproject.toml`: removed the obsolete
  `License :: OSI Approved :: MIT License` classifier that conflicted with the
  PEP 639 `license = "MIT"` field, unblocking `pip install -e .` on
  setuptools ≥ 78.

### Removed
- Dangling remote tags `docker-eval-v1-snapshot` and
  `docker-eval-v1.1-snapshot`. These pointed at pre-split content from the
  old snapshot-mirror repo and were disconnected from `main` after the
  standalone repo was initialized. `v0.2.0` is now the only tag.

## [0.2.0] — 2026-04-17

### Added

- **Initial standalone release.** Split out from the
  [`bandit-lib`](https://github.com/zeyuzhangzyz/bandit-lib) monorepo as a
  dedicated package.
- **Arena + plugin registry** architecture: evaluation environments, data
  loaders, interaction loop, and perspective metrics are vendored under
  `bandit_docker_eval.{envs,data,core,metrics}` and frozen to the contract;
  agents plug in via `register_agent` / `AGENT_REGISTRY`.
- **Two execution modes**: `mode="docker"` for fair resource-capped runs,
  `mode="local"` for fast iteration. Both share the same runtime.
- **Frozen contracts** `v1` (pip-based) and `v1.1` (uv + NumPy 2). Each ships
  with a pinned `Dockerfile.vX` and a thin Python shell that stamps the
  `contract_version` on reports.
- **`bandit-eval` CLI** with `benchmark`, `benchmark-v1`, `benchmark-v1.1`
  subcommands.
- **Auto-registration** of built-in baselines from `bandit-lib` when that
  package is present in the environment.
- **Agent module bootstrap**: `--agent-module` CLI flag (and `agent_modules`
  YAML field) imports user modules inside the container so their
  `register_agent(...)` calls execute before evaluation.
- **Preflight validation**: dataset / agent / data-availability / Docker
  reachability + 1-step smoke run before a full benchmark.
- **Perspective metrics**: reward, regret, efficiency, ranking, fairness
  (Gini, bottom-10 %), diversity (ILD, entropy, coverage), cold-start.
- **GitHub Actions CI**: pytest matrix on Python 3.9 / 3.11 / 3.12, NumPy 2
  compatibility job, Docker build smoke test on `main`.
- **Package metadata**: PyPI classifiers, project URLs, `_version.py` single
  source of truth.

### Contract artifacts

- `bandit-eval:v1` — frozen image tag; Dockerfile uses `pip install`
  semantics. See `CONTRACTS.md`.
- `bandit-eval:v1.1` — frozen image tag; uv-based builder with NumPy 2
  verified. See `CONTRACTS.md`.

[Unreleased]: https://github.com/zeyuzhangzyz/bandit-lib/commits/main/packages/bandit-docker-eval
[0.2.0]: https://github.com/zeyuzhangzyz/bandit-docker-eval/releases/tag/v0.2.0
