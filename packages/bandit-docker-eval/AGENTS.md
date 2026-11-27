# bandit-docker-eval project notes

Conventions for contributors and coding agents working on the arena package.

## Repository

- Purpose: local/Docker arena for reproducible bandit evaluation.
- Default branch: `main`
- Source package: `src/bandit_docker_eval`
- Current Docker entrypoint: `docker/entrypoint.py`
- Frozen contracts: `v1` and `v1.1`; do not add task-set semantics to them.
- Tests: `python -m pytest -q`
- Lint: `python -m ruff check src tests docker/entrypoint.py`
- On Windows, enable UTF-8 before either
  command (`$env:PYTHONUTF8 = "1"` in PowerShell or `PYTHONUTF8=1` in Git Bash);
  otherwise Python may fail while decoding a site-package `.pth` file before
  pytest starts.
- Run package commands from this component directory. Monorepo-wide dependency
  resolution and CI are configured by the root `pyproject.toml` and workflow.
- The canonical report viewer lives at `../../docs/web/benchmark.html`.

## General interaction contract

- Agent, environment, dataset, arrival, and task-schedule registries are
  independent.
- `mode=task_set` is additive; legacy `step` and `round` behavior remains.
- All six concrete built-in environments implement the native atomic task-set
  protocol and expose an arrival slot for scalar/round compatibility. Third-party
  scalar-only environments remain the only task-set downgrade case.
- A schedule chooses only `S_t`; the environment interprets task ids.
- Canonical task-set evaluation never accesses private `_arrival`; only the
  legacy adapter may do so.
- `decision_barrier` and `feedback_release` are separate configuration axes.
- Reports must expose native/legacy execution path, downgrade reason, logical
  rounds, and total interactions.
- In legacy `mode=round`, the global round clock is independent of participation
  count: zero-arrival rounds still advance time and trigger due feedback.
- Round feedback has orthogonal delivery (`round_end`, `periodic`) and
  observation (`all`, `periodic`, `budgeted`) policies. A
  budget is a unit-cost cap and may be combined with periodic observation.
- Trackers record action-time reward/regret, while agents update only at the
  configured round boundary. There is no event-level random-delay scheduler or
  configurable post-horizon drain/censor policy.
- The current runtime rejects event-level `update_at=immediate`; only the frozen
  v1.1 compatibility layer may opt into that historical behavior.
- Explicit feedback policies are current-contract extensions. Frozen v1/v1.1
  must reject them rather than inherit them.
- `mode=replay` is additive and consumes a re-iterable chronological
  `logged_feedback` stream. Logged rewards are released to an agent only on a
  selected/logged action match; OPE scoring never creates agent feedback.
- Rating triplets are not true logged-bandit feedback. Their compatibility
  adapter is opt-in, synthesizes candidates deterministically, and must remain
  labelled `exploratory_only`; never infer propensities silently.
- Replay reports keep replay/IPS/SNIPS/DM/DR estimates under `off_policy` and
  never fabricate counterfactual reward/regret tracker fields. Weight clipping
  is reported separately from raw estimates.
- Chronological non-stationary windows/recency weighting are diagnostic,
  preserve agent state and source order, and remain disabled by default.
- Canonical task-set config lives under `evaluation.interaction`, including its
  nested schedule; old flat/sibling schedule keys are read-only aliases.
- Neutral plugin entry points are `bandit.agents`, `bandit.environments`, and
  `bandit.task_schedules`; package-specific groups remain compatibility aliases.
- The environment owns `n_tasks`/`task_ids`; schedule params cannot replace the
  environment task catalog or framework-selected seed.

## Workspace caution

`bash.exe.stackdump`, `outputs/`, and `reasonix.toml` are user-owned unrelated
files. Never stage them for project changes.

## Performance invariants

- Capability detection and runtime dispatch must agree: inherited scalar
  wrappers are compatibility fallbacks, not native vectorized paths.
- Optimizations must preserve per-seed RNG consumption, step/task-set barriers,
  and tracker ordering. Runtime parallelism requires a separate process-level
  resource and metric policy.
- Built-in multi-task environments keep separate private and public contexts so
  agent-side mutation cannot change pending outcomes. NumPy fancy indexing
  already creates the private feature buffer; do not add another `.copy()`
  before the required public-context copy.
- Native built-ins share token ownership/generation checks, public-context
  isolation, and strict integral action validation through `envs/_task_set.py`;
  do not fork equivalent private helpers back into individual environments.
- Sparse real-data lookup computes linear fallback rewards in one vectorized
  operation and overwrites observed ratings. Do not replace it with a dense
  user-item table by default; dense storage belongs to explicit matrix feedback.

## Metric availability conventions

- Metrics with unmet semantic prerequisites are reported as unavailable
  (`null` before aggregation; `available=false` after aggregation), never as
  fabricated zeroes or non-finite JSON values.
- Reward/CTR use the observed outcome. Pseudo-regret, normalized regret, and
  cold-start regret use the selected arm's conditional mean from
  `info.mean_reward` or `info.expected_reward`, falling back to the observed
  reward only for deterministic/third-party environments that omit both.
- Cluster accuracy is instantiated only for agents exposing
  `get_cluster_labels()`. CTR requires explicit binary/Bernoulli feedback;
  positive-reward rate remains available for general rewards. NDCG@1 requires
  non-negative reward gains, and NRR requires exact `mean_arm_reward` metadata.
- Every environment step must expose `opt_reward` or `optimal_reward`; evaluators
  reject missing oracle rewards instead of silently producing zero regret.

## Synthetic environment conventions

- Supported built-in vector distributions are `normal`, `uniform`, and `gmm`.
  Normal/uniform vectors reserve the final coordinate as a positive bias term.
- Missing `cluster_frequencies` means equal cluster weights. By default cluster
  sizes use deterministic largest-remainder allocation; set
  `cluster_frequency_sampling=True` for multinomial sampling.
- Cluster generation applies the configured theta-gap constraint before user
  assignment and, for GMM theta priors, adds component noise after assignment.
- `load_synthetic` owns the generated latent user/item state. Runtime clustering
  environments consume those bundle features and cluster ids directly, and
  subsampling must preserve them rather than re-fit SVD.
- Primary feedback types are `continuous`, `binary`, and `matrix`.
  `deterministic`, `deterministic_unclipped`, and `continuous_unclipped` are
  controlled baseline/diagnostic variants rather than the main benchmark axes.
- Contextual clustering/heterogeneous environments use one of five linear-model feedback
  types: `deterministic` clips the noise-free linear reward to `[0, 1]`;
  `deterministic_unclipped` returns the raw linear reward; `continuous` applies
  `noise_model/noise_scale` and then clips to `[0, 1]`;
  `continuous_unclipped` returns the raw noisy reward; and `binary` samples a
  fresh 0/1 reward directly from the linear expectation. Binary probabilities
  outside `[0, 1]` are rejected. `noiseless`, `noise_std`, and
  `reward_distribution` are legacy aliases.
- The fourth feedback type is `matrix`, implemented by `RealDataEnv`: read the
  `(user,item)` table entry directly, add no noise, and never use a linear
  fallback. Missing matrix entries are ineligible candidates; insufficient
  per-user coverage is an explicit error.
- `SyntheticLinearEnv` supports either shared arm parameters
  (`theta_scope=global`, shape `(n_arms, dim)`) or user-specific parameters
  (`theta_scope=per_user`, shape `(n_users, n_arms, dim)`). Its drift clock
  advances once per resolved interaction, including each event in a task set.

## MAB and sequential-dataset environment conventions

- `StochasticMABEnv` defaults to one user with global arm means. Multi-user
  runs choose `arm_mean_scope=global` for a shared `(n_arms,)` vector or
  `arm_mean_scope=per_user` for an explicit `(n_users, n_arms)` table.
- MAB result/context metadata maps Bernoulli, Gaussian, and deterministic
  distributions to canonical `binary`, `continuous_unclipped`, and
  `deterministic_unclipped` feedback types.
- `BanditDatasetEnv` consumes one loader event per requested task. Without a
  reward override, that event's reward vector is authoritative. A
  `reward_matrix` of shape `(n_arms,)` is global; shape
  `(n_users, n_arms)` is user-specific. In both cases loader contexts remain
  event-specific.
- Both environments reject ambiguous parameter-table shapes rather than
  broadcasting silently.

## Real-data environment conventions

- `DataBundle.meta["train_mask"]`, when present, must align one-to-one with
  `interactions`. Training rows are used for fitted features and empirical
  traffic; evaluation rows are reserved for environment lookup outcomes.
- Bundles without `train_mask` retain legacy unsplit behavior and must be
  reported as `legacy_unsplit` rather than presented as leakage-safe evaluation.
- Lookup candidates drawn from evaluation-observed items are an explicit
  simulator semantics, not true logged-bandit replay; canonical OPE requires the
  separate `logged_feedback` candidate/action/propensity contract.

## Arrival conventions

- `probability` arrival accepts explicit per-user non-negative weights and
  normalizes them; this is the canonical way to model each user's own arrival
  probability.
- Explicit empirical `counts` must have exactly one finite non-negative entry
  per user and positive total mass. Invalid inputs fail instead of silently
  becoming uniform traffic.
