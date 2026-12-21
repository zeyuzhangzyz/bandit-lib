# Changelog

All notable changes to bandit_lib are documented here.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
Versions follow [Semantic Versioning](https://semver.org/).

---

## [Unreleased]

### Added (local certification)
- Added `lc_club_l_pw` with pairwise provisional pools and a paper-kernel replay test.
- Added `bandit-lib tune` for budgeted compass search with held-out evaluation and
  `bandit-lib reproduce lc-club` for [paper experiments](docs/lc-club.md).
- Registered `lc_club_u`, `lc_club_l` and `phase_lc_club_l` with empirical
  certification, full-history direct-neighbor sharing and a runnable
  [example](configs/lc_club.yaml). Regression tests replay 2,048 actions per
  method and check the final graph against the LC-CLUB paper kernels.
- Added optional `tie_rtol` to `single_ucb_action`. It defaults to zero and
  preserves the existing exact-maximum rule for all other agents.

### Added (plugins)
- Campaign key `plugins:` and flag `--plugin`: Python files or modules that
  register agents, environments or metrics are imported before expansion and
  in every worker; the plugin's file name and code hash enter the task id.
- `register_tracker` / `unregister_tracker` and the `bandit.trackers` entry-point
  group; registered metrics are built in every run (constructor arguments
  `checkpoints`, `agent`, `env`, `n_steps` are passed when declared).
- `bandit-lib list --metrics`; `list` shows registered environments too.
- Campaigns reject unknown metric names; agents without `PARAMS` are checked
  against their constructor.
- `configs/clustering_sphere.yaml` and `examples/plugin/`.

### Performance
- Per-step cost of the clustering environments roughly halved (LinUCB on
  `clustering` with 40 fresh candidates, d = 10: about 60 to 34 µs per step):
  candidate ids and indices of fresh menus are built from cached parts, the
  available-action set is computed once (and not at all when every row is
  available), observation metadata is copied without `deepcopy` for flat
  values, row normalisation skips the `np.linalg.norm` wrapper, and
  probability-weighted arrivals reuse their cdf. Results are bit-identical
  (same random streams; checked on 168 agent/environment/arrival combinations,
  and by `tests/test_arrival_fast_choice.py` and `tests/test_env_fast_paths.py`).

### Changed (baseline fidelity)
- All linear agents now default to the UCB width `alpha * sqrt(x'M^-1x)` of the
  papers; `sclub`, `sclub_fast` and `uniscorn` used the quadratic width of the
  code released with UniCLUB. New parameters: `sqrt_width` (LinUCB-ind,
  LinUCB-global, CLUB, SCLUB, UniCorn, UniSCorn, LOCB), `normalize_theta` (CLUB,
  UniCorn) and `released_code` (LOCB).
- Presets `linucb_ind_released`, `linucb_global_released`, `club_released`,
  `unicorn_released`, `sclub_released`, `uniscorn_released` and `locb_released`
  reproduce the released code; `tests/test_reference_parity.py` checks that they
  choose the same arm as that code in every round on recorded streams.
- LOCB: defaults `gamma` 0.2 and `num_seeds` 20, as in the released code; the
  cluster counts start at 1 as there.
- COFIBA: graphs are updated every round by default (`check_interval` 1, was 5).
- NeuralUCB, NeuralUCB-ind, CNN-UCB: confidence width sqrt(sum lam*nu*g^2/U) as in
  the CNN-UCB repository the code follows (was nu^2*g^2/U); defaults nu 0.01 and
  lam 0.1 (CNN-UCB: lam 1e-5, the 2D MNIST setting); unused `train_iters` removed.
- CNN-TS: new parameter `m` (default 100) for the design scaling, as in the
  reference (it used `hidden`). NeuralTS and CNN-TS keep the elementwise diagonal
  update; the reference's `matmul(g, g.T)` on a 1-D g adds ||g||^2 to every entry.
- CNN-epsilon: fixed a crash when training on (C, H, W) contexts. A wrong
  `hidden` for the 2D CNN now raises an error naming the right value.
- Golden tests (`tests/test_neural_reference_parity.py`) pin NeuralUCB,
  NeuralTS, Neural-epsilon and EE-Net to the reference code's arms.
- Corrected citations: SCLUB (Li, Chen, Li & Leung, IJCAI 2019), COFIBA (SIGIR
  2016), LOCB (Ban & He, WWW 2021), NeuralTS (Zhang et al., ICLR 2021), CNN-UCB
  and CNN-TS (Ban et al., 2021).

### Added
- Experiment campaigns from one YAML/JSON file: `bandit-lib run <file>` expands
  settings x agents x seeds (with `sweep` grids) into tasks, writes one JSON
  record per task, skips finished tasks on the next call, and supports
  `--jobs`, `--shard I/N`, `--dry-run`, `--force` and `--set path=value`.
  `bandit-lib report <dir>` prints mean ± SE tables with optional paired changes
  against a baseline, and writes CSV and curve plots. Agent and environment
  parameter names are checked before anything runs. Example:
  `configs/campaign_example.yaml`.
- Compact recording: `ExperimentConfig(record_checkpoints=N, checkpoint_spacing=
  "linear" | "log")` makes the regret and reward trackers keep a running sum and
  its value at N rounds (`curve_rounds`, `curve_cumulative_<key>`) instead of
  every per-step value. Campaigns use it by default. The default (`None`) keeps
  the per-step series.

### Reproducibility

- Added stable component-keyed seed derivation for environment, arrival, agent,
  schedule, and Arena replay-source streams. Library results and Arena reports now
  preserve the resolved seed plan, explicit component overrides still win, and
  direct environment construction retains its historical `arrival_seed -> seed`
  fallback.
- Isolated every non-neural stochastic built-in agent from module-global NumPy
  state. Epsilon-greedy, Thompson sampling, UniCorn/UniSCorn exploration, LOCB
  seed users, and COFIBA's singular fallback now use a per-agent
  `RandomState(seed)`, and `reset()` replays the initial stream.
- Isolated all registered neural, CNN, and EENet agents from process-global
  NumPy and Torch random state. Seeded parameter initialization, epsilon
  exploration, training-order shuffles, and Thompson samples now use resettable
  per-agent streams.
- Declared the hidden framework seed capability on public agent adapters so the
  experiment runner injects each run's derived agent seed without exposing it as a
  tunable algorithm hyperparameter.
- Forwarded `BanditDatasetEnv.seed` to loaders by constructor capability. All
  built-in image and recommendation loaders now isolate menu/order sampling in
  private NumPy or Torch generators, and environment reset replays the same stream;
  strict third-party loaders remain compatible.

### Dynamic candidate menus

- Unified candidate/action alignment across every registered scalar selector.
  Prefiltered feature tables use local row ids, while legacy
  `available_actions` masks select an ordered subset from a full configured arm
  table. Ambiguous or invalid masks now fail explicitly.
- Selection normalization and all built-in environment resolution paths reject
  unavailable actions. Oracle reward/action and random-arm reward baselines are
  computed over the same available subset, including task-set and repeated-event
  execution.
- Masked CLUB/SCLUB packed selection now uses the scalar reference path. Neural,
  CNN, clustering, fixed-arm, and periodic-offline selectors preserve both
  strict subsets and full permutations, and one-dimensional shared contexts use
  the agent arm count rather than the feature dimension.
- Exported `single_ucb_action` and `single_disjoint_ucb_action` from the public and
  compatibility linear-kernel modules. Zero-exploration kernels skip unused
  confidence-width computation.

### Machine-readable Arena semantics

- The evaluation package now emits `bandit-evaluation-spec/v1` with explicit
  simulation/semi-synthetic/direct-replay type, expected versus observed reward,
  candidate generation, regret comparator, and cluster-label availability.
- Per-seed pre-action stream fingerprints verify paired arrivals and candidate
  menus across agents; Arena setting/protocol identities include the semantic
  descriptor and common stream identity, while legacy reports remain readable.
- The unified report viewer presents these definitions, pairing status, and
  provenance before quality/time/memory comparisons.

### Synthetic protocol geometry

- Added explicit `augmented_unit_sphere` and volume-uniform
  `augmented_unit_ball` feature laws. Both expose `(v, 1) / sqrt(2)` while the
  ball law preserves radial variation instead of normalizing it away.
- Added independent `theta_distribution`/`item_distribution` use with
  `candidate_policy: fixed_pool|fresh` in clustering environments. Fresh menus
  are sampled per interaction, carry interaction-unique candidate IDs for safe
  feedback/item routing, and are visualized directly in the web dashboard.
- Aligned top-level metrics with Arena semantics: regret uses conditional means,
  unavailable cluster/CTR/NDCG/NRR values are explicit rather than NaN or guessed,
  duplicate perspectives are deduplicated, and aggregators filter non-finite data.

### Recommendation representation diagnostics

- Added a leakage-safe SVD dimension sweep that creates model-selection
  validation only inside the snapshot training partition and leaves the original
  evaluation rows untouched. Row and `(user, item)` pair overlap are both rejected
  and reported as zero. Reports include sparse-matrix energy, held-out RMSE/MAE/R²,
  macro-user RMSE, clipping diagnostics, and factor size.
- Added JSON/CSV and four-panel figure outputs plus an optional learned-embedding
  MLP comparator. Its user/item embeddings are randomly initialized and optimized
  end to end; the MLP consumes only `[u, v]` and never reuses SVD factors. The
  neural comparator is explicitly an offline representation diagnostic rather
  than a NeuralUCB result.
- Added an A/B/C/D cold-start diagnostic. Models fit only core block A; disjoint
  support/query portions of B and C fold in unseen item/user factors, while D is
  never fitted and is time-filtered behind both supports when timestamps exist.
  Its linear comparator learns only independent U/V embeddings with dot-product
  prediction (no mean/bias terms and no SVD initialization): missing A entries
  never enter its loss, SparseAdam touches only observed entity rows,
  explicit L2 regularizes those rows, and B/C use ridge fold-in. The embedding MLP
  uses independently regularized AdamW core/fold-in stages.
- Moved neural diagnostic tensors to the selected device once per run and added
  explicit CUDA capability checks, large-batch GPU execution, device/memory
  provenance, a CUDA 12.8 environment setup script, and a tracked GPU run wrapper.

### Repeated-arrival event batches

- Added `TaskOccurrence`, `EventBatch`, unique event-id feedback routing, and an
  i.i.d.-with-replacement schedule with fixed, uniform, or Poisson per-slot
  arrival counts.
- Added `EventBatchEvaluator` with independent slot/event decision barriers,
  slot/event feedback triggers, periodic or budgeted observation, explicit
  pending-at-horizon reporting, and exact adaptation from atomic task-set
  environments.
- Added `frozen` and `pending_aware` within-batch policies. The latter updates
  action/exposure planning state without observing reward; LinUCB disjoint,
  global, and per-user variants keep pending and observed covariances separate.
- Extended MAB, Synthetic Linear, and Bandit Dataset environments with native
  multi-user task sets and global/per-user reward parameterizations. All six
  built-in environments now implement the direct repeated-event protocol; the
  unique-task adapter remains for third-party atomic-only environments.
- Exact native batches are no longer rematerialized, and pending LinUCB planning
  state uses keyed rank-one cleanup instead of rebuilding all remaining covariance
  after each release. The optional `observed` resolve status is backward compatible
  with original one-argument pending hooks.
- Added bounded-memory NumPy frozen-batch scoring and sufficient-statistic feedback
  for disjoint/global/per-user LinUCB, one-factorization-per-cluster frozen scoring
  for CLUB/SCLUB, vectorized CLUB edge checks and real-data rating lookup, plus a
  reproducible event-batch CPU profiler and semantic/call-count tests. CLUB/SCLUB
  feedback and structural changes remain sequential in event order.
- Promoted the semantics-free kernels to public
  `bandit_lib.agents.linear_batch`, including agent-supplied posterior grouping;
  the former private module remains an import-compatible re-export.

### Baselines

- Added `periodic_offline`, an offline-style empirical task-item routing-table
  baseline that stages released feedback and atomically republishes a frozen
  policy every configurable number of interactions. It supports step, round,
  and native task-set evaluation, including periodic environment feedback.

### Monorepo integration

- Imported the complete `bandit-docker-eval` history under
  `packages/bandit-docker-eval` while retaining its independent package version,
  CLI, Docker build context, and frozen contracts.
- Added one `uv` workspace and CI matrix for both distributions plus an
  end-to-end cross-package native task-set test.
- Unified documentation, environment exploration, experiment running, and
  Docker report visualization under `docs/web`.
- Consolidated the local web backend on the Flask/SSE implementation and kept
  the historical `bandit_lib.evaluation.web_server` import as a compatibility
  shim.
- Established `zeyuzhangzyz/bandit-lib` as the sole maintained GitHub
  repository and archived the former standalone `bandit-docker-eval`
  repository after preserving its complete development history in this
  monorepo.

### General task-set execution

#### Added

- Opaque task ids, `TaskSet`, atomic `ObservationBatch`, and full `Interaction`
  feedback records.
- A validated `Decision` record carrying optional action probabilities, scores,
  and policy metadata through step, round, task-set, and replay-compatible
  interaction paths. Epsilon-greedy exposes its exact propensity distribution.
- Independent task-schedule registration with sequential/block, scripted
  arbitrary-set, all-task/concurrent, and legacy participation schedules.
- `TaskSetEvaluator` with separate `decision_barrier` and `feedback_release`
  semantics, native-batch enforcement, and reported legacy compatibility.
- One shared `FeedbackPolicy` for round and task-set evaluation, with independent
  periodic delivery plus all/periodic/budgeted observation and auditable counts.
- Native atomic task-set support for clustering, heterogeneous-item, and
  real-data environments.
- Public environment registration/entry points and environment-first Runner
  construction, including structural propagation of task cardinality.
- Neutral cross-package plugin groups, structural DTO normalization, strict
  structural-parameter injection, environment-owned task catalogs,
  reset-generation batch safety, and opaque-task fairness tracking.

#### Compatibility

- The existing one-interaction `n_steps` evaluator remains the default.
- Legacy participation and round-evaluator names remain available; private
  arrival adaptation is isolated from the canonical task-set evaluator.
- Legacy benchmark helpers now inject structural defaults by declared
  constructor capability instead of environment/algorithm name lists.
- Plugin constructors that accept framework-derived fields only through
  `**kwargs` must declare those fields with `param_specs()` or `PARAMS`;
  unrestricted `**kwargs` is intentionally not treated as permission to inject.
- Statistical significance remains optional at runtime; install
  `bandit-lib[statistics]`. The development extra includes SciPy so the
  significance suite is exercised in CI.

#### Performance

- Task-set evaluation now dispatches through the capability selected at
  construction, bypassing inherited scalar batch wrappers and their temporary
  tuple allocations while preserving real batch overrides.
- `HeterogeneousItemEnv` computes per-arm expected rewards with an equivalent
  NumPy `einsum`; RNG consumption and feedback ordering are unchanged.
- Added a reproducible CPU-only profiler and semantic/call-path regression
  tests. On its documented 64-task workload, median scalar dispatch time fell
  26.7% and heterogeneous native-batch time fell 52.6%.

### Statistical rigor & clustering-evaluation upgrade — landed on `main` 2026-05-28 (commit `ccef2df`)

Brings the evaluation pipeline up to publication-grade rigor, aligning with the
reporting conventions of clustering-bandit literature (median±std, all-pairs
significance, oracle/independent bounds, ARI/F1 cluster recovery).

#### Added
- `src/bandit_lib/evaluation/statistics.py` — new statistics module:
  - `robust_summary` (mean / std / sem / median / IQR / 95% bootstrap CI).
  - `pairwise_significance` — all-pairs paired Wilcoxon signed-rank (default)
    or paired t-test, with Bonferroni multiple-comparison correction, Cliff's
    delta effect size, and median ranking. `format_significance_table` renders it.
  - `adjusted_rand_index` and `pairwise_f1` — permutation-invariant cluster-
    recovery metrics (ARI verified bit-equal to `sklearn.adjusted_rand_score`).
- `ExperimentResult.statistical_comparison(metric, key, ...)` and
  `ExperimentResult.collect_samples(metric, key)` — per-agent significance
  testing straight off a finished experiment.
- **Oracle clustering baseline** (`oracle` / `oracle_cluster`): cluster-pooled
  LinUCB using the environment's true clusters — an upper bound that brackets
  real clustering algorithms together with the existing `linucb_ind`
  (no-collaboration lower bound). New `agents/_impl/oracle_cluster_agent.py`;
  the runner injects ground truth via `set_ground_truth` for any env exposing
  `get_ground_truth()`.
- `AgentAdapter.get_cluster_labels()` / `set_ground_truth()` — expose a
  clustering agent's current user→cluster assignment / accept ground truth.
- **Fair single-parameter tuning** in `compare_agents(..., tune=True)`. Before
  the formal comparison it sweeps one exploration knob per agent (1-D grid over
  `DEFAULT_EXPLORATION_GRIDS` — e.g. LinUCB `alpha`, CLUB `alpha`, ε-greedy
  `epsilon`), picks the lowest-mean-regret value on a small `tune_runs` budget,
  then compares at the tuned settings — addressing the "unfair fixed
  hyperparameter" critique. Off by default; grids extended to clustering agents
  and overridable via `tune_grids=`. New helper `_tune_single_param`.
- `tests/test_statistics_and_oracle.py` (9 tests, incl. parallel reproducibility
  and single-param tuning).

#### Changed
- `ExperimentRunner._aggregate_results` now also reports `<metric>_median` and
  `<metric>_ci95` alongside the existing mean/std (additive — existing keys
  unchanged).
- `ClusterAccuracyTracker` now also records ARI and pairwise-F1 (not just
  majority-vote accuracy), accepts the agent at construction (the previous
  `result.info["_agent_ref"]` path was never populated, leaving the tracker
  dormant), and exposes `final_ari` / `final_f1`.
- `compare_agents` defaults to `n_runs=20` (was 5) and prints a significance
  table; pass `significance=False` to skip. Core `ExperimentConfig.n_runs`
  default is unchanged (still 5) to preserve the API.
- The experiment runner now seeds `numpy`, `random`, **and `torch`** per run
  (torch was previously unseeded — a reproducibility gap for neural agents).
- New `cluster_quality` (alias `cluster_accuracy`) metric wires the ARI/F1
  tracker into the runner when the env exposes ground-truth clusters.

#### Fixed
- **Parallel reproducibility.** `parallel=True` previously used a thread pool
  sharing the global NumPy RNG (many agents draw from `np.random.*`), so runs
  were not bit-reproducible. Parallel execution now uses **process isolation**
  (`ProcessPoolExecutor`) when it is safe — default registry factories and only
  built-in agents — giving each worker its own RNG so the per-run seed makes
  results bit-identical to sequential. The per-(agent, seed) compute was
  extracted into a picklable module-level `_execute_run`. Runs with custom
  factories or runtime-registered agents (which a spawned worker can't
  reconstruct) transparently fall back to the thread pool with a one-time
  non-reproducibility warning. Covered by
  `test_parallel_process_pool_is_reproducible`.

#### Notes
- `DEFAULT_N_RUNS = 20` (in `experiment.runner`) is the single knob for the
  comparison seed count; override per call with `n_runs=N` or an explicit
  `seeds=[...]` list.

### Docker evaluation split — landed on `main` 2026-04-17

Historically, the Docker evaluation harness was moved to its own repository:
[`bandit-docker-eval`](https://github.com/zeyuzhangzyz/bandit-docker-eval)
(first tag `v0.2.0`). This repo is the algorithm / environment / data
playground; fair Docker-isolated benchmarks live in the sibling repo and
pull algorithms in through a plug-in registry. `bandit-lib`'s built-in
agents auto-register there when both packages are installed side-by-side.

That split is retained here as historical release context. Current development
was consolidated back into this monorepo in August 2026; the standalone
repository is now archived.

The split was developed on `codex/docker-eval-v1-freeze` and fast-forwarded
into `main` on 2026-04-17; the feature branch has been deleted.

### Removed (moved to `bandit-docker-eval`)
- `docker/` directory (Dockerfiles + entrypoints)
- `configs/docker_benchmark*.yaml`
- `src/bandit_lib/evaluation/{benchmark_config,benchmark_runtime,docker_runner,_local_eval}.py`
- `src/bandit_lib/evaluation/v1/`, `v1_1/` (now thin-shell contracts in the new repo)
- `tests/test_{benchmark_config,benchmark_runtime,docker_eval_v1,docker_eval_v1_1}.py`
- CLI subcommands `benchmark` / `benchmark-v1` / `benchmark-v1.1` —
  replaced by the `bandit-eval` CLI in the sibling repo
- Top-level `bandit_lib.DockerBenchmark` re-export

### Added
- **Round-mode evaluation primitives** mirroring the docker-harness API so
  user code that targets either install works against the bare library too.
  - `bandit_lib.envs.participation` — `BernoulliUniform`,
    `BernoulliDistribution` (Beta / Uniform / LogitNormal / TruncatedNormal),
    `EmpiricalFrequency`, `register_participation` /
    `create_participation` factory, plus an entry-point hook
    (`[project.entry-points."bandit_lib.participation"]`).
  - `bandit_lib.evaluation.round_evaluator.RoundEvaluator` — slot-based
    interaction loop with `update_at='round_end'` (default — one batched
    update per non-empty slot via `agent.update_batch` when supported) or
    `'immediate'`. Falls back transparently to per-sample `update` for agents
    that do not implement batch updates.
  - Top-level re-exports: `bandit_lib.{ParticipationModel, BernoulliUniform,
    BernoulliDistribution, EmpiricalFrequency, register_participation,
    RoundEvaluator, UPDATE_AT_ROUND_END, UPDATE_AT_IMMEDIATE}`.
  - `tests/test_participation.py` and `tests/test_round_evaluator.py`.
- `src/bandit_lib/agents/params.py` — public `PARAMS` registry for agents
- `tests/test_agent_param_schema.py` — regression tests for the parameter schema
- Top-of-README banner pointing to the sibling `bandit-docker-eval` repo
- `.gitignore`: `*.stackdump`, `results_*/`, `docker-eval-repo/`

### Fixed
- `.github/workflows/ci.yml` — removed stale reference to the now-moved
  `tests/test_benchmark_runtime.py` in the NumPy 2 compatibility job

---

**Earlier unreleased work** (predates the split, still un-versioned):

### Added
- **Contextual Linear environment** — unified environment with presets (`single_user`, `clustering`, `heterogeneous`, `custom`) replacing separate clustering/heterogeneous environments
- **Non-stationary support** — `drift_type` parameter (`none`, `smooth`, `abrupt`) with configurable `drift_rate`
- **Real data integration** — auto-detect LOCB MovieLens/Yelp `.npy` files; `feature_mode` toggle (precomputed vs decompose)
- **Decomposition methods** — PCA, NMF, random projection transforms (in addition to existing SVD)
- **FrequencyArrival** — user arrival proportional to interaction counts from logged data
- **CLI env guard** — `real_data`/`bandit_dataset` rejected from CLI with actionable error
- `tests/test_cli_and_realdata.py` — 13 regression tests for CLI smoke, RealDataEnv triplets, and non-stationary drift
- `ACKNOWLEDGMENTS.md` — credits to 20+ open-source projects and research groups

### Changed
- CLI entry point renamed from `bandit` to `bandit-lib` (avoids collision with PyCQA Bandit)
- Dashboard: 3 environment tabs (MAB, Contextual Linear, Real Data) instead of 5
- Dashboard: preset selector applies parameter presets and locks fields when not in custom mode
- Dashboard: pipeline section redesigned as vertical timeline with step connectors
- Dashboard: controls auto-hide/lock based on current settings (drift_type, preset, data_source, feature_mode)
- `RealDataEnv.step()` — fixed interaction indexing to use triplet lookup with dot-product fallback for sparse logs
- `SECURITY.md` — scope updated to acknowledge local dashboard HTTP server; actionable reporting contact added
- CI: `--cov-fail-under=45` coverage gate; test count 64 → 77

### Previous (v0.2.0 hardening)
- `pyproject.toml` — package manifest with dependency upper bounds
- `LICENSE` — MIT license file
- `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md` — open-source metadata
- `.github/workflows/ci.yml` — GitHub Actions CI (pytest + ruff, Python 3.9/3.11/3.12)
- `tests/test_agents.py` — smoke tests for all classical and clustering agents
- `tests/test_envs.py` — smoke tests for synthetic and contextual environments
- `OSS_DOCS.md` — architecture & module reference (was referenced in CONTRIBUTING.md but missing)
- `CODE_OF_CONDUCT.md` — Contributor Covenant 2.1
- `.github/ISSUE_TEMPLATE/` — bug report and feature request templates
- `.github/PULL_REQUEST_TEMPLATE.md` — standardised PR checklist

### Changed
- `core/types.py`: renamed `ExperimentConfig` → `SingleRunConfig` to remove collision with the multi-run `experiment.config.ExperimentConfig`
- `bandit_lib/__init__.py`: now exports `SingleRunConfig` cleanly; `ExperimentConfig` resolves unambiguously to the multi-run variant
- `agents/_impl/base_agent.py`: renamed internal class `BaseBanditAgent` → `LegacyBanditAgent` to surface the dual-interface design; new agents should extend `core.agent.BaseBanditAgent` instead
- `cli.py`: fixed three bugs — list dispatch now respects `--envs` flag; parameter split uses `split("=", 1)`; errors now exit with code 1
- `pyproject.toml`: pinned dependency upper bounds (`numpy<3.0`, `networkx<4.0`, `matplotlib<4.0`, `pyyaml<7.0`, `torch<3.0`) for reproducibility
- `.github/workflows/ci.yml`: added `--cov=bandit_lib --cov-report=xml` to pytest step; extended matrix to Python 3.12
- `cli.py`: ASCII fallback for ✓/✗ symbols on non-UTF-8 terminals (Windows GBK)
- `__init__.py`: `__version__` now read from package metadata via `importlib.metadata` (single source of truth)
- `requirements.txt`: replaced stale pinned deps with a comment pointing to `pyproject.toml`
- `envs/distributions.py`, `core/distributions.py`, `data/storage.py`: fixed ruff F401/I001 lint errors

### Deprecated
- `experiment/runner.py` — use `experiment/runner_v2.py` for new experiments
- `evaluation/evaluator.py` — use `evaluation/evaluator_v2.py`
- `evaluation/visualization.py` — use `evaluation/visualization_v2.py`

---

## [0.2.0] — 2025 (approx.)

### Added
- Enhanced experiment runner (`experiment/runner_v2.py`) with parallel execution, progress tracking, and comprehensive result aggregation
- Enhanced evaluator (`evaluation/evaluator_v2.py`) with tracker-based metrics (regret, reward, time)
- Enhanced visualization (`evaluation/visualization_v2.py`) with confidence interval plots and summary tables
- Exploration-first workflow (`experiment/exploration.py`) for benchmarking hyperparameter grids
- UniCorn and UniSCorn agents (ICLR 2025)
- YAML configuration support (`configs/`)
- Interactive experiment dashboard (`examples/experiment_dashboard.py`)
- Research pipeline demo (`examples/demo_research_pipeline.py`)
- `ExperimentConfig` builder API (`experiment/config.py`) with presets

### Changed
- Unified public API in `bandit_lib/__init__.py` (`run_experiment`, `compare_agents`, `run_ablation`, `run_cross_validation`)
- `AgentAdapter` bridge (`agents/adapter.py`) separates public `ArmContext`-based interface from internal `_impl/` implementations

---

## [0.1.0] — 2024 (approx.)

### Added
- Initial framework: `core/`, `agents/_impl/`, `envs/`, `evaluation/`, `experiment/`
- Classical agents: LinUCB, UCB1, ε-Greedy, Thompson Sampling
- Clustering agents: CLUB, SCLUB, COFIBA, LOCB
- Neural agents: NeuralUCB, EE-Net, NeuralTS, NeuralEpsilon, CNN variants
- Synthetic and clustering bandit environments
- Basic experiment runner and visualization
- CLI via `__main__.py`
