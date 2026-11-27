# bandit-lib development notes

Conventions for contributors and coding agents working in this repository.
User-facing documentation is in `README.md`, `docs/` and `CONTRIBUTING.md`.

## Repository

- Purpose: monorepo for the general bandit algorithm library, interactive web
  tools, and the reproducible Docker evaluation arena.
- Default branch: `main`
- Source package: `src/bandit_lib`
- Evaluation package: `packages/bandit-docker-eval`
- Unified web app: `docs/web`; launch with `python scripts/run_web_dashboard.py`
- Workspace install: `uv sync --extra dev --extra benchmark`. The `dev` extra
  includes the non-neural scientific stack used by tests and analysis
  (`scipy`, `pandas`, and `scikit-learn`); the lighter `data` extra includes
  `pandas` and `scikit-learn` for dataset preparation without development tools.
- To test the complete monorepo with optional CPU PyTorch without changing the
  base environment, use
  `uv run --isolated --all-packages --frozen --extra neural --extra dev python -m pytest tests -q`.
  The `--all-packages` flag is required because root integration tests import
  `bandit_docker_eval` from the workspace member.
- Library tests: `python -m pytest tests -q`
- Arena tests: `python -m pytest packages/bandit-docker-eval/tests -q`
- Library lint: `python -m ruff check src tests`
- Arena lint: run `python -m ruff check src tests docker/entrypoint.py` from
  `packages/bandit-docker-eval`.
- Current image build: run `docker build -t bandit-eval -f docker/Dockerfile .`
  from `packages/bandit-docker-eval`.

## Package boundary

- `bandit_lib` owns algorithms, exploratory execution, and the interactive
  dashboard.
- `bandit_docker_eval` owns canonical benchmark execution, report generation,
  Docker isolation, and frozen contracts. It may auto-load `bandit_lib` agents,
  but its environment/metric semantics must not change implicitly with the
  library package.
- One Git repository coordinates changes and CI; the two distributions keep
  independent versions and release artifacts.
- The report viewer is canonical at `docs/web/benchmark.html`; it accepts an
  `arena_index.json`, individual `benchmark_report.json`, or complete
  `framework_smoke_summary.json`. Its zero-dependency bilingual viewer provides
  protocol filtering, quality/time/memory Pareto plots, metric definitions, and
  connectivity visualization. Do not create a second frontend under the arena
  package.
- Frozen v1/v1.1 images remain authoritative by digest. Monorepo relocation must
  not silently extend those contracts.
- The arena member declares a workspace-only `bandit-lib` source for monorepo
  development. Standalone package/image installation must ignore that mapping;
  the current Dockerfile deliberately uses `uv pip install --no-sources`.

## Arena result identity and efficiency

- Current-contract reports carry `setting_id` and `protocol_id`; the maintained
  index schema is `bandit-arena/v1`. A setting fixes dataset/reward/environment/
  interaction semantics. A protocol additionally fixes horizon, seeds,
  perspectives, evaluation revision, image, hardware identity, and resource caps.
- Current reports normalize the executed task under
  `meta.evaluation_spec` (`bandit-evaluation-spec/v1`): evaluation type, expected
  and observed reward, candidate generation, regret comparator, and cluster-label
  availability. Built-ins expose this through optional `get_protocol_spec()`;
  third-party environments without it remain runnable with explicit `unknown`
  fields, and pre-schema reports display as `legacy` without identity drift.
- `meta.stream_digests` fingerprints the pre-action task/event and candidate stream
  per seed and verifies equality across requested agents. It must exclude actions
  and rewards. Optional true-label hashes are included when clusters exist.
  `meta.provenance`/`arena.provenance` retain available dataset/config/evaluator/
  image identities; unavailable values remain null rather than inferred.
- `bandit-eval benchmark` maintains `output.arena_filename` next to the ordinary
  report. `bandit-eval arena --reports ... --output ...` imports or merges older
  reports. Copied legacy reports receive stable `legacy_unknown` resources rather
  than inheriting the importer machine.
- Formal Docker efficiency comparisons use `docker.run_isolation: agent_seed`,
  one capped container for every `(setting, agent, seed)`. `dataset` isolation is
  compatibility/smoke mode and is not efficiency-comparable. Local runs are
  explicitly `local_uncontrolled`.
- Efficiency reports distinguish evaluator interaction time, agent construction,
  and algorithm end-to-end time. Peak process RSS is sampled during construction
  and evaluation; cgroup peak is supplementary when available. Missing memory is
  valid for legacy records but excludes them from memory-aware Pareto fronts.
- Run formal Arena benchmark matrices from a tracked run script and record
  resources, output location and overwrite behavior with the results.

## General interaction contract

- Algorithms, environments, and task-set schedules are independently
  registered components.
- A schedule chooses only the active task ids in `S_t`; it must not depend on
  an algorithm or dataset name.
- A task-set environment implements `reset`, `prepare_task_set`, and
  `resolve_task_set`; scalar compatibility belongs in an adapter, not the
  canonical evaluator.
- `decision_barrier`, feedback observation, and feedback delivery are separate
  semantics. `feedback_release` is the legacy event/task-set-end alias; the
  canonical `FeedbackPolicy` also supports periodic delivery and periodic or
  budgeted observation across round and task-set evaluators.
- `Decision` is the canonical action record. Exact policy probabilities belong
  in `Decision.probabilities`; scalar `select_arm` remains a compatibility API.
  `Interaction.action` must always agree with `Interaction.decision.action`.
- A prefiltered `ArmContext.features` table omits `available_actions` and uses
  local row ids. The legacy/global-id form keeps the full configured arm table
  and places an ordered unique subset in `meta["available_actions"]`; never attach
  global ids to an already filtered table. Mask order defines deterministic
  tie-breaking.
- Agent selection, pending-decision validation, environment resolution, oracle
  reward/action, and random-arm baselines must use the same candidate set.
  Packed paths must either preserve explicit action ids or fall back to scalar
  selection when a mask is present.
- Non-neural stochastic agents own a private NumPy `RandomState` seeded by the
  runner or constructor. Their `reset()` must replay that stream and must not read
  or mutate module-global `np.random` state. Keep the legacy `RandomState` sampling
  law unless an explicit versioned RNG migration is intended.
- Neural and CNN agents follow the same NumPy rule and isolate PyTorch parameter
  initialization and explicit stochastic sampling in per-agent streams. Their
  `reset()` must replay both streams without consuming process-global NumPy or
  Torch RNG state.
- Modern library and Arena runs treat the public run seed as a replicate key, not
  as one shared random stream. Under `bandit-component-seeds/v1`, stable keyed
  hashes derive environment, arrival, agent, and schedule seeds; Arena also derives
  a replay-source seed. Keep the two package implementations semantically
  identical and covered by parity anchors. Explicit component seeds take
  precedence and resolved plans belong in `RunResult.component_seeds` or
  `meta.component_seeds`.
- Built-in environments accept a separate `arrival_seed`. Runners supply the keyed
  arrival stream, while direct construction with `arrival_seed=None` must continue
  to fall back to `seed` so historical constructor behavior does not drift.
- `BanditDatasetEnv.seed` is forwarded only when a registered loader declares seed
  support. Built-in NumPy menu samplers and Torch `DataLoader` shuffling own private
  generators, and environment reset must recreate the same seeded loader stream.
  Do not let agent initialization or selection consume the dataset-order RNG.
- `n_tasks` is the canonical task count; `n_users` is a compatibility input
  for existing multi-user algorithms.
- `TaskSet` remains a unique active-task set. Repeated i.i.d. arrivals must use a
  separate event-batch contract with unique event ids and repeatable task/user
  ids; do not encode occurrences as fake task identities in public APIs.
- Interaction batch size, feedback delivery cadence, packed tensor execution,
  and algorithm structure-update cadence are independent. Batch-end CLUB/SCLUB
  variants must not be reported as sequential baselines unless equivalence is
  explicitly established.
- Public semantics-free linear batch kernels live in
  `bandit_lib.agents.linear_batch`. They may chunk and pack regular contexts,
  group by an agent-supplied posterior index, score UCB actions, and aggregate
  sufficient statistics; user/cluster/neighbor identity and all feedback or
  structure-update semantics remain owned by the calling agent.
- Per-slot arrival multiplicity is an environment/schedule property. Never emulate
  a feedback, refit, or structure-update interval by changing that multiplicity;
  support slot-count and event-count triggers explicitly when both are useful.
- Delayed event batches may use either frozen decisions or an explicitly declared
  pending-aware planning policy. Pending-aware selection may update batch-local
  exposure counts or a planning covariance after an action, but observed-reward
  statistics and persistent learned state change only when feedback is delivered.
  Keep planning and observed covariances separate so confidence is not silently
  reduced by outcomes that have not arrived.
- Repeated occurrences of one user share learned user state but retain distinct
  event ids, contexts, actions, and feedback records. Route delayed feedback by
  event id, and report slot, event, observed-feedback, and structure-update clocks
  separately rather than overloading one counter named `t`.
- The exploratory library's public repeated-arrival path is
  `EventInteractionSpec` -> `EventBatchSchedule` -> `EventBatchEvaluator`.
  `IIDEventSchedule` supports fixed, discrete-uniform, and Poisson arrival counts;
  `FeedbackTrigger` supports `every_slots` and `every_events`. There is no implicit
  horizon drain.
- Pending-aware agents receive `record_pending_decisions` after each committed
  action. On release, observed feedback is applied first and then
  `resolve_pending_decisions(event_ids, observed=True)` removes the corresponding
  planning state. The optional keyword distinguishes delivered feedback from
  rollback/unobserved removal; the evaluator retains compatibility with the
  original one-argument hook. Agents without both hooks must be rejected rather
  than silently treated as pending-aware.
- All six library environments implement both atomic task sets and direct native
  repeated event batches. `require_native_event_batch=True` therefore succeeds for
  every built-in environment; the exact task-set adapter remains for third-party
  environments that implement only the unique-task protocol.
- Existing `n_steps` evaluation remains the backward-compatible default.
- Neutral plugin entry points are `bandit.agents`, `bandit.environments`, and
  `bandit.task_schedules`; package-specific groups remain compatibility aliases.
- The environment owns the task catalog. Schedule params must not override
  `n_tasks`, `task_ids`, or the framework-selected seed.

## Synthetic geometry conventions

- Keep historical distribution names and seeded behavior stable. Use
  `augmented_unit_sphere` or `augmented_unit_ball` when the intended final vector
  is `(v, 1) / sqrt(2)`; `dim` is the final dimension and the random base has
  dimension `dim - 1`.
- The augmented unit-ball law is uniform by volume and must retain its sampled
  radius. Do not pass it through unconditional row normalization.
- Configure user/cluster parameters and arms independently with
  `theta_distribution` and `item_distribution`. Matching augmented laws with
  unit scale imply expected linear rewards in `[0, 1]`.
- `candidate_policy=fixed_pool` uses persistent global item ids.
  `candidate_policy=fresh` samples a new menu per interaction and exposes only
  menu-local `item_indices` plus interaction-unique `candidate_ids`; ground truth
  must report `arm_pool=None`, candidate scope, and identity scope explicitly.
- Pseudo-regret uses the selected arm's conditional mean from `mean_reward` or
  `expected_reward`, never the sampled binary/noisy observation when that mean is
  available.

## Periodic offline baseline

- `periodic_offline` is implemented by `PeriodicOfflineRouteAgent`. It stages
  only empirical sufficient statistics and serves from a frozen task-item table.
- `update_interval` counts feedback interactions already released to the agent;
  it is independent of the environment's periodic delivery interval.
- A released `update_batch` is indivisible and can publish at most one table
  after the full batch. Diagnostics use `staged_feedback` for received samples
  not yet reflected in the deployed table; do not call these environment-pending
  outcomes.
- Dynamic pools of persistent items must expose stable IDs through
  `ArmContext.meta["item_indices"]`. Truly fresh per-interaction synthetic arms
  additionally expose interaction-unique `candidate_ids`; item-keyed baselines
  must prefer them and reject interaction-scoped contexts that omit them. Fixed-arm
  environments may use local arm positions. Unseen routes fall back through item,
  task, global, and prior means.

## Performance profiling

- Reusable CPU-only task-set profiler:
  `scripts/benchmarks/profile_task_set_efficiency.py`.
- Reusable repeated-arrival/event-batch profiler:
  `scripts/benchmarks/profile_event_batch_efficiency.py`.
- Generated profiles go under `profile_output/` and are intentionally ignored.
- Keep `CUDA_VISIBLE_DEVICES` empty and set `OMP_NUM_THREADS=1`,
  `OPENBLAS_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` for comparable CPU
  micro-profiles.

## Recommendation data

- Raw datasets are read from a root directory given on the command line or by
  `BANDIT_DATA_DIR`; `docs/DATA.md` lists the sources, download steps and
  licence terms. Supported primary sources are MovieLens-32M, Yelp review JSON,
  Last.fm HetRec 2011, Amazon Reviews 2023 category JSONL, and KuaiRec small/big
  matrix CSV.
- The common in-memory schema is `(user_id, item_id, reward)` with optional
  timestamps. Use `prepare_recommendation_data` for remapping, converged k-core,
  per-user splitting, and train-only sparse randomized SVD.
- Public Last.fm loaders are registered as `lastfm` / `lastfm_2k` in both
  distributions. They accept either the raw root or the folder containing
  `user_artists.dat` and support bounded continuous or binary feedback.
- Public `amazon_reviews_2023` (`amazon_2023` alias) and `kuairec` loaders are
  registered in both distributions. They preserve timestamps, use train-only
  sparse factors, and expose explicit bounded continuous/binary transforms.
- The web Runner accepts a real-data path explicitly; `BANDIT_DATA_DIR` is the
  backend fallback. Do not hard-code machine-specific paths into benchmark configs.
- `scripts/prepare_raw_datasets.py` remains the historical raw-preparation entry.
  New distributable builds use `scripts/prepare_recommendation_snapshots.py` and
  the `data` extra. Its default user tiers are 1k/10k/100k; artifacts use sparse
  columnar interaction arrays, deterministic ZIPs, and a SHA-256 manifest.
- `scripts/fetch_recommendation_snapshot.py` selects the smallest published tier
  not below the requested user count and deterministically materializes an exact
  intermediate size. A 5k request uses 10k; a 50k request uses 100k. Tiering is by
  users, while the sparse item set follows retained interactions.
- The tracked CPU-only launch wrapper is
  `scripts/runs/prepare_recommendation_snapshots.sh`. Building
  real-data snapshots is a long batch job: check the sources, tiers, variants
  and output directory before launching it.
- Validate a finished release with the tracked CPU-only wrapper
  `scripts/runs/validate_recommendation_snapshots.sh`. It recomputes
  archive hashes, checks ZIP CRC, loads all snapshots, and writes validation JSON,
  log, and provenance files beside the release manifest.
- Representation selection uses `scripts/analyze_recommendation_fit.py`. It takes
  model-selection validation only from the snapshot training partition, fits one
  nested randomized-SVD path, rejects both row-level and `(user, item)` pair-level
  fit/validation overlap, and leaves the original evaluation rows untouched.
  The tracked CPU-only wrapper is
  `scripts/runs/recommendation_fit_sweep.sh`.
- The optional neural comparator learns randomly initialized user/item embeddings
  end to end and feeds only their concatenation `[u, v]` to its MLP. It must not
  initialize from or reuse SVD factors. This is an offline representation
  diagnostic, not NeuralUCB. Its formal fit sweep uses the complete inner-training
  and validation partitions; row caps are smoke-test controls because subsampling
  may leave otherwise known entity embeddings untrained. PAK-UCB/RFF-UCB are
  per-fixed-arm kernel regressors;
  do not present them as SVD reconstruction models or apply per-item state to a
  changing large recommendation catalog without a separately specified protocol.
- Cold-start representation selection uses
  `scripts/analyze_recommendation_block_fit.py`: fit A only; use entity-grouped,
  pair-disjoint B/C support rows solely to fold in unseen item/user factors; score
  B/C query; and never fit D. With timestamps, D is retained only after both
  relevant support histories. The original snapshot evaluation partition remains
  untouched. The linear comparator contains only independently initialized user
  and item embeddings with dot-product prediction; it has no mean/bias terms and
  no SVD initialization. Missing A entries are excluded from the objective, and
  SparseAdam updates only
  observed entity rows with explicit L2, and B/C factors use ridge fold-in. The
  independent embedding MLP uses AdamW weight decay for both core training and
  compact fold-in embeddings.
- The tracked local GPU wrapper is
  `scripts/runs/recommendation_block_fit_gpu.sh`. It targets one
  explicitly selected CUDA device, keeps all neural interaction tensors resident
  on that device, uses large batches, and records JSON/CSV/PNG/provenance plus a
  retained log.
- The stronger learned-ID pilot is tracked as
  `scripts/runs/recommendation_residual_neumf_gpu.sh`. It compares a
  `bias_dot` ablation with `residual_neumf` at `d=8,16,32`. The residual model
  explicitly contains global/user/item biases and the dot score, then adds a
  zero-initialized shared MLP over `[u, v, u*v, abs(u-v)]`. Continuous B/C factors
  and biases are ridge-initialized before smaller-batch AdamW adaptation. Treat a
  win over pure U/V as bias-plus-model improvement; claim nonlinear benefit only
  if residual NeuMF also beats the matched bias-dot ablation.
- The first MovieLens continuous 1k A/B/C/D run used seed 42 and found
  pure masked MF strongest at `d=8` on B, `d=32` on C, and `d=16` on D. Treat
  `d=16` as a provisional balanced choice only; repeat seeds and regularization
  checks before freezing a representation setting.
- The seed-42 structured-model pilot found mean B/C/D RMSE 0.184051 for
  best pure U/V, 0.179906 for `bias_dot d=8`, and 0.180299 for
  `residual_neumf d=8`. Bias-dot is the provisional leader, but this is one seed.
  Do not claim neural benefit: residual NeuMF was 0.22% worse than matched
  bias-dot, and larger dimensions lowered fit/support error while worsening B
  query. Add known-known and support-stratified diagnostics before multi-seed
  calibration.
- Rating/count triplets define lookup/matrix simulations. Call data "logged
  bandit replay" only when each event also supplies its historical candidate
  set, logged action, and behavior propensity.
