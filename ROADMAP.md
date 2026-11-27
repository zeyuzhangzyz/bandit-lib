# Roadmap

## Goal

Maintain one coherent bandit monorepo that supports fast algorithm development
and independently versioned, reproducible Docker evaluation across singleton,
block/meta, sequential multi-task, arbitrary active-set, collaborative, and
federated-style interaction.

## Current stage: monorepo and general task-set foundation

- `bandit-lib` and `bandit-docker-eval` share one Git history, workspace, CI,
  documentation site, and integration tests while remaining separate Python
  distributions.
- The unified site provides documentation, environment exploration, experiment
  execution, and a client-side Docker benchmark report viewer.
- The documentation presents the repository as an academic baseline library and
  uses neutral descriptions for algorithms, environments, feedback mechanisms,
  experiment execution, and report metrics.
- The arena retains its own versioned environments/metrics and frozen Docker
  contracts; importing library agents does not change evaluation semantics.

- Public opaque `task_id`, `TaskSet`, `ObservationBatch`, and `Interaction`.
- Independent task-schedule registry with sequential, blocked, scripted,
  all-task, and legacy participation adapters.
- Atomic environment protocol and native implementations for the built-in
  multi-task environments, including global/per-user MAB means, Synthetic theta,
  and Bandit Dataset reward tables.
- One task-set evaluator with explicit decision and feedback semantics.
- A repository-owned repeated-arrival reference path now keeps unique event ids
  separate from repeatable task ids, samples fixed/uniform/Poisson arrival counts,
  triggers feedback by slot or event count, and exposes frozen versus
  pending-aware batch decisions. Built-in LinUCB variants maintain separate
  observed and pending planning covariance. Exact native batches are not copied,
  all six built-in environments implement direct repeated-event preparation, and
  keyed rank-one pending cleanup avoids full covariance reconstruction.
- Environment-first experiment construction and public environment registry.
- Structural cross-package task-set/batch validation, neutral plugin discovery,
  and environment-owned task catalog enforcement.
- Reset-generation validation for native batches and task-aware fairness metrics.
- Capability-directed evaluator dispatch and vectorized heterogeneous reward
  computation with reproducible CPU profiling.
- Regular frozen `B x K x d` batches use the public, algorithm-neutral
  `bandit_lib.agents.linear_batch` kernels for all three LinUCB variants and reuse
  one factorization per cluster for CLUB/SCLUB. The same grouped kernel accepts an
  agent-owned user, cluster, or neighbor-posterior index. Released LinUCB feedback
  aggregates exact sufficient statistics; CLUB/SCLUB feedback and structure
  changes intentionally retain sequential event order.
- Repository-owned `Decision` records now carry validated policy probabilities
  through step, round, task-set, interaction, and replay paths. Round and
  task-set evaluation share one independent delivery/observation policy, while
  scalar actions and `feedback_release` remain compatibility aliases.
- Dynamic candidate menus now have one repository-wide contract: prefiltered
  tables use local ids, full tables may carry an ordered global-id mask, every
  registered selector shares the same normalization, packed paths fall back when
  needed, and built-in environment oracles use exactly the selectable subset.
- All built-in stochastic agents and bandit-dataset loaders now use isolated,
  resettable NumPy/Torch streams, with seeds injected by declared capability.
  Library and Arena runners now split each replicate seed into stable keyed
  environment, arrival, agent, schedule, and (Arena) replay-source streams, retain
  explicit overrides, and publish the resolved plan in result provenance.
- One recommendation-interaction preparation contract with ID remapping,
  converged k-core filtering, per-user chronological/random splits, train-only
  sparse factorization, and matching library/arena behavior.
- Native raw Last.fm HetRec, Amazon Reviews 2023, and KuaiRec support alongside
  MovieLens and Yelp, including explicit continuous/binary transforms,
  chronological splitting when timestamps exist, dashboard controls, direct
  arena loading, and cross-package parity fixtures.
- A periodic offline-style baseline publishes a frozen empirical task-item
  routing table from released feedback, with task/item/global cold-start
  fallbacks and independent environment-delivery versus agent-refit clocks.
- Synthetic clustering now separates parameter geometry, candidate geometry, and
  menu lifetime. The explicit bias-augmented sphere and volume-uniform ball laws
  can be selected independently for theta and arms; menus can come from a
  persistent pool or be freshly sampled per interaction with generation-safe
  identities. Arena keeps known-gap generation and binary/clipped/unclipped
  feedback orthogonal to those choices, and reports conditional-mean
  pseudo-regret rather than observation-noise regret.
- Recommendation data can be published independently of raw sources as versioned
  1k/10k/100k-user sparse snapshots. Manifests carry SHA-256 checksums, both
  packages load the compact columnar layout, and intermediate user counts derive
  deterministically from the smallest larger tier.
- Recommendation representation diagnostics now separate SVD training-matrix
  energy from model-selection validation quality, preserve the final evaluation
  split, sweep latent dimension, and optionally compare an independently trained
  user/item-embedding MLP whose input is only `[u, v]`.
- Cold-start diagnostics now fit only matrix block A, divide B/C by unseen entity
  into support/query fold-in roles, and reserve D from fitting. Timestamped D rows
  must occur after both supports. The linear comparator optimizes a pure U/V
  masked dot-product objective only on observed A triples using sparse updates,
  explicit L2, and ridge fold-in. Learned-ID ablations now separate the original
  concat MLP, a global/user/item-bias dot model, and a residual NeuMF model that
  explicitly contains the bias-dot score. Structured models use ridge-initialized
  unseen factors/biases before AdamW support adaptation so nonlinear gains can be
  distinguished from bias terms and optimization failure.
- The first controlled seed-42 pilot found mean B/C/D RMSE 0.184051 for the best
  pure U/V point, 0.179906 for bias-dot, and 0.180299 for residual NeuMF. Treat the
  improvement as a bias-and-fold-in result; the current residual MLP is not a
  promoted representation path because it failed to beat matched bias-dot.
- Versioned Arena indexes now separate stable setting, protocol, candidate, and
  run identities; formal Docker mode isolates every algorithm seed, records
  interaction/end-to-end time and peak RSS, computes two- and three-objective
  Pareto fronts, and exposes them in the bilingual report viewer. Legacy reports
  remain visible with explicit unknown/uncontrolled efficiency provenance.

## Architecture policy: learn from ecosystems, keep an independent core

- Study mature projects for specific separation-of-concerns lessons: policy and
  neighborhood composition, logged-data/OPE boundaries, event-log contracts,
  reproducible simulation configuration, and composable user-response models.
- Keep this repository's canonical model independent: `ProblemSpec`, task sets,
  observation batches, interactions, feedback policy, dataset snapshots, and
  Arena identities define the semantics. No external library's public API becomes
  the internal protocol merely for compatibility.
- Prefer optional adapters when an external implementation is useful as a
  comparison baseline. Adapters translate at the boundary and must report any
  semantic downgrade; evaluators and environments remain free of project-name or
  algorithm-name branches.
- Reimplement common algorithms against the local contracts when a readable,
  testable baseline is needed. Any direct port or reused code must be isolated,
  license-compatible, attributed, and covered by equivalence tests.
- Judge improvements by semantic clarity, reproducibility, extensibility, and
  measured quality/time/memory—not by the number of algorithms or claims of being
  universally better than another library.
- Keep unique active-task sets distinct from ordered request batches. Repeated
  arrivals use globally unique event ids plus repeatable task/user ids; they do
  not weaken the uniqueness invariant of mathematical `TaskSet` values.
- Treat batch formation, feedback delivery, packed tensor execution, and
  algorithm-specific structural updates as separate layers. A batch-optimized
  agent must declare whether it preserves a frozen-batch scalar reference or
  implements a distinct batch-end algorithm variant.
- Keep four clocks explicit: logical slots, arrival events, released feedback,
  and model/structure updates. Time-periodic schedules trigger on slots and have
  variable event counts when arrivals are stochastic; sample-periodic schedules
  trigger on event or released-feedback counts. Neither is implemented by
  rewriting the arrival process.
- Within a delayed batch, distinguish a fully frozen decision policy from a
  pending-aware policy. The latter may change later actions using known contexts,
  selected actions, exposure counters, or a separate planning covariance, while
  the reward-trained state remains frozen. Event-level feedback visibility is a
  sequential/immediate protocol, not another delayed-batch optimization.
- For repeated users, keep ordered event occurrences and per-user ephemeral
  planning state. A deterministic frozen policy is allowed to repeat an arm; arm
  diversity is an optional pending-aware or joint batch-selection policy, not an
  environment-side correction.

## Next stages

1. Extract and version a small shared protocol package with package-parity
   fixtures; structural normalization remains the compatibility bridge until
   both distributions can depend on and re-export the same DTOs without changing
   frozen contracts.
2. Harden the remaining synthetic-state provenance, real-data train/evaluation
   separation, and lookup policy in the arena before publishing v2. The v1
   machine-readable evaluation descriptor, component seed plans, and pre-action
   stream/cluster fingerprints make semantic or pairing divergence visible.
3. Add versioned component descriptors, capability negotiation, and a formal
   `ProblemSpec`/task catalog instead of constructor inference.
4. Extend the event-batch reference with optional released-feedback and manual
   structure-update triggers plus Arena v2 parity. Keep these
   model/refit clocks independent of the implemented `every_slots` and
   `every_events` feedback triggers and of per-slot arrival multiplicity.
5. Build on the implemented exact-native, keyed-pending, direct-environment, and
   regular NumPy LinUCB/CLUB fast paths by adding optional packed context/decision/
   feedback DTO capabilities with ragged-arm masks and scalar fallbacks. Add stable
   allocation/release-scaling/throughput gates before considering an optional GPU
   backend. Add SCLUB-like batched structural updates only under an explicit, tested
   batch-end semantic. For pending-aware repeated users, optimize ordered
   occurrence-depth waves or a documented joint selector without leaking rewards.
6. Publish a reviewed arena v2 contract after Decision/feedback parity fixtures,
   RNG hardening, and migration documentation are complete.
7. Add production JSONL/Parquet logged-replay sources, dataset snapshot hashes,
   cross-fitting helpers, and block-aware OPE uncertainty.
8. Deprecate the old round evaluator only after parity fixtures and a migration
   window exist.
9. Extend recommendation ingestion only through explicit task contracts:
   sequential/session data needs ordered histories, social recommendation needs
   graph side information, and true off-policy evaluation needs candidates,
   actions, and propensities rather than plain rating triplets.
10. The first MovieLens/Yelp/Last.fm/KuaiRec snapshot release is built and fully
    validated locally. Review redistribution terms, choose a durable artifact
    host, and publish its manifest URL without embedding provider-specific
    behavior in the loader.
11. After fixing the run matrix, produce the first formal Arena
    baseline indexes on the validated recommendation snapshots and preserve their
    scripts/provenance. Do not compare efficiency across protocol or hardware IDs.
12. The first continuous 1k representation and A/B/C/D masked-MF/MLP sweeps are
    complete. Repeat initialization seeds and regularization checks around
    `d=8,16,32`, select the smallest defensible dimensions, then validate those
    choices on 10k data before freezing formal Arena setting IDs. Treat a different
    representation or nonlinear reward model as a different setting, and keep
    ordinary held-out fit distinct from one-/two-sided cold-start quality.
13. Keep sparse zero-filled truncated SVD labeled only as a spectral representation
    baseline. Use the implemented observed-only masked dot-product model for the
    linear-versus-neural reward-fit comparison. First require residual NeuMF to beat
    the matched bias-dot ablation under the same split; then calibrate dimensions,
    regularization, and epochs and repeat seeds before drawing a general conclusion.

## Design invariants

- No algorithm-name or scenario-name branches in evaluator logic.
- No direct private `_arrival` mutation outside a legacy adapter.
- Slow-path downgrades must be reported, and strict native-batch mode must fail
  early.
- Reports distinguish logical rounds from total interactions.
- Repository co-location does not weaken package or frozen-contract boundaries.
- The unified web app consumes versioned public reports; it does not reach into
  private arena runtime state.
- Pareto leaderboards never mix protocol IDs; missing objectives exclude only the
  corresponding record/frontier, not the quality record itself.
- Named settings such as meta-learning, collaborative, or federated bandits
  are compositions of a general schedule/environment/agent contract, not
  scenario-specific evaluator branches or mandatory schedule subclasses.
- External-library compatibility lives in optional adapters; the canonical data,
  interaction, feedback, and result contracts remain owned and versioned here.
- `batch_size`, batch-boundary feedback delay, and structure-update cadence belong
  in protocol identity. Results from different values are not efficiency- or
  regret-comparable as if they used the same online interaction protocol.
- Protocol reports also identify the update trigger domain (`slot`, `event`, or
  `released_feedback`), within-batch decision policy, arrival-count distribution,
  repeat-user rate, and separate arrival/observed/pending/update counters.
- Arena setting identity includes the normalized evaluation, reward, candidate,
  and cluster semantics. Protocol identity additionally includes common pre-action
  per-seed stream fingerprints; actions and observed outcomes cannot define that
  exogenous-stream identity.
