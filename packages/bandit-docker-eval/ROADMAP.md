# Roadmap

> Component-specific historical roadmap. The active cross-package roadmap is
> maintained at the monorepo root in `../../ROADMAP.md`.

## Goal

Provide a fair arena that can evaluate arbitrary registered algorithms,
environments, active task sets `S_t`, and real logged-bandit feedback without
scenario-specific evaluator branches, while keeping published contracts
frozen.

## Current stage: task-set execution on the current contract

- General task-set types, schedule registry, interaction evaluator, and legacy
  compatibility adapter.
- Native atomic batches for all six built-in environments; MAB, synthetic
  linear, and sequential-dataset environments now also expose explicit
  multi-user global/per-user reward parameterizations.
- Public environment registry and `bandit_docker_eval.environments` entry point.
- Config, local runner, current Docker entrypoint, and reporting support for
  `mode=task_set`.
- Frozen `v1`/`v1.1` commands explicitly reject task-set mode.
- Canonical nested interaction config, structural cross-package DTO handling,
  neutral plugin groups, and environment-owned task catalog enforcement.
- Reset-generation validation for native batches and task-aware fairness metrics.
- Capability-directed evaluator dispatch and vectorized heterogeneous reward
  computation, mirrored with bandit-lib semantic tests.
- Chronological true-feedback replay with explicit candidate/propensity
  contracts, replay/IPS/SNIPS/DM/DR estimation, overlap/ESS diagnostics,
  opt-in legacy-triplet compatibility, and disabled-by-default non-stationary
  windows.
- Orthogonal multi-arrival feedback policies on the current round evaluator:
  round-end/every-K-round delivery and periodic/budgeted observation.

## Next stages

1. Harden environment validity in staged, reviewable changes:
   - make synthetic latent state single-source and fail fast on invalid shapes;
   - separate real-data train/evaluation interactions so lookup candidates,
     reward lookup, user features, and frequency arrivals cannot use held-out
     outcomes;
   - define explicit lookup candidate/fallback policies and dataset provenance;
   - introduce versioned component-separated RNG streams and replayable reset
     semantics without silently changing legacy seeded results.
2. Extract and version the shared task-set protocol with cross-repository
   parity fixtures so a reviewed `v2` can pin one canonical contract rather
   than two structurally normalized implementations.
   Include periodic-delivery and costly-observation parity before extending these
   semantics from legacy integer-user round mode to arbitrary task sets.
3. Publish a reviewed `v2` contract with pinned interaction semantics and a
   matching Dockerfile/image digest.
4. Add versioned component descriptors, capability negotiation, and formal
   problem/task-space specifications.
5. Add component-separated/keyed randomness, per-seed schedule digests, and
   strict JSON rejection of NaN/Inf.
6. Add native vectorized agent paths plus call-count/allocation performance
   gates and batch/scalar parity fixtures.
7. Add production-scale JSONL/Parquet replay sources, dataset snapshot hashes,
   cross-fitting helpers for DR reward models, and block-bootstrap/confidence-
   sequence intervals before promoting replay into a pinned contract.

## Design invariants

- No algorithm-name or scenario-name branches in canonical evaluation.
- Frozen contracts do not inherit new modes implicitly.
- A compatibility downgrade is always visible and can be rejected with
  `require_native_batch`.
- Rankings never silently compare different horizon units.
- Logged replay never exposes unmatched rewards, invents missing propensities,
  or ranks agents across different estimators/support/time slices.
- Named settings such as meta-learning, collaborative, or federated bandits
  remain schedule/environment compositions rather than evaluator branches.
- Synthetic ground truth has one source of truth: loaders may subset it, but
  runtime environments must not independently resample latent users or items.
- The feedback type chooses the observation model: deterministic and continuous
  feedback each have explicit clipped and unclipped variants; binary feedback
  performs a direct Bernoulli draw; matrix feedback directly reads an observed
  user-item reward table with no fallback. Noise, bounds, and feedback type are
  not independent switches.
- Standard benchmark reporting should foreground `continuous`, `binary`, and
  `matrix`; deterministic and unclipped modes are baseline/ablation variants.
- Evaluation-held-out outcomes must not influence candidate generation, reward
  lookup, arrival frequencies, or learned user/item features.
- Arrival, reward generation, feedback delivery, and feedback observation are
  separate axes. Periods are measured on the global round clock, never by event
  count; action-time metrics are not delayed with learner updates.
