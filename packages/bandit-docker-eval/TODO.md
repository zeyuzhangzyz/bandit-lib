# TODO

> Historical component task list. Active work is tracked in the monorepo root
> `../../TODO.md`; keep this file only as pre-migration context.

## Doing

- [ ] Design versioned component-separated RNG streams and replayable reset
  semantics without changing legacy seeded sequences.

## Next

- [ ] Make lookup candidate/fallback semantics an explicit versioned policy and
  quantify selection bias against replay mode.
- [ ] Define and publish the separate `v2` task-set contract.
- [ ] Add component-separated seed streams and schedule digests.
- [ ] Make environment/arrival/task-schedule `reset(seed=...)` replay semantics
  explicit and test repeated-run reproducibility.
- [ ] Add strict runtime failure policy for swallowed per-seed environment and
  ground-truth exceptions, while retaining an explicit partial-results mode.
- [ ] Add dataset snapshot hashes and complete effective environment/agent
  provenance to reports.
- [ ] Add strict finite-number JSON validation and real Docker plugin tests.
- [ ] Add cross-repository protocol parity fixtures with `bandit-lib`.
- [ ] Generalize the reviewed delayed-delivery/costly-observation policy from
  legacy integer-user `round` mode to opaque-task `task_set` mode before v2.
- [ ] Evaluate and add replacement prior-distribution options if needed after removing
  `sparse` / `hypercube` / `correlated`.
- [ ] Add streaming JSONL/Parquet logged sources and dataset snapshot digests.
- [ ] Add cross-fitted reward-model tooling plus block-aware OPE uncertainty.

## Blocked

- None.

Completed work is listed in `CHANGELOG.md`.
