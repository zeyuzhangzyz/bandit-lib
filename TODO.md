# TODO

## Next

- [ ] Define the repository-owned `ProblemSpec`, task catalog, and versioned
  component capabilities; use upstream projects as design references while
  keeping compatibility in optional boundary adapters.
- [ ] Review dataset redistribution terms, choose a durable artifact host, upload
  the validated v1 archives, set the manifest base URL, and publish its URL.
- [ ] Define optional packed context/decision/feedback DTOs and capability
  negotiation for uniform and ragged candidate sets, retaining scalar fallbacks
  and the implemented frozen/pending-aware reference semantics.
- [ ] Extend the implemented regular `B x K x d` NumPy paths with optional packed
  DTO/capability negotiation for ragged candidate sets, allocation/throughput gates,
  and only then evaluate an optional GPU backend. Treat SCLUB phase/split/merge
  batching as an explicit algorithm variant until a preservation proof and
  reference test exist.
- [ ] Extract a small versioned shared protocol package after monorepo parity
  fixtures prove that frozen arena contracts remain unchanged.
- [ ] Define and publish the separate `bandit-docker-eval` v2 contract.
- [ ] Add strict finite-number JSON validation, dataset snapshot hashes, and
  production logged-replay sources.
- [ ] Add an Amazon Reviews 2023 category to the first snapshot release after its
  category file and redistribution destination are confirmed.
- [ ] Add versioned sequential/session and social-recommendation adapters only
  when their history/graph contracts and evaluation protocols are specified.
- [ ] Define the first formal Arena matrix (datasets/reward types/agents/seeds and
  host resources) and write its tracked run script before
  producing reportable quality/time/memory results.
- [ ] Run multiple masked-MF/MLP initialization seeds around `d=8,16,32` before
  fixing a real-data representation setting.
- [ ] Add a leakage-safe known-user/known-item observed-edge validation role and
  support-count-stratified B/C reporting so latent-rank selection is not conflated
  with underdetermined cold-start fold-in.
- [ ] Repeat `bias_dot d=8` across initialization seeds and a small factor/bias
  regularization grid only after the known-known/support-stratified diagnostics are
  available. Do not spend a larger sweep on the current residual MLP: it failed to
  beat matched bias-dot in the seed-42 pilot.

## Blocked

- None.

Completed work is listed in `CHANGELOG.md`.
