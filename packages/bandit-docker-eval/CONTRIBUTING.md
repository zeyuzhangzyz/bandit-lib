# Contributing to bandit-docker-eval

Thanks for wanting to contribute. This repository is the **evaluation arena**
for contextual bandit algorithms. Changes here affect how benchmarks are
measured, so the review bar is deliberately high. Research ideas and new
algorithms generally belong in the sister repository
[`bandit-lib`](https://github.com/zeyuzhangzyz/bandit-lib) — algorithms plug
into this arena via `register_agent` without source modification.

## What lives here vs. in `bandit-lib`

| Concern | Home |
|---|---|
| New bandit algorithm | `bandit-lib` (or your own package) — plug in via `register_agent` |
| New environment / dataset loader / perspective metric | here (`envs/`, `data/`, `metrics/`) |
| New frozen contract version | here (`contracts/`, `docker/`) |
| Unified documentation and report viewer | monorepo root (`docs/web/`) |

If you're unsure, open an issue first so we can agree on the home before code
is written.

## Development setup

```bash
git clone https://github.com/zeyuzhangzyz/bandit-lib.git
cd bandit-lib/packages/bandit-docker-eval
python -m venv .venv && source .venv/bin/activate   # or uv venv
pip install -e ".[dev]"
# Optional: get the baseline agents for smoke tests
pip install bandit-lib
```

Verify:

```bash
pytest tests/ -v
ruff check src tests
bandit-eval --help
```

## Registering an agent

```python
from bandit_docker_eval import register_agent

@register_agent("my_agent")
class MyAgent:
    def __init__(self, n_arms, dim, **params): ...
    def select_arm(self, context): ...
    def update(self, context, action, reward): ...
```

- `context` is an `ArmContext` dataclass — `context.features` is the
  `(n_arms, dim)` feature matrix, `context.user_id` is the current user,
  `context.meta` holds item indices / cluster ids.
- The arena always passes `n_arms` and `dim` as kwargs. Clustering-style
  agents also receive `n_users`. Anything else from
  `BenchmarkConfig.agents[*].params` is forwarded as **kwargs — accept
  `**params` if you want forward compatibility.
- In Docker mode, register your agent inside an importable module and list
  it in the YAML config under `agent_modules` (or pass
  `--agent-module my_pkg.agents` on the CLI).

## Adding a frozen contract version

1. Copy `docker/Dockerfile` → `docker/Dockerfile.vX`; pin whatever needs
   pinning (apt packages, uv revision, base image digest, …).
2. Copy `src/bandit_docker_eval/contracts/v1.py` →
   `contracts/vX.py`; update `CONTRACT_VERSION`, `IMAGE_TAG`, `DOCKERFILE`.
3. Register in `contracts/__init__.py`.
4. Add a CLI alias in `cli.py` (`benchmark-vX`).
5. Add `tests/test_docker_eval_vX.py` — mirror the existing v1 tests.
6. Build + record the image digest: `docker build -t bandit-eval:vX -f
   docker/Dockerfile.vX .`, then `docker inspect bandit-eval:vX --format
   '{{.Id}}'`. Add it to `docker/DIGESTS.md` (create if missing).
7. Tag the commit: `git tag docker-eval-vX && git push --tags`.
8. Update `CHANGELOG.md` and bump the package version.

**Do not mutate an existing frozen contract.** If its behavior needs to
change, cut a new version. The whole point of a contract is immutability.

## Code style

- Formatter / linter: `ruff` (config in `pyproject.toml`).
- Type hints welcome on public APIs; we're not enforcing mypy yet.
- Keep docstrings short; explain *why*, not *what* (the code already says
  what).

## Tests

- `pytest tests/` — the full suite runs in seconds; there's no excuse to
  skip it.
- Test additions that exercise the arena (envs / data / metrics) must
  demonstrate that evaluation output for the existing frozen contracts is
  **unchanged** on a small canonical seed. If your change does break
  reproducibility, it's a new contract version, not a modification.

## Commit messages

Short imperative summary; body explains the why and any non-obvious
trade-offs. Reference issues by `#N` when relevant.

Example:

```
Add ranking perspective with CTR and hit-rate

CTR is sensitive to arm-pool size; hit-rate normalizes that. Both are
reported so users can pick per their setup. Tests use the synthetic env
for deterministic expected values.
```

## Pull request flow

1. Fork + branch from `main`.
2. Keep the PR scoped. Drive-by refactors belong in separate PRs.
3. CI must be green (pytest matrix + lint + NumPy 2).
4. For contract-touching PRs, explain in the description how reproducibility
   is preserved (or why it's a new contract).

## Code of Conduct

By participating you agree to abide by the [Contributor Covenant](CODE_OF_CONDUCT.md).

## Security

Do not file security-sensitive reports as public issues. See
[`SECURITY.md`](SECURITY.md).
