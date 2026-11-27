# Contributing to bandit_lib

Thank you for your interest in contributing. This document covers environment setup, running tests, and the conventions used in this codebase.

---

## Environment Setup

```bash
# Clone and install in editable mode with dev dependencies
git clone <repo-url>
cd bandit_lib
pip install -e ".[dev]"

# Verify install
bandit-lib --help
python -m pytest tests/ -v
```

**Python requirement:** 3.9 or later.

**Optional:** neural agents (NeuralUCB, EE-Net, NeuralTS) require PyTorch:

```bash
pip install -e ".[neural]"
```

---

## Running Tests

```bash
# All tests (~2 s, no network, no secrets)
python -m pytest tests/ -v

# Single file
python -m pytest tests/test_agents.py -v

# With coverage
python -m pytest tests/ --cov=bandit_lib --cov-report=term-missing
```

---

## Lint

```bash
# Check (must pass — 0 errors expected)
ruff check .

# Auto-fix most issues
ruff check . --fix
```

---

## How to Add a New Agent

1. **Implement** your agent in `agents/_impl/my_agent.py` by extending `LegacyBanditAgent`:

   ```python
   from .base_agent import LegacyBanditAgent

   class MyAgent(LegacyBanditAgent):
       def __init__(self, n_arms, dim, my_param=1.0, **kwargs):
           super().__init__(n_arms, dim, **kwargs)
           self.my_param = my_param

       def select_action(self, context, available_actions=None, **kwargs):
           ...  # return an int arm index

       def update(self, context, action, reward, **kwargs):
           ...

       def reset(self):
           ...
   ```

2. **Wrap** it with the public adapter in `agents/classical.py` (or `clustering.py` / `neural.py`):

   ```python
   class MyAgent(AgentAdapter):
       def __init__(self, n_arms, dim, my_param=1.0, **kw):
           super().__init__(n_arms, dim, my_param=my_param, **kw)
           from ._impl.my_agent import MyAgent as _Impl
           self._inner = _Impl(n_arms=n_arms, dim=dim, my_param=my_param, **kw)
   ```

3. **Register** in `agents/__init__.py`:

   ```python
   AGENT_TABLE["my_agent"] = MyAgent
   ```

4. **Add smoke tests** in `tests/test_agents.py` covering instantiate → `select_arm` → `update` → `reset`.

5. **Update `README.md`** agent table and `bandit-lib list --agents`.

---

## How to Add a New Environment

1. Implement in `envs/my_env.py` by extending `BaseEnvironment` (from `bandit_lib.core.env`).
2. Register in `envs/__init__.py`:

   ```python
   ENV_TABLE["my_env"] = MyEnv
   ```

3. Add smoke tests in `tests/test_envs.py`.

---

## Code-Generation Interface Guide

| Layer | Base class | Interface method |
|-------|-----------|-----------------|
| New agents | `core.agent.BaseBanditAgent` | `select_arm(ctx: ArmContext)` |
| Legacy `_impl/` agents | `agents._impl.base_agent.LegacyBanditAgent` | `select_action(context: np.ndarray)` |
| Environments | `core.env.BaseEnvironment` | `get_context()` / `step(action)` |

The `AgentAdapter` in `agents/adapter.py` bridges the two agent interfaces automatically.

**Prefer `core.agent.BaseBanditAgent`** for any new agent work. `LegacyBanditAgent` exists only for backward compatibility.

---

## PR Checklist

Before opening a pull request:

- [ ] `python -m pytest tests/ -v` passes locally
- [ ] New functionality has at least one smoke test
- [ ] No new secrets, hardcoded paths, or live API calls in tests
- [ ] `CHANGELOG.md` updated under `[Unreleased]` if behaviour changes
- [ ] README updated if you added an agent, environment, or CLI command

---

## Architecture Overview

See [`OSS_DOCS.md`](OSS_DOCS.md) for a module map and data-flow description.

## Project documents

- [`ROADMAP.md`](ROADMAP.md): design policy, invariants and planned stages.
- [`TODO.md`](TODO.md): open work items; completed work is in `CHANGELOG.md`.
- [`AGENTS.md`](AGENTS.md): repository conventions (package boundary, interaction
  contract, seeding, data handling) for contributors and coding agents. The arena
  package has its own copies under `packages/bandit-docker-eval/`.
