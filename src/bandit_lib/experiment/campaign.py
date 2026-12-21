"""Experiment campaigns driven by one YAML/JSON file.

A campaign file names an environment, a set of agents, seeds and optional
parameter sweeps. It expands into tasks, one per (setting, agent variant, seed);
every task runs through the same single-run path as :class:`ExperimentRunner`
and writes one JSON record. Finished tasks are skipped on the next call, so a
campaign can be interrupted, resumed, split across machines with ``shard``, and
summarised later with :func:`report_campaign` without rerunning anything.

Campaign file::

    name: club-vs-linucb          # results go to <output>/<name>/
    steps: 20000
    seeds: 0-4                    # "0-4", [0, 3, 7], or an int n meaning 0..n-1
    curve_points: 100             # rounds at which cumulative values are kept
    curve_spacing: linear         # or log; nothing else is stored per round
    metrics: [regret, reward]
    env:
      name: clustering
      n_arms: 25
      dim: 10
      params: {n_users: 100, n_clusters: 5}
    agents:                       # label -> parameters
      linucb: {}
      club: {alpha: 1.0}
      club-small: {agent: club, alpha: 0.25}   # "agent" picks the registry name
    sweep:                        # dotted path -> values; Cartesian product
      env.params.arrival: [uniform, zipf]
      agents.club.alpha_cluster: [1.0, 1.75]
    plugins: [my_methods.py]      # your own agents, environments or metrics

``plugins`` lists Python files or module names that register agents,
environments or metrics (see :mod:`bandit_lib.experiment.plugins`). They are
imported before the tasks are expanded and again in every worker; the hash of
their code is part of each task id, so editing a plugin creates new tasks.

Lists inside ``env``/``agents`` are passed through as literal values; only
``sweep`` creates a grid. Sweep paths that start with ``agents.<label>.`` vary
that agent only; every other path varies the setting shared by all agents.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

TASK_SCHEMA = "bandit-campaign-task/v1"
_SPEC_KEYS = {
    "name",
    "steps",
    "seeds",
    "curve_points",
    "curve_spacing",
    "metrics",
    "env",
    "interaction",
    "agents",
    "sweep",
    "compass",  # Only the tune command uses this search specification.
    "plugins",
}


# ---------------------------------------------------------------------------
# Loading and overrides
# ---------------------------------------------------------------------------


def load_spec(path: os.PathLike) -> Dict[str, Any]:
    """Read a campaign file (YAML or JSON). ``name`` defaults to the file stem."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        spec = json.loads(text)
    else:
        import yaml

        spec = yaml.safe_load(text)
    if not isinstance(spec, dict):
        raise ValueError(f"{path}: a campaign file must contain a mapping")
    spec.setdefault("name", path.stem)
    if spec.get("plugins"):
        from .plugins import resolve_plugin

        if isinstance(spec["plugins"], str):
            spec["plugins"] = [spec["plugins"]]
        spec["plugins"] = [resolve_plugin(p, [path.parent]) for p in spec["plugins"]]
    return spec


def _parse_value(text: str) -> Any:
    import yaml

    return yaml.safe_load(text)


def _set_path(target: Dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    node = target
    for part in parts[:-1]:
        child = node.get(part)
        if child is None:
            child = node[part] = {}
        if not isinstance(child, dict):
            raise ValueError(f"cannot set '{path}': '{part}' is not a mapping")
        node = child
    node[parts[-1]] = value


def apply_overrides(spec: Dict[str, Any], assignments: Iterable[str]) -> Dict[str, Any]:
    """Apply ``path=value`` assignments; values are parsed as YAML.

    ``env.params.n_users=1000``, ``steps=1e5`` (parsed as a float, then used as
    an int), ``seeds=0-9``, ``agents.club.alpha=0.5``, ``sweep.agents.club.alpha=[0.5,1]``.
    The ``sweep.`` prefix sets one sweep entry; the rest of the path is its key.
    """
    spec = copy.deepcopy(spec)
    for item in assignments or ():
        if "=" not in item:
            raise ValueError(f"override '{item}' must have the form path=value")
        path, raw = item.split("=", 1)
        path = path.strip()
        value = _parse_value(raw)
        if path.startswith("sweep."):
            spec.setdefault("sweep", {})[path[len("sweep.") :]] = value
        else:
            _set_path(spec, path, value)
    return spec


# ---------------------------------------------------------------------------
# Expansion
# ---------------------------------------------------------------------------


def parse_seeds(value: Any) -> List[int]:
    """``5`` -> 0..4; ``"10-14"`` -> 10..14; ``"1,4,9"`` or a list -> as given."""
    if value is None:
        return list(range(5))
    if isinstance(value, bool):
        raise ValueError("seeds must be an int, a range string or a list")
    if isinstance(value, int):
        return list(range(value))
    if isinstance(value, str):
        seeds: List[int] = []
        for part in value.replace(" ", "").split(","):
            if not part:
                continue
            if "-" in part:
                lo, hi = part.split("-", 1)
                seeds.extend(range(int(lo), int(hi) + 1))
            else:
                seeds.append(int(part))
        return seeds
    return [int(s) for s in value]


def _normalise_agents(agents: Any) -> Dict[str, Dict[str, Any]]:
    if agents is None:
        raise ValueError("a campaign needs at least one agent")
    if isinstance(agents, (list, tuple)):
        out: Dict[str, Dict[str, Any]] = {}
        for entry in agents:
            if isinstance(entry, str):
                out[entry] = {}
            elif isinstance(entry, dict) and len(entry) == 1:
                label, params = next(iter(entry.items()))
                out[str(label)] = dict(params or {})
            else:
                raise ValueError(f"cannot read agent entry {entry!r}")
        return out
    if isinstance(agents, dict):
        return {str(label): dict(params or {}) for label, params in agents.items()}
    raise ValueError("agents must be a mapping or a list")


def _short_key(path: str, all_paths: Sequence[str]) -> str:
    leaf = path.rsplit(".", 1)[-1]
    clashes = [p for p in all_paths if p.rsplit(".", 1)[-1] == leaf]
    return leaf if len(clashes) == 1 else path


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return str(value)


def _grid(entries: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    if not entries:
        return [{}]
    keys = list(entries)
    values = []
    for key in keys:
        vals = entries[key]
        if not isinstance(vals, (list, tuple)) or not vals:
            raise ValueError(f"sweep '{key}' must be a non-empty list")
        values.append(list(vals))
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


_FRAMEWORK_AGENT_PARAMS = {"seed", "n_arms", "dim", "n_tasks", "n_users"}


def _check_agent_params(label: str, agent_name: str, params: Dict[str, Any]) -> None:
    """Reject parameter names the agent does not declare (a typo would be ignored)."""
    from .registry import Registry

    try:
        agent_cls = Registry.get_agent(agent_name)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"agent '{label}': unknown agent '{agent_name}'") from exc
    from ..agents.params import get_param_specs

    declared = {spec.name for spec in get_param_specs(agent_cls)}
    if not declared:
        # An agent without PARAMS (a quick plugin, say): use its constructor.
        import inspect

        signature = inspect.signature(agent_cls.__init__)
        if any(p.kind is p.VAR_KEYWORD for p in signature.parameters.values()):
            return
        declared = set(signature.parameters) - {"self"}
    unknown = sorted(set(params) - declared - _FRAMEWORK_AGENT_PARAMS)
    if unknown:
        raise ValueError(
            f"agent '{label}' ({agent_name}) has no parameter(s) {unknown}; "
            f"declared: {sorted(declared)}"
        )


def _check_env_params(env: Dict[str, Any]) -> None:
    """Reject environment parameters that its constructor does not accept."""
    import inspect

    from .registry import Registry

    try:
        env_cls = Registry.get_env(env["name"])
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"unknown environment '{env['name']}'") from exc
    signature = inspect.signature(env_cls.__init__)
    if any(p.kind is p.VAR_KEYWORD for p in signature.parameters.values()):
        return
    accepted = set(signature.parameters) - {"self"}
    unknown = sorted(set(env.get("params") or {}) - accepted)
    if unknown:
        raise ValueError(
            f"environment '{env['name']}' has no parameter(s) {unknown}; "
            f"accepted: {sorted(accepted)}"
        )


def _check_metrics(metrics: Sequence[str]) -> None:
    """Reject metric names that no tracker provides (they would be dropped)."""
    from .registry import Registry
    from .runner import BUILTIN_METRICS

    known = set(BUILTIN_METRICS) | set(Registry.list_trackers())
    unknown = sorted(set(metrics) - known)
    if unknown:
        raise ValueError(f"unknown metric(s) {unknown}; available: {sorted(known)}")


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


@dataclass
class Task:
    """One (setting, agent variant, seed) unit of work."""

    setting: str
    agent: str
    seed: int
    agent_name: str
    agent_params: Dict[str, Any]
    env: Dict[str, Any]
    steps: int
    metrics: List[str]
    curve_points: int
    curve_spacing: str = "linear"
    interaction: Optional[Dict[str, Any]] = None
    setting_values: Dict[str, Any] = field(default_factory=dict)
    agent_values: Dict[str, Any] = field(default_factory=dict)
    plugins: List[Dict[str, str]] = field(default_factory=list)

    @property
    def computation(self) -> Dict[str, Any]:
        """Everything that determines the result; labels are excluded.

        Plugins enter by file name and code hash, not by path, so the id is the
        same on every machine. Without plugins the key is absent, which keeps the
        ids of earlier campaigns unchanged.
        """
        extra = (
            {"plugins": [{"name": p["name"], "sha256": p["sha256"]} for p in self.plugins]}
            if self.plugins
            else {}
        )
        return {
            **extra,
            "agent_name": self.agent_name,
            "agent_params": self.agent_params,
            "env": self.env,
            "interaction": self.interaction,
            "steps": self.steps,
            "seed": self.seed,
            "metrics": sorted(self.metrics),
            "curve_points": self.curve_points,
            "curve_spacing": self.curve_spacing,
        }

    @property
    def task_id(self) -> str:
        return hashlib.sha256(_canonical(self.computation).encode()).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "setting": self.setting,
            "agent": self.agent,
            "seed": self.seed,
            "setting_values": self.setting_values,
            "agent_values": self.agent_values,
            "plugin_sources": [p["source"] for p in self.plugins],
            **self.computation,
        }


def _plugin_list(spec: Dict[str, Any]) -> List[str]:
    plugins = spec.get("plugins") or []
    return [plugins] if isinstance(plugins, str) else list(plugins)


def expand(spec: Dict[str, Any]) -> List[Task]:
    """Expand a campaign spec into its tasks (settings x agent variants x seeds)."""
    unknown = set(spec) - _SPEC_KEYS
    if unknown:
        raise ValueError(f"unknown campaign keys: {sorted(unknown)}")
    if not spec.get("env") or not spec["env"].get("name"):
        raise ValueError("a campaign needs env.name")
    from .plugins import load_plugins

    plugins = load_plugins(_plugin_list(spec))
    metrics = list(spec.get("metrics") or ["regret", "reward"])
    _check_metrics(metrics)
    agents = _normalise_agents(spec.get("agents"))
    seeds = parse_seeds(spec.get("seeds"))
    if not seeds:
        raise ValueError("no seeds given")

    sweep = dict(spec.get("sweep") or {})
    setting_sweep = {k: v for k, v in sweep.items() if not k.startswith("agents.")}
    agent_sweeps: Dict[str, Dict[str, List[Any]]] = {}
    for key, values in sweep.items():
        if not key.startswith("agents."):
            continue
        parts = key.split(".", 2)
        if len(parts) != 3 or parts[1] not in agents:
            raise ValueError(f"sweep '{key}' must be agents.<label>.<param> with a known label")
        agent_sweeps.setdefault(parts[1], {})[parts[2]] = values
    bad = [k for k in setting_sweep if k.split(".", 1)[0] not in {"env", "steps", "interaction"}]
    if bad:
        raise ValueError(f"sweep paths must start with env., steps, interaction. or agents.: {bad}")

    base = {k: copy.deepcopy(spec.get(k)) for k in ("env", "steps", "interaction")}
    paths = list(setting_sweep)
    tasks: List[Task] = []
    for point in _grid(setting_sweep):
        resolved = copy.deepcopy(base)
        for path, value in point.items():
            _set_path(resolved, path, copy.deepcopy(value))
        setting = (
            ",".join(f"{_short_key(p, paths)}={_fmt(v)}" for p, v in point.items()) or "default"
        )
        env = resolved["env"]
        env.setdefault("params", {})
        _check_env_params(env)
        steps = int(float(resolved.get("steps") or 5000))
        for label, params in agents.items():
            params = dict(params)
            agent_name = str(params.pop("agent", label))
            asweep = agent_sweeps.get(label, {})
            for apoint in _grid(asweep):
                variant_params = {**params, **copy.deepcopy(apoint)}
                _check_agent_params(label, agent_name, variant_params)
                variant = label
                if apoint:
                    variant += "[" + ",".join(f"{k}={_fmt(v)}" for k, v in apoint.items()) + "]"
                for seed in seeds:
                    tasks.append(
                        Task(
                            setting=setting,
                            agent=variant,
                            seed=int(seed),
                            agent_name=agent_name,
                            agent_params=variant_params,
                            env=env,
                            steps=steps,
                            metrics=metrics,
                            curve_points=int(spec.get("curve_points") or 100),
                            curve_spacing=str(spec.get("curve_spacing") or "linear"),
                            interaction=resolved.get("interaction"),
                            setting_values=dict(point),
                            agent_values=dict(apoint),
                            plugins=plugins,
                        )
                    )
    ids = [t.task_id for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("two tasks have the same computation; check for duplicate agents")
    return tasks


def select_shard(tasks: Sequence[Task], shard: Optional[str]) -> List[Task]:
    """``shard="i/n"`` keeps every n-th task (1-based i) in task-id order."""
    if not shard:
        return list(tasks)
    try:
        index, count = (int(x) for x in shard.split("/"))
    except ValueError as exc:
        raise ValueError("shard must look like 2/8") from exc
    if not 1 <= index <= count:
        raise ValueError("shard index must satisfy 1 <= i <= n")
    ordered = sorted(tasks, key=lambda t: t.task_id)
    return [t for k, t in enumerate(ordered) if k % count == index - 1]


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def _summarise_metrics(
    metrics: Dict[str, Any], curve_points: int, curve_spacing: str = "linear"
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Final scalars and cumulative curves of one run.

    Trackers in compact mode already return ``curve_rounds`` and
    ``curve_cumulative_<key>``; full per-step series (from metrics without a
    compact mode) are reduced to the same checkpoints here.
    """
    from ..core.tracker import checkpoint_rounds

    final: Dict[str, Any] = {}
    curves: Dict[str, Any] = {}
    for name, value in metrics.items():
        if not isinstance(value, dict):
            if isinstance(value, (int, float)):
                final[name] = float(value)
            continue
        scalars = {}
        for key, item in value.items():
            if isinstance(item, (bool, np.bool_)):
                scalars[key] = bool(item)
            elif isinstance(item, (int, float, np.integer, np.floating)):
                scalars[key] = float(item)
            elif key.startswith("curve_cumulative_") and "curve_rounds" in value:
                curves.setdefault("rounds", [int(r) for r in value["curve_rounds"]])
                curves[f"{name}.{key[len('curve_'):]}"] = [float(v) for v in item]
            elif key.startswith("per_step_") and isinstance(item, (list, np.ndarray)):
                series = np.asarray(item, dtype=float)
                if series.ndim != 1 or series.size == 0:
                    continue
                rounds = checkpoint_rounds(series.size, curve_points, curve_spacing)
                cumulative = np.cumsum(series)[rounds - 1]
                curves.setdefault("rounds", rounds.tolist())
                curves[f"{name}.cumulative_{key[len('per_step_'):]}"] = cumulative.tolist()
        if scalars:
            final[name] = scalars
    return final, curves


def _git_commit() -> Optional[str]:
    here = Path(__file__).resolve().parent
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=here,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=here,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001 - not a checkout, or git missing
        return None


def _provenance() -> Dict[str, Any]:
    try:
        from .. import __version__ as version
    except Exception:  # noqa: BLE001
        version = None
    return {
        "bandit_lib": version,
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def run_task(task_data: Dict[str, Any]) -> Dict[str, Any]:
    """Run one task (a :meth:`Task.to_dict` mapping) and return its record."""
    from .config import ExperimentConfig
    from .plugins import load_plugins
    from .runner import _execute_run

    loaded = load_plugins(task_data.get("plugin_sources") or [])
    expected = [p["sha256"] for p in task_data.get("plugins") or []]
    if [p["sha256"] for p in loaded] != expected:
        raise RuntimeError(
            "a plugin changed after the tasks were expanded; run the campaign again"
        )
    config = ExperimentConfig.from_dict(
        {
            "agents": [{"name": task_data["agent_name"], "params": task_data["agent_params"]}],
            "env": task_data["env"],
            "n_steps": task_data["steps"],
            "metrics": task_data["metrics"],
            "interaction": task_data.get("interaction"),
            "verbose": False,
            "plot": False,
            "n_runs": 1,
            "record_checkpoints": int(task_data["curve_points"]),
            "checkpoint_spacing": task_data.get("curve_spacing", "linear"),
        }
    )
    started = time.time()
    result = _execute_run(config, config.agents[0], int(task_data["seed"]))
    final, curves = _summarise_metrics(
        result.metrics, int(task_data["curve_points"]), task_data.get("curve_spacing", "linear")
    )
    return {
        "schema": TASK_SCHEMA,
        "task": task_data,
        "success": bool(result.success),
        "error": result.error,
        "elapsed_seconds": time.time() - started,
        "final": final,
        "curves": curves,
        "component_seeds": result.component_seeds,
        "provenance": _provenance(),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def campaign_dir(spec: Dict[str, Any], output: os.PathLike) -> Path:
    return Path(output) / str(spec["name"])


@dataclass
class CampaignStatus:
    total: int
    done: int
    failed: int
    pending: List[Task]


def status(tasks: Sequence[Task], directory: Path) -> CampaignStatus:
    task_dir = directory / "tasks"
    done = failed = 0
    pending: List[Task] = []
    for task in tasks:
        if (task_dir / f"{task.task_id}.json").exists():
            done += 1
            continue
        if (task_dir / f"{task.task_id}.failed.json").exists():
            failed += 1
        pending.append(task)
    return CampaignStatus(total=len(tasks), done=done, failed=failed, pending=pending)


def run_campaign(
    spec: Dict[str, Any],
    output: os.PathLike = "results",
    *,
    jobs: int = 1,
    shard: Optional[str] = None,
    force: bool = False,
    dry_run: bool = False,
    log: Callable[[str], None] = print,
) -> CampaignStatus:
    """Run every pending task of a campaign; finished tasks are skipped."""
    tasks = select_shard(expand(spec), shard)
    directory = campaign_dir(spec, output)
    state = status(tasks, directory)
    todo = list(tasks) if force else state.pending

    settings = sorted({t.setting for t in tasks})
    variants = sorted({t.agent for t in tasks})
    seeds = sorted({t.seed for t in tasks})
    log(
        f"campaign '{spec['name']}': {len(settings)} setting(s) x {len(variants)} agent(s) x "
        f"{len(seeds)} seed(s) = {state.total} task(s)"
        + (f" in shard {shard}" if shard else "")
    )
    log(
        f"  done {state.done}, failed before {state.failed}, to run {len(todo)}; "
        f"results in {directory}"
    )
    if dry_run:
        for task in todo:
            log(f"  {task.task_id}  {task.setting}  {task.agent}  seed={task.seed}")
        return state

    directory.mkdir(parents=True, exist_ok=True)
    _write_json(directory / "campaign.json", {"spec": spec, "written_at": _now()})
    payloads = [task.to_dict() for task in todo]

    task_dir = directory / "tasks"
    finished = failures = 0

    def _store(record: Dict[str, Any]) -> None:
        nonlocal finished, failures
        task_id = record["task"]["task_id"]
        ok_path = task_dir / f"{task_id}.json"
        bad_path = task_dir / f"{task_id}.failed.json"
        if record["success"]:
            _write_json(ok_path, record)
            if bad_path.exists():
                bad_path.unlink()
            mark = "ok"
        else:
            _write_json(bad_path, record)
            failures += 1
            mark = f"FAILED: {record['error']}"
        finished += 1
        t = record["task"]
        log(
            f"[{finished}/{len(payloads)}] {t['setting']}  {t['agent']}  seed={t['seed']}  "
            f"{record['elapsed_seconds']:.1f}s  {mark}"
        )

    if jobs <= 1 or len(payloads) <= 1:
        for data in payloads:
            _store(run_task(data))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = [pool.submit(run_task, data) for data in payloads]
            for future in as_completed(futures):
                _store(future.result())

    final = status(tasks, directory)
    log(f"finished: {final.done}/{final.total} done, {failures} failed in this call")
    return final


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def load_records(directory: os.PathLike) -> List[Dict[str, Any]]:
    task_dir = Path(directory) / "tasks"
    records = []
    for path in sorted(task_dir.glob("*.json")):
        if path.name.endswith(".failed.json"):
            continue
        records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


def _metric_value(record: Dict[str, Any], metric: str) -> Optional[float]:
    node: Any = record.get("final", {})
    for part in metric.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return float(node) if isinstance(node, (int, float)) else None


def summarise(
    records: Sequence[Dict[str, Any]],
    metric: str = "regret.cumulative_regret",
    baseline: Optional[str] = None,
    order: Optional[Tuple[Sequence[str], Sequence[str]]] = None,
) -> Dict[str, Any]:
    """Mean, standard error and (optionally) paired change against a baseline."""
    values: Dict[Tuple[str, str], Dict[int, float]] = {}
    order_settings: List[str] = []
    order_agents: List[str] = []
    for record in records:
        task = record["task"]
        value = _metric_value(record, metric)
        if value is None:
            continue
        order_settings.append(task["setting"])
        order_agents.append(task["agent"])
        by_seed = values.setdefault((task["setting"], task["agent"]), {})
        seed = int(task["seed"])
        if seed in by_seed:
            raise ValueError(
                f"two records for {task['setting']} / {task['agent']} / seed {seed}; "
                "report a single campaign specification at a time"
            )
        by_seed[seed] = value
    if order is not None:
        settings = [s for s in dict.fromkeys(order[0]) if s in set(order_settings)]
        agents = [a for a in dict.fromkeys(order[1]) if a in set(order_agents)]
    else:
        settings = list(dict.fromkeys(order_settings))
        agents = list(dict.fromkeys(order_agents))
    cells: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for (setting, agent), by_seed in values.items():
        arr = np.array(list(by_seed.values()))
        cell: Dict[str, Any] = {
            "n": int(arr.size),
            "mean": float(arr.mean()),
            "se": float(arr.std(ddof=1) / np.sqrt(arr.size)) if arr.size > 1 else 0.0,
        }
        base = values.get((setting, baseline)) if baseline else None
        if base and agent != baseline:
            common = sorted(set(by_seed) & set(base))
            if common:
                mine = np.array([by_seed[s] for s in common])
                ref = np.array([base[s] for s in common])
                cell["paired_n"] = len(common)
                cell["change_pct"] = float(100.0 * (mine.mean() - ref.mean()) / abs(ref.mean()))
                cell["lower_in"] = int(np.sum(mine < ref))
        cells[(setting, agent)] = cell
    return {"metric": metric, "baseline": baseline, "settings": settings, "agents": agents,
            "cells": cells}


def _fmt_number(x: float) -> str:
    if x == 0:
        return "0"
    magnitude = abs(x)
    if magnitude >= 1e5 or magnitude < 1e-3:
        return f"{x:.3e}"
    return f"{x:.4g}"


def format_table(summary: Dict[str, Any]) -> str:
    """Markdown table: one row per agent, one column per setting."""
    settings, agents, cells = summary["settings"], summary["agents"], summary["cells"]
    header = "| agent | " + " | ".join(settings) + " |"
    lines = [f"{summary['metric']}: mean ± SE over seeds"
             + (f"; in parentheses, change against {summary['baseline']} and seeds where lower"
                if summary["baseline"] else ""), "", header,
             "|---|" + "---|" * len(settings)]
    for agent in agents:
        row = [agent]
        for setting in settings:
            cell = cells.get((setting, agent))
            if cell is None:
                row.append("–")
                continue
            text = f"{_fmt_number(cell['mean'])} ± {_fmt_number(cell['se'])}"
            if "change_pct" in cell:
                text += f" ({cell['change_pct']:+.1f}%, {cell['lower_in']}/{cell['paired_n']})"
            row.append(text)
        lines.append("| " + " | ".join(row) + " |")
    counts = sorted({cell["n"] for cell in cells.values()})
    seeds = str(counts[0]) if len(counts) == 1 else f"{counts[0]}-{counts[-1]}"
    lines.append(f"\nseeds per cell: {seeds}")
    return "\n".join(lines)


def write_csv(summary: Dict[str, Any], path: os.PathLike) -> None:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["setting", "agent", "n", "mean", "se", "change_pct", "lower_in",
                         "paired_n"])
        for setting in summary["settings"]:
            for agent in summary["agents"]:
                cell = summary["cells"].get((setting, agent))
                if cell:
                    writer.writerow([setting, agent, cell["n"], cell["mean"], cell["se"],
                                     cell.get("change_pct", ""), cell.get("lower_in", ""),
                                     cell.get("paired_n", "")])


def plot_curves(
    records: Sequence[Dict[str, Any]],
    path: os.PathLike,
    curve: str = "regret.cumulative_regret",
    order: Optional[Tuple[Sequence[str], Sequence[str]]] = None,
) -> int:
    """One panel per setting; mean curve with a ±1 SE band per agent.

    Each agent keeps one colour and one legend position in every panel.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped: Dict[str, Dict[str, List[Tuple[List[int], List[float]]]]] = {}
    for record in records:
        curves = record.get("curves") or {}
        if curve not in curves:
            continue
        task = record["task"]
        grouped.setdefault(task["setting"], {}).setdefault(task["agent"], []).append(
            (curves["rounds"], curves[curve])
        )
    if not grouped:
        return 0
    seen_agents = list(dict.fromkeys(a for g in grouped.values() for a in g))
    if order is not None:
        settings = [s for s in dict.fromkeys(order[0]) if s in grouped]
        agents = [a for a in dict.fromkeys(order[1]) if a in seen_agents]
    else:
        settings = list(grouped)
        agents = seen_agents
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colours = {a: palette[i % len(palette)] for i, a in enumerate(agents)}
    cols = min(3, len(settings))
    rows = int(np.ceil(len(settings) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows), squeeze=False)
    for ax, setting in zip(axes.flat, settings):
        for agent in agents:
            runs = grouped[setting].get(agent)
            if not runs:
                continue
            length = min(len(r) for r, _ in runs)
            rounds = np.asarray(runs[0][0][:length])
            data = np.array([v[:length] for _, v in runs])
            mean = data.mean(axis=0)
            ax.plot(rounds, mean, lw=1.6, label=agent, color=colours[agent])
            if data.shape[0] > 1:
                se = data.std(axis=0, ddof=1) / np.sqrt(data.shape[0])
                ax.fill_between(rounds, mean - se, mean + se, color=colours[agent], alpha=0.2,
                                lw=0)
        ax.set_title(setting, fontsize=9)
        ax.set_xlabel("round")
        ax.set_ylabel(curve.split(".")[-1].replace("_", " "))
        ax.grid(alpha=0.3, lw=0.5)
    for ax in list(axes.flat)[len(settings):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return len(settings)


def report_campaign(
    directory: os.PathLike,
    *,
    metric: str = "regret.cumulative_regret",
    baseline: Optional[str] = None,
    csv_path: Optional[os.PathLike] = None,
    plot_path: Optional[os.PathLike] = None,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    directory = Path(directory)
    records = load_records(directory)
    if not records:
        raise FileNotFoundError(f"no finished task records under {directory / 'tasks'}")
    order = None
    ignored = 0
    missing = 0
    failed = 0
    spec_file = directory / "campaign.json"
    if spec_file.exists():
        # Report only the tasks of the specification that was run last, so that
        # records left by earlier parameters never mix with the current ones.
        tasks = expand(json.loads(spec_file.read_text(encoding="utf-8"))["spec"])
        wanted = {t.task_id for t in tasks}
        kept = [r for r in records if r["task"]["task_id"] in wanted]
        ignored = len(records) - len(kept)
        records = kept
        have = {r["task"]["task_id"] for r in records}
        missing = len(wanted - have)
        failed = sum(
            (directory / "tasks" / f"{tid}.failed.json").exists() for tid in wanted - have
        )
        order = ([t.setting for t in tasks], [t.agent for t in tasks])
    summary = summarise(records, metric=metric, baseline=baseline, order=order)
    if not summary["cells"]:
        raise ValueError(f"metric '{metric}' is not in the records")
    log(format_table(summary))
    if missing:
        log(f"\n{missing} task(s) of this campaign have no result yet ({failed} failed); "
            "rerun the campaign to finish them.")
    if ignored:
        log(f"{ignored} record(s) from earlier specifications were not included.")
    if csv_path:
        write_csv(summary, csv_path)
        log(f"\nwrote {csv_path}")
    if plot_path:
        curve = metric if metric.split(".")[-1].startswith("cumulative_") else (
            "regret.cumulative_regret"
        )
        panels = plot_curves(records, plot_path, curve=curve, order=order)
        log(f"wrote {plot_path} ({panels} panel(s))" if panels else "no curves to plot")
    return summary


__all__ = [
    "Task",
    "apply_overrides",
    "expand",
    "load_records",
    "load_spec",
    "parse_seeds",
    "plot_curves",
    "report_campaign",
    "run_campaign",
    "run_task",
    "select_shard",
    "status",
    "summarise",
]

if __name__ == "__main__":  # pragma: no cover
    sys.exit("use the bandit-lib command line: bandit-lib run <campaign.yaml>")
