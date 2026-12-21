"""Budgeted coordinate search for a single bandit-lib campaign setting.

The direction order and lattice follow LC-CLUB Appendix C.11. The official
paper simulations use the original search driver in experiment.lc_club.
"""

import json
import math
from pathlib import Path
from statistics import mean

from ..agents.params import get_param_specs
from . import campaign
from .registry import Registry


def compass_search(start, evaluate, budget):
    """Minimize mean validation regret. Charge only new configurations, in order."""
    if budget < 1 or not start or any(not math.isfinite(v) or v <= 0 for v in start.values()):
        raise ValueError(
            "Compass search needs a positive budget and positive finite starting values"
        )
    trials = {}
    current = (0,) * len(start)

    def visit(point):
        values = tuple(round(x * 2 ** (k / 4), 6) for x, k in zip(start.values(), point))
        if min(values) <= 0:
            raise ValueError("A coordinate rounded to zero on the six-decimal compass lattice")
        if values not in trials:
            params = dict(zip(start, values))
            scores = evaluate(params)
            if not scores or not all(math.isfinite(v) for v in scores.values()):
                raise ValueError("Expected finite cumulative regret for every validation seed")
            trials[values] = dict(params=params, regrets=scores, mean=mean(scores.values()))
        return trials[values]["mean"]

    score = visit(current)
    step = 4
    for _ in range(10):
        best, best_score = current, score
        for i in range(len(start)):
            for delta in (step, -step):
                if len(trials) >= budget:
                    return list(trials.values())
                point = current[:i] + (current[i] + delta,) + current[i + 1 :]
                candidate = visit(point)
                if candidate < best_score:
                    best, best_score = point, candidate
        if best != current:
            current, score = best, best_score
        elif step == 1:
            break
        else:
            step //= 2
    return list(trials.values())


def _run(spec, output, jobs):
    state = campaign.run_campaign(spec, output, jobs=jobs)
    if state.done != state.total:
        raise RuntimeError(f"{state.total - state.done} unfinished tasks in {spec['name']}")
    return campaign.campaign_dir(spec, output)


def tune_campaign(
    spec, *, budget=10, validation_seeds="110-112", test_seeds="210-214", output="results", jobs=1
):
    """Freeze the selected parameters before evaluating any held-out seed."""
    validation, test = map(campaign.parse_seeds, (validation_seeds, test_seeds))
    if not validation or not test or len(set(validation + test)) != len(validation + test):
        raise ValueError("Validation and test seeds must be nonempty, unique and disjoint")
    if jobs < 1 or budget < 1 or spec.get("sweep"):
        raise ValueError("Use positive jobs and budget and a single setting without sweep")
    base = dict(spec)
    search = base.pop("compass", {})
    parameters, reuse = search.get("parameters"), search.get("reuse", {})
    if "regret" not in (base.get("metrics") or ["regret"]):
        raise ValueError("Compass search requires the regret metric")
    if not parameters or set(search) - {"parameters", "reuse"}:
        raise ValueError("Specify compass.parameters and optional compass.reuse in the campaign")
    agents = campaign._normalise_agents(base["agents"])
    # Validate the campaign and load plugins before looking up parameter defaults.
    campaign.expand(dict(base, seeds=validation))
    if set(parameters) & set(reuse) or set(reuse.values()) - set(parameters):
        raise ValueError("Each reuse target must inherit from one tuned agent and cannot be tuned")
    starts = {}
    for label in (*parameters, *reuse):
        if label not in agents:
            raise ValueError(f"Unknown compass agent {label}")
        params = agents[label]
        cls = Registry.get_agent(params.get("agent", label))
        declared = {p.name: p for p in get_param_specs(cls)}
        keys = parameters[reuse.get(label, label)]
        if not isinstance(keys, list) or not keys or len(set(keys)) != len(keys):
            raise ValueError(f"Specify distinct parameters for {label}")
        for key in keys:
            if key not in declared or declared[key].type is not float:
                raise ValueError(f"Expected a floating-point parameter for {label}.{key}")
        if label in parameters:
            starts[label] = {}
            for key in keys:
                value = params.get(key, declared[key].default)
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Expected a positive finite starting value for {label}.{key}")
                starts[label][key] = float(value)

    root = Path(output) / base["name"] / "compass"
    plan = dict(campaign=spec, budget=budget, validation_seeds=validation, test_seeds=test)
    plan_path = root / "protocol.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError(f"Different tuning protocol in {root}. Choose a separate --output.")
    campaign._write_json(plan_path, plan)

    def evaluate(label, params):
        variant = {**agents[label], **params}
        run = dict(base, name="validation", agents={label: variant}, seeds=validation)
        directory = _run(run, root, jobs)
        scores = {}
        for task in campaign.expand(run):
            record = json.loads((directory / "tasks" / f"{task.task_id}.json").read_text())
            value = campaign._metric_value(record, "regret.cumulative_regret")
            if value is None or not record["success"] or record["task"]["task_id"] != task.task_id:
                raise ValueError(f"Missing or invalid validation regret for {task.task_id}")
            scores[task.seed] = value
        return scores

    history, selected = {}, {}
    for label, start in starts.items():
        trials = compass_search(start, lambda p, label=label: evaluate(label, p), budget)
        history[label] = trials
        selected[label] = min(trials, key=lambda t: t["mean"])["params"]
    for label, source in reuse.items():
        selected[label] = selected[source]
    for label, params in selected.items():
        agents[label].update(params)
    held_out = dict(base, name="test", agents=agents, seeds=test)
    campaign._write_json(root / "selection.json", dict(selected=selected, trials=history))
    campaign._write_json(root / "selected.json", held_out)
    return _run(held_out, root, jobs)
