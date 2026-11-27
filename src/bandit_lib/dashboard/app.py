"""
Flask backend for the Bandit Algorithm Dashboard.

Run directly:  python -m bandit_lib.dashboard.app
"""

from __future__ import annotations

import inspect
import json
import multiprocessing as mp
import os
import queue
import shutil
import sys
import tempfile
import threading
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Dict

import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory
from werkzeug.serving import make_server

# ---------------------------------------------------------------------------
# Ensure bandit_lib is importable
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from bandit_lib.agents import AGENT_TABLE  # noqa: E402
from bandit_lib.data.loaders import (  # noqa: E402
    DataBundle,
    auto_detect_data_dir,
    load_amazon_reviews_2023,
    load_kuairec,
    load_lastfm_2k,
    load_movielens_npy,
    load_yelp_npy,
)
from bandit_lib.data.transforms import decompose_interactions  # noqa: E402
from bandit_lib.envs import ENV_TABLE  # noqa: E402
from bandit_lib.evaluation.web_dashboard import (  # noqa: E402
    build_demo_payload,
    build_story_payload,
)


def _find_web_root() -> Path:
    """Locate the unified site in a checkout or an installed wheel."""
    candidates = (
        Path(__file__).resolve().parents[3] / "docs" / "web",
        Path(sys.prefix) / "share" / "bandit-lib" / "web",
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


# The checked-in site is the single frontend for docs, exploration, experiments,
# and benchmark reports. Wheels install the same files under ``share/``.
_WEB_ROOT = _find_web_root()

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)

# ---------------------------------------------------------------------------
# Run storage: run_id -> {queue, cancel, thread, procs}
# ---------------------------------------------------------------------------
_runs: Dict[str, Dict[str, Any]] = {}

# ---------------------------------------------------------------------------
# Real-data bundle cache: dataset, extractor settings, seed, and source path.
# ---------------------------------------------------------------------------
_bundle_cache: Dict[tuple, DataBundle] = {}

_REAL_DATA_ENVS = {"yelp", "movielens", "lastfm", "amazon_reviews_2023", "kuairec"}
_CLUSTERING_AGENTS = {"club", "sclub", "cofiba", "unicorn", "uniscorn", "locb"}


def _get_or_build_bundle(
    dataset: str,
    method: str,
    target_dim: int,
    seed: int,
    data_dir: str = "",
    feedback_type: str = "continuous",
    k_core: int = 5,
    amazon_category: str = "All_Beauty",
    kuairec_matrix: str = "small",
) -> tuple:
    """Return (bundle, cached_hit: bool)."""
    resolved_dir = data_dir or os.environ.get("BANDIT_DATA_DIR", "") or auto_detect_data_dir()
    key = (
        dataset,
        method,
        target_dim,
        seed,
        str(resolved_dir),
        feedback_type,
        k_core,
        amazon_category,
        kuairec_matrix,
    )
    if key in _bundle_cache:
        return _bundle_cache[key], True

    if not resolved_dir:
        raise RuntimeError(
            "Dataset directory not found. Set the Runner data path or BANDIT_DATA_DIR."
        )
    if dataset == "lastfm":
        bundle = load_lastfm_2k(
            data_dir=resolved_dir,
            dim=target_dim,
            feedback_type=feedback_type,
            k_core=k_core,
            seed=seed,
        )
    elif dataset == "amazon_reviews_2023":
        bundle = load_amazon_reviews_2023(
            data_dir=resolved_dir,
            category=amazon_category,
            dim=target_dim,
            feedback_type=feedback_type,
            k_core=k_core,
            seed=seed,
        )
    elif dataset == "kuairec":
        bundle = load_kuairec(
            data_dir=resolved_dir,
            matrix=kuairec_matrix,
            dim=target_dim,
            feedback_type=feedback_type,
            k_core=k_core,
            seed=seed,
        )
    else:
        loader = load_yelp_npy if dataset == "yelp" else load_movielens_npy
        raw = loader(data_dir=resolved_dir)
        bundle = decompose_interactions(raw, method=method, target_dim=target_dim, seed=seed)
    _bundle_cache[key] = bundle
    return bundle, False


# ---------------------------------------------------------------------------
# Agent categories & parameter metadata
# ---------------------------------------------------------------------------
AGENT_CATEGORIES: Dict[str, str] = {
    "linucb": "classical",
    "linucb_global": "classical",
    "linucb_ind": "classical",
    "linucb_input": "classical",
    "greedy_global": "classical",
    "greedy_input": "classical",
    "ucb1": "classical",
    "egreedy": "classical",
    "thompson": "classical",
    "periodic_offline": "offline",
    "club": "clustering",
    "sclub": "clustering",
    "cofiba": "clustering",
    "unicorn": "clustering",
    "uniscorn": "clustering",
    "locb": "clustering",
    "neural_ucb": "neural",
    "eenet": "neural",
    "neural_ts": "neural",
    "neural_epsilon": "neural",
    "cnn_ucb": "neural",
    "cnn_ts": "neural",
    "cnn_epsilon": "neural",
}

_GLOBAL_PARAMS = {"self", "n_arms", "dim", "n_users", "kw"}


def _get_agent_tunables(name: str) -> Dict[str, Any]:
    cls = AGENT_TABLE[name]
    try:
        from bandit_lib.agents.params import get_tunable_defaults

        params = get_tunable_defaults(cls)
        if params:
            return params
    except Exception:
        pass

    sig = inspect.signature(cls.__init__)
    params: Dict[str, Any] = {}
    for pname, p in sig.parameters.items():
        if pname in _GLOBAL_PARAMS or p.kind == inspect.Parameter.VAR_KEYWORD:
            continue
        if p.default is not inspect.Parameter.empty:
            val = p.default
            if isinstance(val, (int, float, bool)):
                params[pname] = val
    return params


def _get_env_tunables(name: str) -> Dict[str, Any]:
    cls = ENV_TABLE[name]
    sig = inspect.signature(cls.__init__)
    params: Dict[str, Any] = {}
    for pname, p in sig.parameters.items():
        if pname in {"self", "seed"} or p.kind == inspect.Parameter.VAR_KEYWORD:
            continue
        if p.default is not inspect.Parameter.empty:
            val = p.default
            if isinstance(val, (int, float, bool, str)):
                params[pname] = val
    return params


# ===================================================================
# Worker function — runs ONE agent in a child process
# ===================================================================
# Must be top-level (picklable on Windows "spawn").


def _agent_worker(wc: dict, mp_q: mp.Queue):
    """Execute a single agent experiment.  Runs in a child process."""
    # Ensure imports (child process has a fresh interpreter on Windows)
    import sys as _sys

    _root = str(Path(__file__).resolve().parent.parent.parent)
    if _root not in _sys.path:
        _sys.path.insert(0, _root)

    agent_name = wc["agent_name"]
    try:
        import numpy as _np

        from bandit_lib.experiment.registry import Registry as _Reg

        env_name = wc["env"]
        n_arms = wc["n_arms"]
        n_steps = wc["n_steps"]
        seed = wc["seed"]
        ckpt = wc["checkpoint_interval"]
        is_real = env_name in _REAL_DATA_ENVS

        # ── Build environment ────────────────────────────────────
        if is_real:
            from bandit_lib.data.loaders import DataBundle as _DB
            from bandit_lib.envs.real_data import RealDataEnv as _RDE

            dp = wc["_data_path"]
            meta = {}
            train_mask_path = os.path.join(dp, "train_mask.npy")
            if os.path.isfile(train_mask_path):
                meta["train_mask"] = _np.load(train_mask_path)
            bundle = _DB(
                user_features=_np.load(os.path.join(dp, "uf.npy")),
                item_features=_np.load(os.path.join(dp, "if.npy")),
                interactions=_np.load(os.path.join(dp, "inter.npy")),
                name=env_name,
                meta=meta,
            )
            env = _RDE(data=bundle, n_arms=n_arms, noise_std=0.0, arrival="uniform", seed=seed)
            dim = bundle.item_features.shape[1]
            n_users = bundle.user_features.shape[0]
        else:
            dim = wc["dim"]
            n_users = wc["n_users"]
            env_cls = _Reg.get_env(env_name)
            ep = dict(wc.get("env_params", {}))
            if env_name != "bandit_dataset":
                ep.setdefault("n_arms", n_arms)
                ep.setdefault("dim", dim)
                ep.setdefault("seed", seed)
            if env_name in ("clustering", "heterogeneous"):
                ep.setdefault("n_users", n_users)
            env = env_cls(**ep)
        env.reset()

        # ── Build agent ──────────────────────────────────────────
        _CL = {"club", "sclub", "cofiba", "unicorn", "uniscorn", "locb"}
        agent_cls = _Reg.get_agent(agent_name)
        ap = dict(wc.get("agent_params", {}).get(agent_name, {}))
        ap.setdefault("n_arms", n_arms)
        ap.setdefault("dim", dim)
        if agent_name in _CL:
            ap.setdefault("n_users", n_users)
        agent = agent_cls(**ap)

        mp_q.put({"type": "start", "agent": agent_name, "total_steps": n_steps})

        # ── Run loop ─────────────────────────────────────────────
        cum_regret = 0.0
        cum_reward = 0.0
        for t in range(1, n_steps + 1):
            ctx = env.get_context()
            action = agent.select_arm(ctx)
            result = env.step(action)
            agent.update(ctx, action, result.reward)

            cum_regret += max(0.0, result.opt_reward - result.reward)
            cum_reward += result.reward

            if t % ckpt == 0 or t == n_steps:
                mp_q.put(
                    {
                        "type": "checkpoint",
                        "agent": agent_name,
                        "step": t,
                        "cumulative_regret": round(cum_regret, 4),
                        "cumulative_reward": round(cum_reward, 4),
                        "avg_regret": round(cum_regret / t, 6),
                        "avg_reward": round(cum_reward / t, 6),
                    }
                )

        mp_q.put(
            {
                "type": "agent_done",
                "agent": agent_name,
                "total_regret": round(cum_regret, 4),
                "total_reward": round(cum_reward, 4),
            }
        )

    except Exception as exc:
        mp_q.put({"type": "agent_error", "agent": agent_name, "error": str(exc)})


# ===================================================================
# Orchestrator — called in a background *thread* inside Flask
# ===================================================================


def _run_experiment(config: dict, sse_q: queue.Queue, cancel: threading.Event):
    """Prepare data, fan out workers, forward results to SSE queue."""
    data_tmp = None
    procs: list = []
    try:
        agent_names = config.get("agents", ["linucb"])
        env_name = config.get("env", "synthetic")
        n_arms = int(config.get("n_arms", 10))
        n_steps = int(config.get("n_steps", 5000))
        seed = int(config.get("seed", 42))
        checkpoint_interval = int(config.get("checkpoint_interval", 100))

        is_real = env_name in _REAL_DATA_ENVS

        # ── 1.  Prepare data (main process, cached) ─────────────
        dim = int(config.get("dim", 20))
        n_users = int(config.get("n_users", 50))

        if is_real:
            decomp_method = config.get("decomp_method", "svd")
            target_dim = int(config.get("target_dim", 20))
            data_dir = str(config.get("data_dir", "")).strip()
            feedback_type = str(config.get("feedback_type", "continuous"))
            k_core = int(config.get("k_core", 5))
            amazon_category = str(config.get("amazon_category", "All_Beauty"))
            kuairec_matrix = str(config.get("kuairec_matrix", "small"))
            if env_name in {"lastfm", "amazon_reviews_2023", "kuairec"}:
                decomp_method = "sparse_randomized_svd"

            bundle, cached = _get_or_build_bundle(
                env_name,
                decomp_method,
                target_dim,
                seed,
                data_dir,
                feedback_type,
                k_core,
                amazon_category,
                kuairec_matrix,
            )
            dim = bundle.item_features.shape[1]
            n_users = bundle.user_features.shape[0]

            sse_q.put(
                {
                    "type": "preparing",
                    "message": (
                        f"Cached {env_name} ({decomp_method}, dim={target_dim})"
                        if cached
                        else f"Loaded {env_name} + {decomp_method}(dim={target_dim})"
                    ),
                    "cached": cached,
                }
            )
            sse_q.put(
                {
                    "type": "data_info",
                    "dataset": env_name,
                    "method": decomp_method,
                    "n_users": n_users,
                    "n_items": bundle.n_items,
                    "dim": dim,
                    "n_interactions": int(bundle.interactions.shape[0]),
                    "n_train": int(bundle.training_interactions.shape[0]),
                    "n_evaluation": int(bundle.evaluation_interactions.shape[0]),
                    "interaction_split": bundle.interaction_split,
                    "feedback_type": bundle.meta.get("feedback_type"),
                    "cached": cached,
                }
            )

            # Save to temp dir so child processes can mmap / load fast
            data_tmp = tempfile.mkdtemp(prefix="bandit_")
            np.save(os.path.join(data_tmp, "uf.npy"), bundle.user_features)
            np.save(os.path.join(data_tmp, "if.npy"), bundle.item_features)
            np.save(os.path.join(data_tmp, "inter.npy"), bundle.interactions)
            if bundle.meta.get("train_mask") is not None:
                np.save(os.path.join(data_tmp, "train_mask.npy"), bundle.meta["train_mask"])

        # ── 2.  Spawn one process per agent ──────────────────────
        mp_q = mp.Queue()
        n_workers = min(len(agent_names), os.cpu_count() or 4)

        sse_q.put(
            {
                "type": "parallel_info",
                "n_agents": len(agent_names),
                "n_workers": n_workers,
            }
        )

        for name in agent_names:
            wc = {
                "agent_name": name,
                "env": env_name,
                "env_params": config.get("env_params", {}),
                "agent_params": config.get("agent_params", {}),
                "n_arms": n_arms,
                "dim": dim,
                "n_users": n_users,
                "n_steps": n_steps,
                "seed": seed,
                "checkpoint_interval": checkpoint_interval,
            }
            if is_real:
                wc["_data_path"] = data_tmp

            p = mp.Process(target=_agent_worker, args=(wc, mp_q), daemon=True)
            p.start()
            procs.append(p)

        # ── 3.  Monitor: forward mp_q → sse_q ───────────────────
        done_count = 0
        while done_count < len(agent_names):
            # Check cancel
            if cancel.is_set():
                for p in procs:
                    p.terminate()
                sse_q.put({"type": "cancelled"})
                return

            try:
                msg = mp_q.get(timeout=0.3)
                sse_q.put(msg)
                if msg["type"] in ("agent_done", "agent_error"):
                    done_count += 1
            except Exception:
                # queue.Empty — just loop
                pass

        sse_q.put({"type": "done"})

    except Exception as exc:
        sse_q.put({"type": "error", "error": str(exc)})

    finally:
        # Wait for child processes
        for p in procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        # Cleanup temp data
        if data_tmp and os.path.isdir(data_tmp):
            shutil.rmtree(data_tmp, ignore_errors=True)


# ===================================================================
# Routes
# ===================================================================


# ── Serve docs/web/ as root (preserves all old URLs) ─────────────


@app.route("/")
def root_index():
    return send_from_directory(_WEB_ROOT, "index.html")


@app.route("/<path:filename>")
def static_files(filename):
    """Serve any file from docs/web/ (dashboard.html, runner.html, CSS, JS, etc.)."""
    # Only serve if it's a real file; let API routes take precedence
    target = _WEB_ROOT / filename
    if target.is_file():
        return send_from_directory(_WEB_ROOT, filename)
    return jsonify({"error": "not found"}), 404


# ── API: experiment runner ───────────────────────────────────────


@app.route("/api/meta")
def meta():
    agents = {}
    for name in AGENT_TABLE:
        agents[name] = {
            "category": AGENT_CATEGORIES.get(name, "other"),
            "params": _get_agent_tunables(name),
        }
    envs = {}
    for name in ENV_TABLE:
        envs[name] = {"params": _get_env_tunables(name)}
    return jsonify({"agents": agents, "envs": envs})


@app.route("/api/health")
def health():
    return jsonify({"ok": True, "web_root": str(_WEB_ROOT)})


@app.route("/api/run", methods=["POST"])
def start_run():
    config = request.json
    run_id = uuid.uuid4().hex[:8]
    q: queue.Queue = queue.Queue()
    cancel_evt = threading.Event()
    _runs[run_id] = {"queue": q, "cancel": cancel_evt}

    t = threading.Thread(target=_run_experiment, args=(config, q, cancel_evt), daemon=True)
    t.start()
    _runs[run_id]["thread"] = t
    return jsonify({"run_id": run_id})


@app.route("/api/stream/<run_id>")
def stream(run_id: str):
    entry = _runs.get(run_id)
    if entry is None:
        return jsonify({"error": "unknown run_id"}), 404
    q = entry["queue"]

    def generate():
        while True:
            try:
                msg = q.get(timeout=60)
                yield f"data: {json.dumps(msg)}\n\n"
                if msg.get("type") in ("done", "cancelled", "error"):
                    _runs.pop(run_id, None)
                    break
            except queue.Empty:
                yield ": keepalive\n\n"

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/stop/<run_id>", methods=["POST"])
def stop(run_id: str):
    entry = _runs.get(run_id)
    if entry:
        entry["cancel"].set()
        return jsonify({"status": "stopping"})
    return jsonify({"status": "not_found"}), 404


# ── API: environment explorer (old dashboard) ────────────────────


@app.route("/api/payload", methods=["GET", "POST"])
def payload():
    """Return / regenerate the environment explorer payload."""
    try:
        store = _get_store()
        current = store.load_dashboard_state()
        config = request.json if request.method == "POST" else current.get("config")
        data = build_demo_payload(config=config)
        data["storage_root"] = str(store.root)
        store.save_dashboard_state(
            data["controls"]["config"],
            data,
            save_history=request.method == "POST",
        )
        return jsonify(data)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/story", methods=["POST"])
def story():
    """Return only the story for the currently selected environment.

    Faster than /api/payload because it transmits ~25% of the data and the
    browser only re-renders the one section that changed.
    """
    config = request.json or {}
    env_name = config.get("selected_env", "contextual")
    try:
        data = build_story_payload(env_name=env_name, config=config)
        return jsonify(data)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/run_sync", methods=["POST"])
def run_sync():
    """Synchronous experiment runner used by the explorer's algorithm debugger."""
    try:
        from bandit_lib.experiment.runner import run_experiment as _run_exp

        params = request.json
        agents = params.get("agents", ["linucb", "ucb1", "egreedy", "thompson"])
        env = params.get("env", "synthetic")
        n_steps = min(int(params.get("n_steps", 2000)), 10000)
        n_runs = min(int(params.get("n_runs", 3)), 10)
        env_params = params.get("env_params", {})

        result = _run_exp(
            agents=agents,
            env=env,
            n_steps=n_steps,
            n_runs=n_runs,
            env_params=env_params,
            plot=False,
            verbose=False,
        )

        curves = {}
        for agent_name in agents:
            runs = result.get_agent_results(agent_name)
            successful = [r for r in runs if r.success]
            if not successful:
                continue
            regret_lists = [
                r.metrics.get("regret", {}).get("per_step_regret", []) for r in successful
            ]
            reward_lists = [
                r.metrics.get("reward", {}).get("per_step_reward", []) for r in successful
            ]
            if regret_lists and regret_lists[0]:
                min_len = min(len(a) for a in regret_lists)
                cum_regret = (
                    np.cumsum(np.array([a[:min_len] for a in regret_lists]), axis=1)
                    .mean(axis=0)
                    .tolist()
                )
            else:
                cum_regret = []
            if reward_lists and reward_lists[0]:
                min_len = min(len(a) for a in reward_lists)
                cum_reward = (
                    np.cumsum(np.array([a[:min_len] for a in reward_lists]), axis=1)
                    .mean(axis=0)
                    .tolist()
                )
            else:
                cum_reward = []
            summary = result.get_summary(agent_name)
            curves[agent_name] = {
                "cumulative_regret": cum_regret,
                "cumulative_reward": cum_reward,
                "final_regret": summary.get("regret_cumulative_regret_mean", 0),
                "final_reward": summary.get("reward_cumulative_reward_mean", 0),
                "elapsed": summary.get("elapsed_time", 0),
            }
        return jsonify({"agents": agents, "curves": curves, "n_steps": n_steps, "n_runs": n_runs})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


# ===================================================================
# Named config presets
# ===================================================================

_store = None


def _get_store():
    global _store
    if _store is None:
        from bandit_lib.data.storage import ProjectDataStore

        _store = ProjectDataStore()
    return _store


def _set_storage_root(storage_root: str | Path) -> None:
    """Configure the process-local dashboard store before serving requests."""
    global _store
    from bandit_lib.data.storage import ProjectDataStore

    _store = ProjectDataStore(Path(storage_root))


@app.route("/api/configs", methods=["GET"])
def list_configs():
    """List all saved config presets."""
    try:
        presets = _get_store().list_presets()
        return jsonify({"presets": presets})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/configs/<name>", methods=["GET"])
def load_config(name):
    """Load a named config preset."""
    try:
        config = _get_store().load_preset(name)
        return jsonify({"name": name, "config": config})
    except FileNotFoundError:
        return jsonify({"error": f"Preset not found: {name}"}), 404
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/configs/<name>", methods=["PUT", "POST"])
def save_config(name):
    """Save a named config preset."""
    try:
        body = request.json or {}
        config = body.get("config", body)
        description = body.get("description", "")
        _get_store().save_preset(name, config, description)
        return jsonify({"ok": True, "name": name})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/configs/<name>", methods=["DELETE"])
def delete_config(name):
    """Delete a named config preset."""
    try:
        deleted = _get_store().delete_preset(name)
        if not deleted:
            return jsonify({"error": f"Preset not found: {name}"}), 404
        return jsonify({"ok": True, "name": name})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


# ===================================================================
# Experiment runs (TensorBoard-style history)
# ===================================================================


@app.route("/api/runs", methods=["GET"])
def list_runs():
    """List all saved experiment runs (most recent first)."""
    try:
        tag = request.args.get("tag")
        env = request.args.get("env")
        limit = int(request.args.get("limit", 200))
        runs = _get_store().list_runs(tag=tag, env=env, limit=limit)
        return jsonify({"runs": runs})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/runs/<run_id>", methods=["GET"])
def get_run(run_id):
    """Load a complete run with metadata, curves, and summary."""
    try:
        data = _get_store().load_run(run_id)
        return jsonify(data)
    except FileNotFoundError:
        return jsonify({"error": f"Run not found: {run_id}"}), 404
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/runs/<run_id>", methods=["PATCH", "POST"])
def update_run(run_id):
    """Update mutable run metadata (tags, notes, star)."""
    try:
        body = request.json or {}
        meta = _get_store().update_run_meta(
            run_id,
            tags=body.get("tags"),
            notes=body.get("notes"),
            star=body.get("star"),
        )
        return jsonify({"ok": True, "meta": meta})
    except FileNotFoundError:
        return jsonify({"error": f"Run not found: {run_id}"}), 404
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/runs/<run_id>", methods=["DELETE"])
def delete_run(run_id):
    """Delete a run and all its data."""
    try:
        deleted = _get_store().delete_run(run_id)
        if not deleted:
            return jsonify({"error": f"Run not found: {run_id}"}), 404
        return jsonify({"ok": True, "id": run_id})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/runs/save", methods=["POST"])
def save_run_from_browser():
    """Save a completed run's data sent from the browser.

    The browser sends the accumulated curves + config after a run completes.
    This avoids modifying the SSE worker pipeline.
    """
    try:
        body = request.json or {}
        run_id = body.get("run_id", "")
        config = body.get("config", {})
        curves = body.get("curves", {})
        summary = body.get("summary", {})
        duration = body.get("duration", 0.0)
        tags = body.get("tags", [])
        notes = body.get("notes", "")

        if not run_id:
            run_id = uuid.uuid4().hex[:8]

        _get_store().save_run(
            run_id=run_id,
            config=config,
            curves=curves,
            summary=summary,
            duration=duration,
            tags=tags,
            notes=notes,
        )
        return jsonify({"ok": True, "id": run_id})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


# ===================================================================
# Server API and entry point
# ===================================================================
def create_dashboard_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    storage_root: str | Path = "storage",
):
    """Create the canonical Flask dashboard server without starting it."""
    _set_storage_root(storage_root)
    server = make_server(host, port, app, threaded=True)
    actual_host, actual_port = server.server_address[:2]
    return server, f"http://{actual_host}:{actual_port}"


def run_dashboard_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    storage_root: str | Path = "storage",
    open_browser: bool = True,
) -> None:
    """Serve the unified documentation and dashboard until interrupted."""
    mp.set_start_method("spawn", force=True)
    server, url = create_dashboard_server(host=host, port=port, storage_root=storage_root)
    print("=" * 60)
    print(f"  Bandit Lab  —  {url}")
    print()
    print("  /                  Docs home")
    print("  /dashboard.html    Environment explorer")
    print("  /runner.html       Experiment runner")
    print("  /benchmark.html    Docker benchmark reports")
    print(f"  Storage            {Path(storage_root).resolve()}")
    print("=" * 60)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    run_dashboard_server()
