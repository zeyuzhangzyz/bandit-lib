"""Unified project data storage helpers."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_STORAGE_ROOT = Path("storage")

# Safe preset name: alphanumeric, hyphens, underscores, dots.
_SAFE_NAME = re.compile(r"^[a-zA-Z0-9_\-][a-zA-Z0-9_\-. ]{0,126}$")


@dataclass
class ProjectDataStore:
    """Store generated artifacts by data category instead of scattering them."""

    root: Path = DEFAULT_STORAGE_ROOT

    def _ensure(self, *parts: str) -> Path:
        path = self.root.joinpath(*parts)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def dashboard_dir(self) -> Path:
        return self._ensure("dashboard")

    def dashboard_current_dir(self) -> Path:
        return self._ensure("dashboard", "current")

    def dashboard_history_dir(self) -> Path:
        return self._ensure("dashboard", "history")

    def dashboard_exports_dir(self) -> Path:
        return self._ensure("dashboard", "exports")

    def dashboard_presets_dir(self) -> Path:
        return self._ensure("dashboard", "presets")

    def write_json(self, path: Path, payload: Dict[str, Any]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path

    def write_text(self, path: Path, text: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def read_json(self, path: Path) -> Dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    def load_dashboard_state(self) -> Dict[str, Dict[str, Any]]:
        current_dir = self.dashboard_current_dir()
        config_path = current_dir / "config.json"
        payload_path = current_dir / "payload.json"
        result: Dict[str, Dict[str, Any]] = {}
        if config_path.exists():
            result["config"] = self.read_json(config_path)
        if payload_path.exists():
            result["payload"] = self.read_json(payload_path)
        return result

    def save_dashboard_state(
        self,
        config: Dict[str, Any],
        payload: Dict[str, Any],
        save_history: bool = True,
    ) -> Dict[str, Path]:
        current_dir = self.dashboard_current_dir()
        paths = {
            "config": self.write_json(current_dir / "config.json", config),
            "payload": self.write_json(current_dir / "payload.json", payload),
        }
        if save_history:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            history_dir = self.dashboard_history_dir() / stamp
            paths["history_config"] = self.write_json(history_dir / "config.json", config)
            paths["history_payload"] = self.write_json(history_dir / "payload.json", payload)
        return paths

    # -----------------------------------------------------------------
    # Named config presets
    # -----------------------------------------------------------------

    @staticmethod
    def _validate_preset_name(name: str) -> str:
        name = name.strip()
        if not name or not _SAFE_NAME.match(name):
            raise ValueError(f"Invalid preset name: {name!r}")
        return name

    def list_presets(self) -> List[Dict[str, Any]]:
        """Return list of {name, updated_at} for all saved presets."""
        presets_dir = self.dashboard_presets_dir()
        result = []
        for path in sorted(presets_dir.glob("*.json")):
            try:
                data = self.read_json(path)
                result.append(
                    {
                        "name": path.stem,
                        "updated_at": data.get("_saved_at", ""),
                        "description": data.get("_description", ""),
                    }
                )
            except Exception:
                result.append({"name": path.stem, "updated_at": "", "description": ""})
        return result

    def save_preset(
        self,
        name: str,
        config: Dict[str, Any],
        description: str = "",
    ) -> Path:
        """Save a named config preset."""
        name = self._validate_preset_name(name)
        config_copy = dict(config)
        config_copy["_saved_at"] = datetime.now().isoformat()
        config_copy["_description"] = description
        path = self.dashboard_presets_dir() / f"{name}.json"
        return self.write_json(path, config_copy)

    def load_preset(self, name: str) -> Dict[str, Any]:
        """Load a named config preset."""
        name = self._validate_preset_name(name)
        path = self.dashboard_presets_dir() / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"Preset not found: {name}")
        data = self.read_json(path)
        # Strip internal metadata before returning
        data.pop("_saved_at", None)
        data.pop("_description", None)
        return data

    def delete_preset(self, name: str) -> bool:
        """Delete a named config preset. Returns True if deleted."""
        name = self._validate_preset_name(name)
        path = self.dashboard_presets_dir() / f"{name}.json"
        if path.exists():
            path.unlink()
            return True
        return False

    # -----------------------------------------------------------------
    # Experiment runs (TensorBoard-style)
    # -----------------------------------------------------------------

    def runs_dir(self) -> Path:
        return self._ensure("runs")

    def _run_dir(self, run_id: str) -> Path:
        return self.runs_dir() / run_id

    def save_run(
        self,
        run_id: str,
        config: Dict[str, Any],
        curves: Dict[str, Any],
        summary: Dict[str, Any],
        *,
        status: str = "completed",
        tags: Optional[List[str]] = None,
        notes: str = "",
        duration: float = 0.0,
    ) -> Path:
        """Persist a completed experiment run.

        Directory layout::

            storage/runs/{run_id}/
                meta.json    — id, timestamp, config, status, tags, notes
                curves.json  — per-agent time-series curves
                summary.json — per-agent final scalar metrics
        """
        run_dir = self._run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        meta = {
            "id": run_id,
            "created_at": datetime.now().isoformat(),
            "status": status,
            "tags": tags or [],
            "notes": notes,
            "duration": duration,
            "agents": config.get("agents", []),
            "env": config.get("env", ""),
            "n_steps": config.get("n_steps", 0),
            "n_arms": config.get("n_arms", 0),
            "dim": config.get("dim", 0),
            "seed": config.get("seed", 0),
            "config": config,
        }
        self.write_json(run_dir / "meta.json", meta)
        self.write_json(run_dir / "curves.json", curves)
        self.write_json(run_dir / "summary.json", summary)
        return run_dir

    def list_runs(
        self,
        tag: Optional[str] = None,
        env: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        """List all saved runs (most recent first), with optional filters.

        Returns only metadata — curves are not included (use load_run for full data).
        """
        runs_dir = self.runs_dir()
        entries = []
        for meta_path in runs_dir.glob("*/meta.json"):
            try:
                meta = self.read_json(meta_path)
            except Exception:
                continue
            if tag and tag not in meta.get("tags", []):
                continue
            if env and meta.get("env", "") != env:
                continue
            # Don't include the full config in list view — too heavy
            listing = {k: v for k, v in meta.items() if k != "config"}
            entries.append(listing)

        entries.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return entries[:limit]

    def load_run(self, run_id: str) -> Dict[str, Any]:
        """Load a complete run with meta + curves + summary."""
        run_dir = self._run_dir(run_id)
        meta_path = run_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Run not found: {run_id}")

        meta = self.read_json(meta_path)
        curves_path = run_dir / "curves.json"
        summary_path = run_dir / "summary.json"
        result = {"meta": meta}
        if curves_path.exists():
            result["curves"] = self.read_json(curves_path)
        if summary_path.exists():
            result["summary"] = self.read_json(summary_path)
        return result

    def update_run_meta(
        self,
        run_id: str,
        tags: Optional[List[str]] = None,
        notes: Optional[str] = None,
        star: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Update mutable fields on a run's metadata."""
        run_dir = self._run_dir(run_id)
        meta_path = run_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Run not found: {run_id}")
        meta = self.read_json(meta_path)
        if tags is not None:
            meta["tags"] = tags
        if notes is not None:
            meta["notes"] = notes
        if star is not None:
            meta["star"] = star
        self.write_json(meta_path, meta)
        return meta

    def delete_run(self, run_id: str) -> bool:
        """Delete a run and all its data."""
        run_dir = self._run_dir(run_id)
        if run_dir.exists() and run_dir.is_dir():
            shutil.rmtree(run_dir)
            return True
        return False
