"""
Interactive desktop dashboard for configuring and running bandit experiments.

Features:
- Select environment, agents, and core settings
- Edit env/agent parameters in JSON
- Run experiment from UI
- Visualize regret/reward curves
- View summary metrics and save run results
"""

from __future__ import annotations

import json
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Any, Dict, List

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

try:
    from bandit_lib import run_experiment
    from bandit_lib.agents import AGENT_TABLE
    from bandit_lib.envs import ENV_TABLE
except ImportError:
    import sys

    # Allow running from repository root:
    # python examples/experiment_dashboard.py
    repo_parent = Path(__file__).resolve().parents[2]
    if str(repo_parent) not in sys.path:
        sys.path.insert(0, str(repo_parent))
    from bandit_lib import run_experiment
    from bandit_lib.agents import AGENT_TABLE
    from bandit_lib.envs import ENV_TABLE


class ExperimentDashboard:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Bandit Lab Dashboard")
        self.root.geometry("1360x860")
        self.root.configure(bg="#10212f")

        self._worker: threading.Thread | None = None
        self._result = None
        self._last_summary: Dict[str, Dict[str, Any]] = {}

        self._build_style()
        self._build_layout()
        self._set_defaults()

    def _build_style(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Panel.TFrame", background="#10212f")
        style.configure("Card.TFrame", background="#17384f")
        style.configure(
            "Title.TLabel",
            background="#10212f",
            foreground="#eaf2f8",
            font=("Segoe UI Semibold", 16),
        )
        style.configure(
            "Label.TLabel",
            background="#17384f",
            foreground="#eaf2f8",
            font=("Segoe UI", 10),
        )
        style.configure("Run.TButton", font=("Segoe UI Semibold", 10))
        style.configure("Treeview", font=("Consolas", 10), rowheight=24)
        style.configure("Treeview.Heading", font=("Segoe UI Semibold", 10))

    def _build_layout(self) -> None:
        container = ttk.Frame(self.root, style="Panel.TFrame", padding=10)
        container.pack(fill="both", expand=True)

        header = ttk.Label(container, text="Bandit Lab Dashboard", style="Title.TLabel")
        header.pack(anchor="w", pady=(0, 8))

        main = ttk.PanedWindow(container, orient=tk.HORIZONTAL)
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main, style="Card.TFrame", padding=12)
        right = ttk.Frame(main, style="Card.TFrame", padding=12)
        main.add(left, weight=1)
        main.add(right, weight=2)

        self._build_left_panel(left)
        self._build_right_panel(right)

    def _build_left_panel(self, parent: ttk.Frame) -> None:
        row = 0
        ttk.Label(parent, text="Environment", style="Label.TLabel").grid(
            row=row, column=0, sticky="w"
        )
        self.env_var = tk.StringVar()
        env_combo = ttk.Combobox(
            parent, textvariable=self.env_var, values=sorted(ENV_TABLE.keys()), state="readonly"
        )
        env_combo.grid(row=row, column=1, sticky="ew", pady=4)
        row += 1

        ttk.Label(parent, text="Agents (multi-select)", style="Label.TLabel").grid(
            row=row, column=0, sticky="w"
        )
        self.agent_list = tk.Listbox(
            parent,
            selectmode=tk.MULTIPLE,
            height=8,
            bg="#eff6fb",
            font=("Consolas", 10),
            exportselection=False,
        )
        for agent in sorted(AGENT_TABLE.keys()):
            self.agent_list.insert(tk.END, agent)
        self.agent_list.grid(row=row, column=1, sticky="ew", pady=4)
        row += 1

        self.n_steps_var = tk.IntVar(value=1000)
        self.n_runs_var = tk.IntVar(value=3)
        self.n_arms_var = tk.IntVar(value=10)
        self.dim_var = tk.IntVar(value=20)
        self.n_jobs_var = tk.IntVar(value=2)
        self.parallel_var = tk.BooleanVar(value=False)
        self.metric_regret_var = tk.BooleanVar(value=True)
        self.metric_reward_var = tk.BooleanVar(value=True)
        self.metric_time_var = tk.BooleanVar(value=True)

        for label, var in [
            ("n_steps", self.n_steps_var),
            ("n_runs", self.n_runs_var),
            ("n_arms", self.n_arms_var),
            ("dim", self.dim_var),
            ("n_jobs", self.n_jobs_var),
        ]:
            ttk.Label(parent, text=label, style="Label.TLabel").grid(row=row, column=0, sticky="w")
            ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew", pady=2)
            row += 1

        ttk.Checkbutton(parent, text="Enable parallel", variable=self.parallel_var).grid(
            row=row, column=1, sticky="w", pady=(2, 8)
        )
        row += 1
        metrics_row = ttk.Frame(parent, style="Card.TFrame")
        metrics_row.grid(row=row, column=1, sticky="w", pady=(0, 8))
        ttk.Checkbutton(metrics_row, text="regret", variable=self.metric_regret_var).pack(
            side="left", padx=(0, 8)
        )
        ttk.Checkbutton(metrics_row, text="reward", variable=self.metric_reward_var).pack(
            side="left", padx=(0, 8)
        )
        ttk.Checkbutton(metrics_row, text="time", variable=self.metric_time_var).pack(side="left")
        row += 1

        ttk.Label(parent, text="env_params (JSON)", style="Label.TLabel").grid(
            row=row, column=0, sticky="w"
        )
        self.env_params_text = scrolledtext.ScrolledText(
            parent, width=36, height=5, font=("Consolas", 9)
        )
        self.env_params_text.grid(row=row, column=1, sticky="ew", pady=4)
        row += 1

        ttk.Label(parent, text="agent_params (JSON map)", style="Label.TLabel").grid(
            row=row, column=0, sticky="w"
        )
        self.agent_params_text = scrolledtext.ScrolledText(
            parent, width=36, height=6, font=("Consolas", 9)
        )
        self.agent_params_text.grid(row=row, column=1, sticky="ew", pady=4)
        row += 1

        self.status_var = tk.StringVar(value="Ready")
        ttk.Button(
            parent, text="Run Experiment", style="Run.TButton", command=self._run_clicked
        ).grid(row=row, column=1, sticky="ew", pady=(8, 4))
        row += 1
        ttk.Button(parent, text="Save Results JSON", command=self._save_results).grid(
            row=row, column=1, sticky="ew"
        )
        row += 1
        ttk.Label(parent, textvariable=self.status_var, style="Label.TLabel").grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(10, 0)
        )

        parent.columnconfigure(1, weight=1)

    def _build_right_panel(self, parent: ttk.Frame) -> None:
        top = ttk.Frame(parent, style="Card.TFrame")
        top.pack(fill="both", expand=True)

        self.figure = Figure(figsize=(9, 6), dpi=100)
        self.ax_regret = self.figure.add_subplot(211)
        self.ax_reward = self.figure.add_subplot(212)
        self.figure.tight_layout(pad=2.2)
        self.canvas = FigureCanvasTkAgg(self.figure, master=top)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        bottom = ttk.Frame(parent, style="Card.TFrame")
        bottom.pack(fill="x", pady=(8, 0))
        columns = ("agent", "success", "runs", "regret", "reward", "time")
        self.summary_tree = ttk.Treeview(bottom, columns=columns, show="headings", height=8)
        for col, title, width in [
            ("agent", "Agent", 140),
            ("success", "Success", 80),
            ("runs", "Total", 80),
            ("regret", "Cum Regret", 120),
            ("reward", "Cum Reward", 120),
            ("time", "Time(s)", 90),
        ]:
            self.summary_tree.heading(col, text=title)
            self.summary_tree.column(col, width=width, anchor="center")
        self.summary_tree.pack(fill="x")

    def _set_defaults(self) -> None:
        self.env_var.set("synthetic")
        self.env_params_text.insert("1.0", "{}")
        self.agent_params_text.insert(
            "1.0", '{"linucb": {"alpha": 1.0}, "egreedy": {"epsilon": 0.1}}'
        )
        for idx, name in enumerate(sorted(AGENT_TABLE.keys())):
            if name in {"linucb", "ucb1"}:
                self.agent_list.selection_set(idx)
        self._draw_empty()

    def _draw_empty(self) -> None:
        self.ax_regret.clear()
        self.ax_reward.clear()
        self.ax_regret.set_title("Cumulative Regret")
        self.ax_reward.set_title("Moving Average Reward")
        self.ax_regret.grid(alpha=0.3)
        self.ax_reward.grid(alpha=0.3)
        self.canvas.draw_idle()

    def _parse_json(self, raw: str, field: str) -> Dict[str, Any]:
        raw = raw.strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{field} is not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"{field} must be a JSON object")
        return parsed

    def _selected_agents(self) -> List[str]:
        idxs = self.agent_list.curselection()
        return [self.agent_list.get(i) for i in idxs]

    def _run_clicked(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            messagebox.showinfo("Running", "An experiment is already running.")
            return

        agents = self._selected_agents()
        if not agents:
            messagebox.showwarning("No Agent", "Please select at least one agent.")
            return

        try:
            env_params = self._parse_json(self.env_params_text.get("1.0", tk.END), "env_params")
            agent_params = self._parse_json(
                self.agent_params_text.get("1.0", tk.END), "agent_params"
            )
        except ValueError as exc:
            messagebox.showerror("Invalid Input", str(exc))
            return

        try:
            kwargs = {
                "agents": agents,
                "env": self.env_var.get(),
                "n_steps": int(self.n_steps_var.get()),
                "n_runs": int(self.n_runs_var.get()),
                "n_arms": int(self.n_arms_var.get()),
                "dim": int(self.dim_var.get()),
                "parallel": bool(self.parallel_var.get()),
                "n_jobs": int(self.n_jobs_var.get()),
                "metrics": self._selected_metrics(),
                "env_params": env_params,
                "agent_params": agent_params,
                "plot": False,
                "verbose": False,
            }
        except ValueError as exc:
            messagebox.showerror("Invalid Input", str(exc))
            return

        self.status_var.set("Running experiment...")
        self._worker = threading.Thread(
            target=self._run_experiment_worker, args=(kwargs,), daemon=True
        )
        self._worker.start()

    def _run_experiment_worker(self, kwargs: Dict[str, Any]) -> None:
        t0 = time.time()
        try:
            result = run_experiment(**kwargs)
            elapsed = time.time() - t0
            self.root.after(0, lambda: self._on_run_success(result, elapsed))
        except Exception as exc:
            self.root.after(0, lambda e=exc: self._on_run_error(e))

    def _on_run_error(self, exc: Exception) -> None:
        self.status_var.set("Run failed")
        messagebox.showerror("Run Error", str(exc))

    def _on_run_success(self, result: Any, elapsed: float) -> None:
        self._result = result
        self.status_var.set(f"Done in {elapsed:.2f}s")
        self._refresh_summary()
        self._refresh_plots()

    def _selected_metrics(self) -> List[str]:
        metrics: List[str] = []
        if self.metric_regret_var.get():
            metrics.append("regret")
        if self.metric_reward_var.get():
            metrics.append("reward")
        if self.metric_time_var.get():
            metrics.append("time")
        if not metrics:
            raise ValueError("At least one metric must be selected")
        return metrics

    def _refresh_summary(self) -> None:
        for item in self.summary_tree.get_children():
            self.summary_tree.delete(item)

        self._last_summary = {}
        for agent in self._selected_agents():
            s = self._result.get_summary(agent)
            self._last_summary[agent] = s
            self.summary_tree.insert(
                "",
                tk.END,
                values=(
                    agent,
                    s.get("success", 0),
                    s.get("total", 0),
                    f"{s.get('regret_cumulative_regret_mean', 0.0):.2f}",
                    f"{s.get('reward_cumulative_reward_mean', 0.0):.2f}",
                    f"{s.get('elapsed_time', 0.0):.2f}",
                ),
            )

    def _refresh_plots(self) -> None:
        self.ax_regret.clear()
        self.ax_reward.clear()

        for agent in self._selected_agents():
            regret_curve = self._mean_curve(agent, metric="regret", key="per_step_regret")
            reward_curve = self._mean_curve(agent, metric="reward", key="per_step_reward")

            if regret_curve.size:
                self.ax_regret.plot(np.cumsum(regret_curve), label=agent, linewidth=2.0)
            if reward_curve.size:
                window = min(100, len(reward_curve))
                if window > 1:
                    smooth = np.convolve(reward_curve, np.ones(window) / window, mode="valid")
                    self.ax_reward.plot(smooth, label=agent, linewidth=2.0)
                else:
                    self.ax_reward.plot(reward_curve, label=agent, linewidth=2.0)

        self.ax_regret.set_title("Cumulative Regret")
        self.ax_reward.set_title("Moving Average Reward")
        self.ax_regret.grid(alpha=0.3)
        self.ax_reward.grid(alpha=0.3)
        self.ax_regret.legend(loc="upper left")
        self.ax_reward.legend(loc="lower right")
        self.figure.tight_layout(pad=2.2)
        self.canvas.draw_idle()

    def _mean_curve(self, agent: str, metric: str, key: str) -> np.ndarray:
        runs = [r for r in self._result.get_agent_results(agent) if r.success]
        series: List[np.ndarray] = []
        for run in runs:
            metric_data = run.metrics.get(metric, {})
            values = metric_data.get(key)
            if isinstance(values, list) and values:
                arr = np.asarray(values, dtype=float)
                if arr.ndim == 1:
                    series.append(arr)
        if not series:
            return np.array([])
        min_len = min(len(arr) for arr in series)
        aligned = np.vstack([arr[:min_len] for arr in series])
        return np.mean(aligned, axis=0)

    def _save_results(self) -> None:
        if self._result is None:
            messagebox.showinfo("No Results", "Run an experiment first.")
            return

        path = filedialog.asksaveasfilename(
            title="Save results as JSON",
            defaultextension=".json",
            filetypes=[("JSON", "*.json")],
        )
        if not path:
            return
        self._result.save(path)
        self.status_var.set(f"Saved: {path}")


def main() -> None:
    root = tk.Tk()
    ExperimentDashboard(root)
    root.mainloop()


if __name__ == "__main__":
    main()
