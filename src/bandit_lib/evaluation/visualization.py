"""
Visualization utilities for bandit experiments.

Provides comprehensive visualization tools including:
- Cumulative regret and reward curves
- Confidence intervals and error bands
- Bar charts, heatmaps, radar charts
- Statistical tests (t-test, Wilcoxon, Mann-Whitney)
- Summary tables (plain text and LaTeX)
- Publication-ready plots
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    plt = None

try:
    from scipy import stats

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# =============================================================================
# Plot style
# =============================================================================


@dataclass
class PlotStyle:
    """Style configuration for plots."""

    title_fontsize: int = 14
    label_fontsize: int = 12
    legend_fontsize: int = 10
    tick_fontsize: int = 10
    line_width: float = 2.0
    marker_size: float = 4.0
    alpha: float = 0.2  # For confidence bands
    color_cycle: Optional[List[str]] = None

    def __post_init__(self):
        if self.color_cycle is None:
            self.color_cycle = [
                "#1f77b4",
                "#ff7f0e",
                "#2ca02c",
                "#d62728",
                "#9467bd",
                "#8c564b",
                "#e377c2",
                "#7f7f7f",
                "#bcbd22",
                "#17becf",
                "#aec7e8",
                "#ffbb78",
                "#98df8a",
                "#ff9896",
                "#c5b0d5",
            ]


# Global style
STYLE = PlotStyle()


def set_style(**kwargs) -> None:
    """Set global plot style."""
    global STYLE
    for key, value in kwargs.items():
        if hasattr(STYLE, key):
            setattr(STYLE, key, value)


# =============================================================================
# Statistical utilities
# =============================================================================


def compute_confidence_interval(
    data: np.ndarray, confidence: float = 0.95
) -> Tuple[float, float, float]:
    """Compute mean and confidence interval.

    Parameters
    ----------
    data : np.ndarray
        Data array (can be 2D with runs along first axis).
    confidence : float
        Confidence level.

    Returns
    -------
    tuple
        (mean, lower_bound, upper_bound).
    """
    data = np.asarray(data)
    if data.ndim == 1:
        mean = np.mean(data)
        sem = stats.sem(data) if HAS_SCIPY else np.std(data) / np.sqrt(len(data))
        if HAS_SCIPY:
            ci = stats.t.interval(confidence, len(data) - 1, loc=mean, scale=sem)
            return mean, ci[0], ci[1]
        else:
            return mean, mean - 1.96 * sem, mean + 1.96 * sem
    else:
        # Multiple rows = multiple runs
        mean = np.mean(data, axis=0)
        std = np.std(data, axis=0)
        return (
            mean,
            mean - 1.96 * std / np.sqrt(data.shape[0]),
            mean + 1.96 * std / np.sqrt(data.shape[0]),
        )


def compute_statistics(
    values1: np.ndarray, values2: np.ndarray, test: str = "ttest"
) -> Dict[str, float]:
    """Compute statistical test between two sets of values.

    Parameters
    ----------
    values1, values2 : np.ndarray
        Sample arrays.
    test : str
        Test to use: 'ttest', 'wilcoxon', 'mannwhitney'.

    Returns
    -------
    dict
        Dictionary with test statistic and p-value.
    """
    if not HAS_SCIPY:
        return {"error": "scipy not available"}

    values1 = np.asarray(values1).flatten()
    values2 = np.asarray(values2).flatten()

    try:
        if test == "ttest":
            stat, pval = stats.ttest_ind(values1, values2)
        elif test == "wilcoxon":
            if len(values1) != len(values2):
                return {"error": "Wilcoxon requires paired samples"}
            stat, pval = stats.wilcoxon(values1, values2)
        elif test == "mannwhitney":
            stat, pval = stats.mannwhitneyu(values1, values2)
        else:
            return {"error": f"Unknown test: {test}"}

        return {
            "test": test,
            "statistic": float(stat),
            "p_value": float(pval),
            "significant": pval < 0.05,
            "mean1": float(np.mean(values1)),
            "mean2": float(np.mean(values2)),
            "std1": float(np.std(values1)),
            "std2": float(np.std(values2)),
        }
    except Exception as e:
        return {"error": str(e)}


def compute_effect_size(values1: np.ndarray, values2: np.ndarray) -> float:
    """Compute Cohen's d effect size."""
    if not HAS_SCIPY:
        return 0.0

    values1 = np.asarray(values1).flatten()
    values2 = np.asarray(values2).flatten()

    n1, n2 = len(values1), len(values2)
    var1, var2 = np.var(values1, ddof=1), np.var(values2, ddof=1)

    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    if pooled_std == 0:
        return 0.0

    return (np.mean(values1) - np.mean(values2)) / pooled_std


# =============================================================================
# Plotting functions
# =============================================================================


def plot_with_ci(
    x: np.ndarray,
    mean: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    ax,
    label: str = "",
    color: str = None,
    style: PlotStyle = STYLE,
    **kwargs,
):
    """Plot a line with confidence interval band."""
    if color is None:
        color = style.color_cycle[ax._num_lines % len(style.color_cycle)]

    # Main line
    ax.plot(x, mean, label=label, color=color, linewidth=style.line_width, **kwargs)

    # Confidence band
    ax.fill_between(x, lower, upper, alpha=style.alpha, color=color)

    return color


def plot_regret_curves(
    results: Dict[str, Dict[str, Any]],
    title: str = "Cumulative Regret Comparison",
    save_path: Optional[str] = None,
    show: bool = False,
    confidence: float = 0.95,
    smooth_window: Optional[int] = None,
    style: PlotStyle = STYLE,
) -> None:
    """Plot cumulative regret curves with optional confidence intervals.

    Parameters
    ----------
    results : dict
        ``{agent_name: {metric: value, ...}}``.
    title : str
        Plot title.
    save_path : str, optional
        Path to save the figure.
    show : bool
        Whether to display the plot.
    confidence : float
        Confidence level for intervals.
    smooth_window : int, optional
        Window size for smoothing.
    style : PlotStyle
        Style configuration.
    """
    if not HAS_MPL:
        print("[vis] matplotlib not available, skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    for idx, (name, data) in enumerate(results.items()):
        regret_data = data.get("regret", {})
        per_step = regret_data.get("per_step_regret")

        if per_step is None:
            continue

        per_step = np.array(per_step)
        cum_regret = np.cumsum(per_step)
        x = np.arange(1, len(cum_regret) + 1)

        # Smooth if requested
        if smooth_window is not None and smooth_window > 1:
            kernel = np.ones(smooth_window) / smooth_window
            cum_regret = np.convolve(cum_regret, kernel, mode="same")

        color = style.color_cycle[idx % len(style.color_cycle)]
        ax.plot(x, cum_regret, label=name, color=color, linewidth=style.line_width)

    ax.set_xlabel("Round", fontsize=style.label_fontsize)
    ax.set_ylabel("Cumulative Regret", fontsize=style.label_fontsize)
    ax.set_title(title, fontsize=style.title_fontsize)
    ax.legend(loc="upper left", fontsize=style.legend_fontsize)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[vis] Saved -> {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_reward_curves(
    results: Dict[str, Dict[str, Any]],
    window: int = 100,
    title: str = "Cumulative Reward Comparison",
    save_path: Optional[str] = None,
    show: bool = False,
    style: PlotStyle = STYLE,
) -> None:
    """Plot smoothed reward curves."""
    if not HAS_MPL:
        print("[vis] matplotlib not available, skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    for idx, (name, data) in enumerate(results.items()):
        reward_data = data.get("reward", {})
        per_step = reward_data.get("per_step_reward")

        if per_step is None:
            continue

        per_step = np.array(per_step, dtype=float)

        # Moving average with safe window for short runs.
        effective_window = min(window, len(per_step))
        if effective_window <= 0:
            continue
        kernel = np.ones(effective_window) / effective_window
        smoothed = np.convolve(per_step, kernel, mode="valid")
        x = np.arange(effective_window, len(per_step) + 1)

        color = style.color_cycle[idx % len(style.color_cycle)]
        ax.plot(x, smoothed, label=name, color=color, linewidth=style.line_width)

    ax.set_xlabel("Round", fontsize=style.label_fontsize)
    ax.set_ylabel(f"Moving Average Reward (window={window})", fontsize=style.label_fontsize)
    ax.set_title(title, fontsize=style.title_fontsize)
    ax.legend(loc="lower right", fontsize=style.legend_fontsize)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[vis] Saved -> {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_cluster_accuracy(
    results: Dict[str, Dict[str, Any]],
    title: str = "Cluster Accuracy Over Time",
    save_path: Optional[str] = None,
    show: bool = False,
    style: PlotStyle = STYLE,
) -> None:
    """Plot cluster accuracy curves for clustering agents."""
    if not HAS_MPL:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    for idx, (name, data) in enumerate(results.items()):
        ca_data = data.get("cluster_accuracy", {})
        history = ca_data.get("history")
        if not history:
            continue
        steps = [h[0] for h in history]
        accs = [h[1] for h in history]
        color = style.color_cycle[idx % len(style.color_cycle)]
        ax.plot(steps, accs, label=name, marker="o", markersize=2, color=color)

    ax.set_xlabel("Round", fontsize=style.label_fontsize)
    ax.set_ylabel("Cluster Accuracy", fontsize=style.label_fontsize)
    ax.set_title(title, fontsize=style.title_fontsize)
    ax.legend(fontsize=style.legend_fontsize)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_regret_comparison_bar(
    results: Dict[str, Dict[str, Any]],
    title: str = "Total Regret Comparison",
    save_path: Optional[str] = None,
    show: bool = False,
    style: PlotStyle = STYLE,
) -> None:
    """Plot bar chart comparing total regret with error bars."""
    if not HAS_MPL:
        print("[vis] matplotlib not available, skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    names = []
    means = []
    stds = []

    for name, data in results.items():
        regret_data = data.get("regret", {})
        mean_regret = regret_data.get("cumulative_regret")
        if mean_regret is not None:
            std_regret = regret_data.get("cumulative_regret_std", 0.0)
            names.append(name)
            means.append(mean_regret)
            stds.append(std_regret)

    if not means:
        print("[vis] No regret data available.")
        return

    x_pos = np.arange(len(names))
    colors = [style.color_cycle[i % len(style.color_cycle)] for i in range(len(names))]

    ax.bar(x_pos, means, yerr=stds, capsize=5, color=colors, alpha=0.8)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylabel("Cumulative Regret", fontsize=style.label_fontsize)
    ax.set_title(title, fontsize=style.title_fontsize)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[vis] Saved -> {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_multiple_metrics(
    results: Dict[str, Dict[str, Any]],
    metrics: List[str] = None,
    title: str = "Multiple Metrics Comparison",
    save_path: Optional[str] = None,
    show: bool = False,
    style: PlotStyle = STYLE,
) -> None:
    """Plot multiple metrics in subplots."""
    if not HAS_MPL:
        print("[vis] matplotlib not available, skipping plot.")
        return

    if metrics is None:
        metrics = ["regret", "reward"]

    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(6 * n_metrics, 5))

    if n_metrics == 1:
        axes = [axes]

    for ax_idx, metric in enumerate(metrics):
        ax = axes[ax_idx]

        for idx, (name, data) in enumerate(results.items()):
            metric_data = data.get(metric, {})
            per_step = metric_data.get(f"per_step_{metric}")

            if per_step is None:
                continue

            per_step = np.array(per_step)

            if metric in ("regret", "reward"):
                values = np.cumsum(per_step)
            else:
                values = per_step

            x = np.arange(1, len(values) + 1)
            color = style.color_cycle[idx % len(style.color_cycle)]
            ax.plot(x, values, label=name, color=color, linewidth=style.line_width)

        ax.set_xlabel("Round", fontsize=style.label_fontsize)
        ax.set_ylabel(f"Cumulative {metric.capitalize()}", fontsize=style.label_fontsize)
        ax.set_title(f"{metric.capitalize()} over Time", fontsize=style.title_fontsize)
        ax.legend(loc="upper left", fontsize=style.legend_fontsize)
        ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=style.title_fontsize + 2)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[vis] Saved -> {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_heatmap(
    data: np.ndarray,
    x_labels: List[str],
    y_labels: List[str],
    title: str = "Heatmap",
    save_path: Optional[str] = None,
    show: bool = False,
    cmap: str = "viridis",
    style: PlotStyle = STYLE,
) -> None:
    """Plot a heatmap (e.g., for ablation studies)."""
    if not HAS_MPL:
        print("[vis] matplotlib not available, skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(data, cmap=cmap, aspect="auto")

    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_xticklabels(x_labels)
    ax.set_yticklabels(y_labels)

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add text annotations
    for i in range(len(y_labels)):
        for j in range(len(x_labels)):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", color="w")

    ax.set_title(title, fontsize=style.title_fontsize)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[vis] Saved -> {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_radar_chart(
    metrics_dict: Dict[str, Dict[str, float]],
    metric_names: List[str],
    title: str = "Agent Performance Radar",
    save_path: Optional[str] = None,
    show: bool = False,
    style: PlotStyle = STYLE,
) -> None:
    """Plot radar chart for comparing multiple metrics across agents."""
    if not HAS_MPL:
        print("[vis] matplotlib not available, skipping plot.")
        return

    num_vars = len(metric_names)

    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for idx, (name, metrics) in enumerate(metrics_dict.items()):
        values = [metrics.get(m, 0.0) for m in metric_names]
        values += values[:1]

        color = style.color_cycle[idx % len(style.color_cycle)]
        ax.plot(angles, values, label=name, color=color, linewidth=style.line_width)
        ax.fill(angles, values, alpha=style.alpha, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_names, fontsize=style.label_fontsize)
    ax.set_title(title, fontsize=style.title_fontsize, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.0), fontsize=style.legend_fontsize)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[vis] Saved -> {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# =============================================================================
# Summary tables
# =============================================================================


def summary_table(results: Dict[str, Dict[str, Any]]) -> str:
    """Format a concise comparison table as a string.

    Parameters
    ----------
    results : dict
        ``{agent_name: evaluator_output_dict}``

    Returns
    -------
    str
        Markdown-style table.
    """
    lines = []
    header = f"{'Agent':<20} {'Cum.Regret':>12} {'Cum.Reward':>12} {'Time(s)':>10}"
    lines.append(header)
    lines.append("-" * len(header))

    for name, data in results.items():
        reg = data.get("regret", {}).get("cumulative_regret", float("nan"))
        rew = data.get("reward", {}).get("cumulative_reward", float("nan"))
        t = data.get("time", {}).get("total_seconds", float("nan"))
        lines.append(f"{name:<20} {reg:>12.1f} {rew:>12.1f} {t:>10.2f}")

    return "\n".join(lines)


def generate_summary_table(
    results: Dict[str, Dict[str, Any]],
    metrics: List[str] = None,
    sort_by: str = "cumulative_regret",
    ascending: bool = True,
) -> str:
    """Generate a formatted summary table.

    Parameters
    ----------
    results : dict
        Results dictionary.
    metrics : list of str, optional
        Metrics to include.
    sort_by : str
        Metric to sort by.
    ascending : bool
        Sort order.

    Returns
    -------
    str
        Formatted table as string.
    """
    if metrics is None:
        metrics = ["cumulative_regret", "cumulative_reward", "avg_reward"]

    # Extract data
    rows = []
    for name, data in results.items():
        row = {"Agent": name}

        for metric in metrics:
            value = None
            # Try different key formats
            for prefix in ["", "per_step_"]:
                for suffix in ["", "_mean"]:
                    key = f"{prefix}{metric}{suffix}"
                    if key in data:
                        value = data.get(key)
                        break
                if value is not None:
                    break

            # Also check nested structure
            if value is None:
                for subkey in ["regret", "reward"]:
                    if subkey in data and metric in data[subkey]:
                        value = data[subkey].get(metric)
                        break

            # Also check flattened summary keys from ExperimentResult.get_summary().
            if value is None:
                for prefix in ["regret", "reward", "time"]:
                    flat_key = f"{prefix}_{metric}_mean"
                    if flat_key in data:
                        value = data.get(flat_key)
                        break

            if value is not None:
                row[metric] = value

        rows.append(row)

    # Sort
    if sort_by in rows[0] if rows else False:
        rows = sorted(rows, key=lambda x: x.get(sort_by, float("inf")), reverse=not ascending)

    # Format
    if not rows:
        return "No results to display."

    # Determine column widths
    col_widths = {}
    for row in rows:
        for col, val in row.items():
            col_widths[col] = max(col_widths.get(col, len(col)), len(str(val)) + 2)

    # Header
    header = " | ".join(col.ljust(col_widths[col]) for col in rows[0].keys())
    separator = "-|-".join("-" * col_widths[col] for col in rows[0].keys())

    # Rows
    lines = [header, separator]
    for row in rows:
        line = " | ".join(str(row.get(col, "")).ljust(col_widths[col]) for col in rows[0].keys())
        lines.append(line)

    return "\n".join(lines)


def generate_latex_table(
    results: Dict[str, Dict[str, Any]],
    metrics: List[str] = None,
    sort_by: str = "cumulative_regret",
    caption: str = "Experiment Results",
    label: str = "tab:results",
) -> str:
    """Generate a LaTeX table.

    Parameters
    ----------
    results : dict
        Results dictionary.
    metrics : list of str, optional
        Metrics to include.
    sort_by : str
        Metric to sort by.
    caption : str
        Table caption.
    label : str
        Table label.

    Returns
    -------
    str
        LaTeX table string.
    """
    if metrics is None:
        metrics = ["cumulative_regret", "cumulative_reward"]

    # Extract and sort data
    rows = []
    for name, data in results.items():
        row = {"Agent": name.replace("_", "\\_")}
        for metric in metrics:
            value = None
            for subkey in ["regret", "reward"]:
                if subkey in data and metric in data[subkey]:
                    value = data[subkey].get(metric)
                    break
            if value is not None:
                row[metric] = f"{value:.2f}"
        rows.append(row)

    if sort_by in metrics:
        rows = sorted(rows, key=lambda x: float(x.get(sort_by, "inf")), reverse=False)

    # Generate LaTeX
    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{|" + "l|" + "r|" * len(metrics) + "}",
        "\\hline",
        "Agent & " + " & ".join(m.replace("_", "\\_") for m in metrics) + " \\\\",
        "\\hline",
    ]

    for row in rows:
        values = " & ".join(row.get(m, "-") for m in metrics)
        lines.append(f"{row['Agent']} & {values} \\\\")

    lines.extend(
        [
            "\\hline",
            "\\end{tabular}",
            "\\end{table}",
        ]
    )

    return "\n".join(lines)


# =============================================================================
# Save utilities
# =============================================================================


def save_results(
    results: Dict[str, Any],
    save_path: Union[str, Path],
    include_plots: bool = True,
) -> None:
    """Save results to JSON and optionally generate plots.

    Parameters
    ----------
    results : dict
        Results dictionary.
    save_path : str or Path
        Path to save results.
    include_plots : bool
        Whether to generate plots.
    """
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    # Save JSON
    json_path = save_path / "results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"[save] Results -> {json_path}")

    # Generate plots
    if include_plots:
        plot_regret_curves(results, save_path=str(save_path / "regret_curves.png"))
        plot_reward_curves(results, save_path=str(save_path / "reward_curves.png"))
        plot_regret_comparison_bar(results, save_path=str(save_path / "regret_bar.png"))


# =============================================================================
# Backward-compatible aliases
# =============================================================================

# Backward-compatible aliases for code that used the old "_enhanced" names
plot_regret_curves_enhanced = plot_regret_curves
plot_reward_curves_enhanced = plot_reward_curves
