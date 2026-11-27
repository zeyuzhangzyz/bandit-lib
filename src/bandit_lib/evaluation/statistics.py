"""
Statistical rigor utilities for cross-seed analysis.

Complements ``visualization.compute_statistics`` (single pairwise test) with
the pieces a publication-grade comparison needs:

- :func:`robust_summary` — mean / std / sem / median / IQR / 95% bootstrap CI
  for a set of repeated-seed scalar results (median±std mirrors the reporting
  style used by Shuai Li's clustering-bandit benchmarks).
- :func:`pairwise_significance` — all-pairs significance testing across agents
  (Wilcoxon signed-rank paired test by default) with Bonferroni multiple-
  comparison correction and Cliff's delta effect size.
- :func:`adjusted_rand_index` / :func:`pairwise_f1` — cluster-recovery quality
  metrics (permutation-invariant), for evaluating clustering bandits.

All functions degrade gracefully when SciPy is unavailable.
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy import stats as _stats  # type: ignore

    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _stats = None
    _HAS_SCIPY = False


# ---------------------------------------------------------------------------
# Robust summary
# ---------------------------------------------------------------------------

def robust_summary(
    values: Sequence[float],
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: Optional[int] = 0,
) -> Dict[str, float]:
    """Mean / std / sem / median / IQR / bootstrap CI for repeated-seed values."""
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        nan = float("nan")
        return {"mean": nan, "std": nan, "sem": nan, "median": nan,
                "iqr": nan, "ci_low": nan, "ci_high": nan, "n": 0}

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = std / np.sqrt(n) if n > 1 else 0.0
    median = float(np.median(arr))
    q75, q25 = np.percentile(arr, [75, 25])

    if n > 1:
        rng = np.random.default_rng(seed)
        boot = np.array([np.median(rng.choice(arr, size=n, replace=True))
                         for _ in range(n_boot)])
        alpha = (1.0 - ci) / 2.0
        ci_low = float(np.percentile(boot, 100 * alpha))
        ci_high = float(np.percentile(boot, 100 * (1 - alpha)))
    else:
        ci_low = ci_high = median

    return {"mean": mean, "std": std, "sem": sem, "median": median,
            "iqr": float(q75 - q25), "ci_low": ci_low, "ci_high": ci_high,
            "n": int(n)}


# ---------------------------------------------------------------------------
# Cluster-recovery quality (ARI / pairwise-F1)
# ---------------------------------------------------------------------------

def _contingency_counts(true_labels: np.ndarray, pred_labels: np.ndarray
                        ) -> Tuple[int, int, int, int]:
    """Pair-counting (TP, FP, FN, TN) via an O(N) contingency table."""
    true_labels = np.asarray(true_labels)
    pred_labels = np.asarray(pred_labels)
    n = len(true_labels)
    total_pairs = n * (n - 1) // 2

    _, t_idx = np.unique(true_labels, return_inverse=True)
    _, p_idx = np.unique(pred_labels, return_inverse=True)
    cont = np.zeros((t_idx.max() + 1, p_idx.max() + 1), dtype=np.int64)
    np.add.at(cont, (t_idx, p_idx), 1)

    def comb2(x):
        return x * (x - 1) // 2

    tp = int(np.sum(comb2(cont)))
    sum_true = int(np.sum(comb2(cont.sum(axis=1))))
    sum_pred = int(np.sum(comb2(cont.sum(axis=0))))
    fp = sum_pred - tp
    fn = sum_true - tp
    tn = total_pairs - tp - fp - fn
    return tp, fp, fn, tn


def adjusted_rand_index(true_labels: np.ndarray, pred_labels: np.ndarray) -> float:
    """Adjusted Rand Index (equivalent to ``sklearn.adjusted_rand_score``)."""
    tp, fp, fn, tn = _contingency_counts(true_labels, pred_labels)
    n_pairs = tp + fp + fn + tn
    if n_pairs == 0:
        return 1.0
    sum_true = tp + fn
    sum_pred = tp + fp
    expected = (sum_true * sum_pred) / n_pairs
    max_index = 0.5 * (sum_true + sum_pred)
    denom = max_index - expected
    if denom == 0:
        return 1.0
    return float((tp - expected) / denom)


def pairwise_f1(true_labels: np.ndarray, pred_labels: np.ndarray) -> Dict[str, float]:
    """Pair-counting precision / recall / F1 for a clustering."""
    tp, fp, fn, _ = _contingency_counts(true_labels, pred_labels)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


# ---------------------------------------------------------------------------
# All-pairs significance testing
# ---------------------------------------------------------------------------

def _cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return 0.0
    gt = int(np.sum(a[:, None] > b[None, :]))
    lt = int(np.sum(a[:, None] < b[None, :]))
    return (gt - lt) / (na * nb)


def pairwise_significance(
    samples_by_agent: Dict[str, Sequence[float]],
    lower_is_better: bool = True,
    test: str = "wilcoxon",
    correction: str = "bonferroni",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """All-pairs significance test across agents with multiple-comparison correction.

    Parameters
    ----------
    samples_by_agent : {agent: [per-seed metric values]}
        When every agent shares the same seed sequence the values are paired,
        so a paired test (Wilcoxon signed-rank / paired t) is used by default.
    lower_is_better : bool
        ``True`` for regret-like metrics, ``False`` for reward-like ones.
    test : {"wilcoxon", "ttest"}
    correction : {"bonferroni", "none"}
    """
    agents = [a for a, v in samples_by_agent.items() if len(list(v)) > 0]
    arrays = {a: np.asarray(list(samples_by_agent[a]), dtype=float) for a in agents}

    ranking = sorted(
        agents,
        key=lambda a: (np.median(arrays[a]) if lower_is_better else -np.median(arrays[a])),
    )

    pairs_idx = list(itertools.combinations(agents, 2))
    n_comp = len(pairs_idx)
    alpha_corr = alpha / n_comp if (correction == "bonferroni" and n_comp > 0) else alpha

    if not _HAS_SCIPY:
        return {"available": False, "test": test, "correction": correction,
                "alpha": alpha, "alpha_corrected": alpha_corr,
                "n_comparisons": n_comp, "pairs": [], "ranking": ranking,
                "note": "scipy unavailable; significance testing skipped."}

    pairs: List[Dict[str, Any]] = []
    for a, b in pairs_idx:
        xa, xb = arrays[a], arrays[b]
        p_value = float("nan")
        paired = len(xa) == len(xb)
        try:
            if paired and len(xa) >= 2:
                diff = xa - xb
                if np.allclose(diff, 0.0):
                    p_value = 1.0
                elif test == "ttest":
                    p_value = float(_stats.ttest_rel(xa, xb).pvalue)
                else:
                    p_value = float(_stats.wilcoxon(
                        xa, xb, zero_method="wilcox", alternative="two-sided").pvalue)
            elif len(xa) >= 2 and len(xb) >= 2:
                if test == "ttest":
                    p_value = float(_stats.ttest_ind(xa, xb, equal_var=False).pvalue)
                else:
                    p_value = float(_stats.mannwhitneyu(
                        xa, xb, alternative="two-sided").pvalue)
        except Exception:
            p_value = float("nan")

        med_a, med_b = float(np.median(xa)), float(np.median(xb))
        if lower_is_better:
            better = a if med_a < med_b else (b if med_b < med_a else "tie")
        else:
            better = a if med_a > med_b else (b if med_b > med_a else "tie")

        p_corr = (min(1.0, p_value * n_comp)
                  if (correction == "bonferroni" and np.isfinite(p_value)) else p_value)
        pairs.append({
            "a": a, "b": b, "better": better,
            "p_value": p_value, "p_corrected": p_corr,
            "significant": bool(np.isfinite(p_corr) and p_corr < alpha),
            "cliffs_delta": _cliffs_delta(xa, xb),
            "median_diff": med_a - med_b,
        })

    return {"available": True, "test": test, "correction": correction,
            "alpha": alpha, "alpha_corrected": alpha_corr,
            "n_comparisons": n_comp, "pairs": pairs, "ranking": ranking,
            "note": "Paired tests assume agents share the same seed sequence."}


def format_significance_table(sig: Dict[str, Any], max_pairs: int = 50) -> str:
    """Render :func:`pairwise_significance` output as a readable text table."""
    if not sig.get("available", False):
        return sig.get("note", "Significance testing unavailable.")
    lines = [
        f"Significance: {sig['test']}  correction: {sig['correction']}  "
        f"alpha={sig['alpha']} (corrected {sig['alpha_corrected']:.4g}, "
        f"{sig['n_comparisons']} comparisons)",
        f"Ranking (best->worst by median): {' > '.join(sig['ranking'])}",
        "-" * 78,
        f"{'A':<14s} {'B':<14s} {'better':<10s} {'p':>9s} {'p_corr':>9s} "
        f"{'sig':>4s} {'delta':>7s}",
        "-" * 78,
    ]
    ordered = sorted(sig["pairs"], key=lambda d: (not d["significant"],
                                                  d.get("p_corrected", 1.0)))
    for d in ordered[:max_pairs]:
        pv = f"{d['p_value']:.3g}" if np.isfinite(d['p_value']) else "n/a"
        pc = f"{d['p_corrected']:.3g}" if np.isfinite(d['p_corrected']) else "n/a"
        lines.append(f"{d['a']:<14s} {d['b']:<14s} {d['better']:<10s} {pv:>9s} "
                     f"{pc:>9s} {'*' if d['significant'] else '':>4s} "
                     f"{d['cliffs_delta']:>7.3f}")
    if len(ordered) > max_pairs:
        lines.append(f"... {len(ordered) - max_pairs} more pairs omitted")
    return "\n".join(lines)
