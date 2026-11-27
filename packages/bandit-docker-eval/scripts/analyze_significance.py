#!/usr/bin/env python3
"""
Post-hoc significance analysis for a benchmark report.

The evaluation arena stays frozen and emits raw per-seed metrics; this
*post-processing* script consumes ``benchmark_report.json`` and runs all-pairs
significance tests across agents — paired Wilcoxon signed-rank (agents share the
seed sequence) with Bonferroni correction and Cliff's delta effect size.

It reads the additive ``results[agent]["_samples"]`` field (per-seed scalars).

Usage
-----
    python scripts/analyze_significance.py results/benchmark_report.json
    python scripts/analyze_significance.py report.json --metric cumulative_reward --higher-better
    python scripts/analyze_significance.py report.json --out significance.json

Requires scipy (post-processing only; not part of the frozen image).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from typing import Any, Dict, List, Sequence

import numpy as np

try:
    from scipy import stats as _stats
except Exception:  # pragma: no cover
    _stats = None


def _cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return 0.0
    gt = int(np.sum(a[:, None] > b[None, :]))
    lt = int(np.sum(a[:, None] < b[None, :]))
    return (gt - lt) / (na * nb)


def _paired_sign_test_pvalue(diffs: np.ndarray) -> float:
    """Exact two-sided sign-test p-value for paired differences."""
    nonzero = diffs[~np.isclose(diffs, 0.0)]
    n = len(nonzero)
    if n == 0:
        return 1.0
    n_pos = int(np.sum(nonzero > 0))
    tail = min(n_pos, n - n_pos)
    p = 2.0 * sum(math.comb(n, k) for k in range(tail + 1)) / (2**n)
    return min(1.0, float(p))


def pairwise_significance(
    samples_by_agent: Dict[str, Sequence[float]],
    lower_is_better: bool = True,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    agents = [a for a, v in samples_by_agent.items() if len(list(v)) > 0]
    arrays = {a: np.asarray(list(samples_by_agent[a]), dtype=float) for a in agents}
    ranking = sorted(
        agents,
        key=lambda a: (np.median(arrays[a]) if lower_is_better else -np.median(arrays[a])),
    )
    pairs_idx = list(itertools.combinations(agents, 2))
    n_comp = len(pairs_idx)
    alpha_corr = alpha / n_comp if n_comp else alpha

    pairs: List[Dict[str, Any]] = []
    for a, b in pairs_idx:
        xa, xb = arrays[a], arrays[b]
        p = float("nan")
        pair_test = None
        try:
            if _stats is not None and len(xa) == len(xb) and len(xa) >= 2:
                pair_test = "wilcoxon"
                p = 1.0 if np.allclose(xa - xb, 0.0) else float(
                    _stats.wilcoxon(xa, xb, alternative="two-sided").pvalue
                )
            elif _stats is not None and len(xa) >= 2 and len(xb) >= 2:
                pair_test = "mannwhitneyu"
                p = float(_stats.mannwhitneyu(xa, xb, alternative="two-sided").pvalue)
            elif len(xa) == len(xb) and len(xa) >= 2:
                pair_test = "paired_sign_test"
                p = _paired_sign_test_pvalue(xa - xb)
        except Exception:
            p = float("nan")
        med_a, med_b = float(np.median(xa)), float(np.median(xb))
        if lower_is_better:
            better = a if med_a < med_b else (b if med_b < med_a else "tie")
        else:
            better = a if med_a > med_b else (b if med_b > med_a else "tie")
        p_corr = min(1.0, p * n_comp) if np.isfinite(p) else p
        # pair_test is None when no eligible test could be run for this specific
        # pair (e.g. unequal, unpaired sample counts without scipy) — the pair is
        # reported with a NaN p_value rather than silently inheriting the
        # top-level `test` label, so downstream consumers can't mistake it for a
        # completed comparison.
        pairs.append({
            "a": a, "b": b, "better": better, "p_value": p, "p_corrected": p_corr,
            "significant": bool(np.isfinite(p_corr) and p_corr < alpha),
            "cliffs_delta": _cliffs_delta(xa, xb),
            "test": pair_test,
        })
    test_name = "wilcoxon/mannwhitneyu" if _stats is not None else "paired_sign_test"
    out = {
        "available": True, "test": test_name, "correction": "bonferroni",
        "alpha": alpha, "alpha_corrected": alpha_corr, "n_comparisons": n_comp,
        "ranking": ranking, "pairs": pairs,
    }
    if _stats is None:
        out["note"] = "scipy unavailable; used exact paired sign-test fallback where samples are paired"
        if any(d["test"] is None for d in pairs):
            out["note"] += "; some pairs have unequal, unpaired sample counts and report no test (p_value: NaN)"
    return out


def format_table(sig: Dict[str, Any]) -> str:
    if not sig.get("available"):
        return sig.get("note", "unavailable")
    lines = [
        f"Significance: {sig['test']} + {sig['correction']} "
        f"(alpha={sig['alpha']}, corrected {sig['alpha_corrected']:.4g}, "
        f"{sig['n_comparisons']} comparisons)",
        f"Ranking (best->worst by median): {' > '.join(sig['ranking'])}",
        "-" * 72,
        f"{'A':<14s} {'B':<14s} {'better':<10s} {'p':>9s} {'p_corr':>9s} {'sig':>4s} {'delta':>7s}",
        "-" * 72,
    ]
    for d in sorted(sig["pairs"], key=lambda d: (not d["significant"], d["p_corrected"])):
        pv = f"{d['p_value']:.3g}" if np.isfinite(d["p_value"]) else "n/a"
        pc = f"{d['p_corrected']:.3g}" if np.isfinite(d["p_corrected"]) else "n/a"
        lines.append(f"{d['a']:<14s} {d['b']:<14s} {d['better']:<10s} {pv:>9s} {pc:>9s} "
                     f"{'*' if d['significant'] else '':>4s} {d['cliffs_delta']:>7.3f}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Post-hoc significance analysis of a benchmark report.")
    ap.add_argument("report", help="Path to benchmark_report.json")
    ap.add_argument("--metric", default="cumulative_regret",
                    help="Scalar metric in results[agent]['_samples'] (default: cumulative_regret)")
    ap.add_argument("--higher-better", action="store_true",
                    help="Treat higher values as better (e.g. for cumulative_reward)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    with open(args.report, "r", encoding="utf-8") as f:
        report = json.load(f)

    results = report.get("results", {})
    samples = {}
    for agent, res in results.items():
        s = res.get("_samples", {}).get(args.metric)
        if s:
            samples[agent] = s

    if len(samples) < 2:
        print(f"[error] Need >=2 agents with per-seed '_samples[{args.metric}]'. "
              f"Re-run the benchmark with the updated runtime that emits '_samples'.",
              file=sys.stderr)
        return 1

    lower_is_better = not args.higher_better and "regret" in args.metric.lower()
    if args.higher_better:
        lower_is_better = False
    sig = pairwise_significance(samples, lower_is_better=lower_is_better, alpha=args.alpha)
    sig["metric"] = args.metric

    n_seeds = min(len(v) for v in samples.values())
    print(format_table(sig))
    if n_seeds < 6:
        print(f"[note] only {n_seeds} seeds/agent — significance power is limited "
              f"(recommend >=20).")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(sig, f, indent=2, ensure_ascii=False)
        print(f"[save] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
