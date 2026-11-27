# frontend/

The zero-dependency viewer for JSON reports produced by `bandit-eval benchmark`
is now part of the monorepo's unified site:

[`../../../docs/web/benchmark.html`](../../../docs/web/benchmark.html)

## Use it

Open `docs/web/benchmark.html` in a browser, or launch the full site with
`python scripts/run_web_dashboard.py` and visit `/benchmark.html`. Drop a
`benchmark_report.json` onto the page; everything runs client-side and your data
never leaves the browser.

It stays decoupled from the arena (reads the JSON, renders it — no Python
dependency), per `../CONTRACTS.md`.

## What it shows

- **Header** — dataset, agents, seeds (`n_runs`), steps, mode, contract version.
- **Summary** — per-agent cumulative regret / reward (mean ± std), final ARI /
  F1, runtime; sorted by regret with the best agent flagged.
- **Curves** — cumulative regret and reward over time with ±1 std bands.
- **Cluster recovery** — final ARI / F1 / accuracy (permutation-invariant;
  1.0 = perfect recovery, ≈0 = chance).
- **Rankings** — per-perspective ordering straight from the report.
- **Significance** — all-pairs comparison with Bonferroni correction and
  Cliff's delta. Computed in-browser from the report's per-seed
  `results[agent]["_samples"]` (paired Wilcoxon, **normal approximation**).
  For exact p-values, run `scripts/analyze_significance.py` and also drop the
  resulting `significance.json` — the viewer then renders those instead.

## Notes

- Tolerant of missing keys: panels with no data are simply omitted, so it works
  with both minimal (`reward`/`regret` only) and full multi-perspective reports.
- The in-browser significance is a convenience approximation; the authoritative
  test is the Python script (exact paired Wilcoxon via SciPy).
