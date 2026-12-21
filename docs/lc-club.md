# Reproduce LC-CLUB

[Paper](https://openreview.net/forum?id=OTn4LX7KlD) · [Paper code](https://github.com/zeyuzhangzyz/LC-CLUB) · [Example campaign](../configs/lc_club.yaml)

Run the commands from the bandit-lib repository. The library example and the paper experiments use different environments and random streams.

## Rebuild the paper figures and tables

Point `--paper-dir` at a trusted local copy of the [LC-CLUB repository](https://github.com/zeyuzhangzyz/LC-CLUB), either a checkout or an unpacked source archive. The command runs that copy's scripts. It uses [uv](https://docs.astral.sh/uv/concepts/projects/run/) to isolate the paper's Python 3.12 dependencies. For an existing paper environment, pass `--python /path/to/venv/bin/python`.

```bash
uv run bandit-lib reproduce lc-club --paper-dir ../LC-CLUB
```

The default `reference` stage reads archived measurements. Find Figures 1 and 3–7 and Tables 2–18 and 26 under `results/lc_club_paper/reference/{figures,tables}`. This stage runs no simulations.

## Run new experiments

Start with the short checks. The `compass` check runs search, test and transfer with reduced horizons and one seed per split.

```bash
uv run bandit-lib reproduce lc-club --paper-dir ../LC-CLUB --stage main
uv run bandit-lib reproduce lc-club --paper-dir ../LC-CLUB --stage compass --jobs 4
```

Use `--full` for the original budgets. Inspect the commands first with `--dry-run`. Full simulations can take hundreds of CPU hours.

```bash
uv run bandit-lib reproduce lc-club --paper-dir ../LC-CLUB --stage main --full --jobs 8 --dry-run
uv run bandit-lib reproduce lc-club --paper-dir ../LC-CLUB --stage compass --full --jobs 8 --dry-run
```

| Stage | Full protocol |
|---|---|
| `main` | 525 tasks over 15 settings, plus pairwise and phase rows for Tables 2–3 |
| `pairwise`, `phase` | Individual extension runs. The pairwise stage includes LC-CLUB-L on the same streams. |
| `compass` | Tables 4, 5 and 26, including independent pairwise tuning |
| `perturbed`, `pllm` | Full runs only. For PersonalLLM first build the catalog using the paper's `data/README.md`. Table 25 extension rows are written separately. |
| `perturbed_theory`, `theorem_regime`, `certification_constant`, `gap_input`, `heterogeneity` | Tables 20–24, respectively |

New measurements go under `results/lc_club_paper/{quick,full}/<stage>/`. Use `--output` for a different root. The short main check needs a fresh destination. The full campaigns use the paper's grouped runner and resume checks.

For Table 4 the paper searches on seeds 110–112, then evaluates the best of up to ten configurations on seeds 210–214. Transfer uses the frozen Zipf selections at 1,000 users and 100M rounds on seeds 310–314. The pairwise row inherits LC-CLUB-L's coefficient. The independent pairwise search is reported separately.

## Tune library agents on your own campaign

These commands need only bandit-lib. The [example](../configs/lc_club.yaml) uses 20 users and 20,000 rounds with sequential feedback.

```bash
uv run bandit-lib tune configs/lc_club.yaml --method compass --budget 10 \
    --validation-seeds 110-112 --test-seeds 210-214 --jobs 3
uv run bandit-lib report results/lc_club/compass/test --baseline linucb_ind
```

Use `compass.parameters` to list positive floating-point parameters for each agent. The starting values come from the agent configuration or its defaults. Use `compass.reuse` to share a selection. Agents omitted from both mappings keep their configured values.

The search tries multiplying and dividing one coordinate at a time by 2, then narrows the factor to √2 and 2^(1/4) when no neighbor improves mean validation regret. It counts the starting point and each distinct candidate once, stopping at the budget, convergence or ten iterations. Validation and test seeds must be disjoint. Run one setting at a time and use a fresh output root when the protocol changes.

The campaign's `compass/` directory contains the protocol, per-seed validation scores and chosen parameters in `selection.json`, a runnable `selected.json`, and held-out records in `test/`. The ordinary `run` command leaves the parameters fixed.
