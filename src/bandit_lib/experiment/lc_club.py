"""Run LC-CLUB's own protocols in a separate Python environment.

Use the original drivers for the paper's centers, menu streams, seed splits,
Numba kernels, grouped execution, resume checks and table layout.
"""

import shlex
import subprocess
from pathlib import Path

_CAMPAIGNS = ("main", "perturbed", "pllm")
_POOLS = {"pairwise": "pairwise_pools", "phase": "phase_schedule"}
_SENSITIVITY = ("perturbed_theory", "certification_constant", "gap_input", "heterogeneity")
STAGES = ("reference", "compass", *_CAMPAIGNS, *_POOLS, *_SENSITIVITY, "theorem_regime")
_METHODS = "UniCLUB-R,LC-CLUB-U,CLUB,SCLUB,LC-CLUB-L,Phase-LC-CLUB-L,LC-CLUB-L-PW"


def _commands(stage, out, jobs, full):
    workers = ["--workers", str(jobs)]
    tables, runs = out / "tables", out / "runs"
    yield ["verify.py"]
    if stage == "reference":
        yield ["analysis/render_all.py", "--reference", "--out", out]
    elif stage == "compass":
        search = ["-m", "extensions.compass_search.search"]
        options = (
            workers
            if full
            else workers
            + [
                "--users",
                "20",
                "--rounds",
                "20000",
                "--transfer-users",
                "40",
                "--transfer-rounds",
                "20000",
                "--max-iterations",
                "2",
                "--seeds",
                "1",
            ]
        )
        for arrival in ("zipf_1", "zipf_0"):
            yield [*search, "run", runs, "--arrival", arrival, "--methods", _METHODS, *options]
        for split in ("test", "transfer"):
            yield [*search, split, runs, *options]
        yield ["-m", "extensions.compass_search.render", runs, tables]
        if full:
            yield ["-m", "extensions.compass_search.phase_path", runs / "transfer", tables]
    elif stage in _CAMPAIGNS:
        if not full:
            yield ["run.py", "--config", "configs/unit_sphere_sine.json", "--out", runs, "--smoke"]
            yield ["reproduce.py", "--runs", runs, "--out", out / "report"]
            return
        tasks = f"campaigns/tasks/{stage}.json"
        plan, evidence = out / "plan.json", out / "evidence"
        yield ["campaigns/run_group.py", "--tasks", tasks, "--plan", "--out", plan]
        yield [
            "campaigns/run_queue.py",
            "--plan",
            plan,
            "--tasks",
            tasks,
            "--results",
            runs,
            *workers,
        ]
        collector = "collect_main" if stage == "main" else "collect_groups"
        yield [
            f"analysis/{collector}.py",
            "--tasks",
            tasks,
            "--results",
            runs,
            "--out",
            evidence / stage,
        ]
        yield ["analysis/render_all.py", "--evidence", evidence, "--out", out]
        # The base campaigns omit the two extension rows. Only the target policy
        # goes into each main extension directory, as required by extension_rows.
        if stage in ("main", "pllm"):
            for label, module in _POOLS.items():
                cases = out / "cases" / label
                extra = out / "extensions" / label
                yield ["-m", f"extensions.{module}.cases", cases]
                yield ["-m", "extensions.core.run", cases / f"{stage}.json", extra, *workers]
                if stage == "pllm":
                    yield ["-m", f"extensions.{module}.render", extra, "--out", tables]
            if stage == "main":
                yield [
                    "analysis/render_arxiv_campaign.py",
                    "--evidence",
                    evidence / stage,
                    "--extensions",
                    out / "extensions",
                    "--tables",
                    tables,
                    "--figures",
                    out / "figures",
                ]
    elif stage in _POOLS:
        module = f"extensions.{_POOLS[stage]}"
        cases = out / "cases"
        extra = ["--reference"] if stage == "pairwise" else []
        yield ["-m", module + ".cases", cases, *extra]
        size = [] if full else ["--users", "40", "--rounds", "200000"]
        yield ["-m", "extensions.core.run", cases / "main.json", runs / "main", *size, *workers]
        yield ["-m", module + ".render", runs / "main", "--out", tables]
    elif stage == "theorem_regime":
        module = "extensions.theorem_regime.regime"
        size = [] if full else ["--rounds", "400000", "--block", "10000"]
        yield ["-m", module, "cases", out / "cases.json"]
        yield ["-m", module, "run", out / "cases.json", runs, *size, *workers]
        yield ["-m", "extensions.theorem_regime.render", runs, tables]
    elif stage in _SENSITIVITY:
        size = [] if full else ["--users", "40", "--rounds", "50000"]
        yield ["-m", f"extensions.{stage}.cases", out / "cases.json"]
        yield ["-m", "extensions.core.run", out / "cases.json", runs, *size, *workers]
        yield ["-m", f"extensions.{stage}.render", runs, tables]


def reproduce_lc_club(
    paper_dir,
    *,
    stage="reference",
    output="results/lc_club_paper",
    jobs=1,
    full=False,
    python=None,
    dry_run=False,
):
    """Run a stage from a trusted LC-CLUB checkout. Only full=True starts paper-scale runs."""
    root = Path(paper_dir).expanduser().resolve()
    if stage not in STAGES or jobs < 1:
        raise ValueError("Choose a supported LC-CLUB stage and a positive worker count")
    if stage in ("perturbed", "pllm") and not full:
        raise ValueError(f"{stage} requires --full. Use --dry-run to inspect the commands.")
    if stage == "reference" and full:
        raise ValueError(
            "reference renders archived results. Select a simulation stage for --full."
        )
    for filename in (
        "verify.py",
        "lcclub/policies.py",
        "requirements.txt",
        "extensions/core/cases.py",
    ):
        if not (root / filename).is_file():
            raise ValueError(
                f"Missing {filename} in {root}. Pass --paper-dir with the LC-CLUB repository."
            )
    if stage == "pllm" and not dry_run and not (root / "data/pllm_catalog.npz").is_file():
        raise ValueError(
            "Prepare data/pllm_catalog.npz following the paper repository's data/README.md"
        )
    out = Path(output).expanduser().resolve()
    out = out / "reference" if stage == "reference" else out / ("full" if full else "quick") / stage
    prefix = (
        [str(Path(python).expanduser().absolute())]
        if python
        else [
            "uv",
            "run",
            "--isolated",
            "--no-project",
            "--python",
            "3.12",
            "--with-requirements",
            "requirements.txt",
            "python",
        ]
    )
    if not dry_run:
        out.mkdir(parents=True, exist_ok=True)
    for cmd in _commands(stage, out, jobs, full):
        argv = [*prefix, *map(str, cmd)]
        print(shlex.join(argv), flush=True)
        if not dry_run:
            subprocess.run(argv, cwd=root, check=True)
    return out
