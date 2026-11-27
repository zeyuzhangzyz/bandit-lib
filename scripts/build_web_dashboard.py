"""
Build a static dashboard snapshot for debugging or export.

Usage:
    python examples/build_web_dashboard.py
    python examples/build_web_dashboard.py --output docs/web/demo-data.js --seed 11
"""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from bandit_lib.data.storage import ProjectDataStore
    from bandit_lib.evaluation.web_dashboard import write_demo_data_js
except ImportError:
    import sys

    repo_parent = Path(__file__).resolve().parents[2]
    if str(repo_parent) not in sys.path:
        sys.path.insert(0, str(repo_parent))
    from bandit_lib.data.storage import ProjectDataStore
    from bandit_lib.evaluation.web_dashboard import write_demo_data_js


def main() -> None:
    store = ProjectDataStore()
    parser = argparse.ArgumentParser(
        description="Build a static data snapshot for the HTML dashboard."
    )
    parser.add_argument(
        "--output",
        default=str(store.dashboard_exports_dir() / "demo-data.js"),
        help="Where to write the browser payload.",
    )
    parser.add_argument(
        "--seed", type=int, default=7, help="Random seed for demo snapshot generation."
    )
    args = parser.parse_args()

    output = write_demo_data_js(args.output, seed=args.seed)
    print(f"Wrote dashboard payload to {output}")
    print("For the interactive localhost dashboard, run: python scripts/run_web_dashboard.py")


if __name__ == "__main__":
    main()
