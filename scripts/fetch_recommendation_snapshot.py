#!/usr/bin/env python3
"""Download a processed recommendation snapshot by requested user count.

For an intermediate size, the smallest ceiling tier is downloaded and an exact
user-count snapshot is materialized locally with a deterministic sampling seed.
For example, 5,000 users resolve to the 10,000-user artifact.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SOURCE_ROOT = str(_PROJECT_ROOT / "src")
if _SOURCE_ROOT not in sys.path:
    sys.path.insert(0, _SOURCE_ROOT)

from bandit_lib.data.snapshots import fetch_snapshot


def parse_args(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Local path or HTTP(S) manifest URL")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--users", required=True, type=int)
    parser.add_argument("--feedback-type", choices=["continuous", "binary"], default="continuous")
    parser.add_argument("--variant", help="Dataset variant such as ml-32m, All_Beauty, or big")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strategy", choices=["uniform", "activity"], default="uniform")
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    args = parser.parse_args(argv)
    if args.users <= 0:
        parser.error("users must be positive")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    output, source_entry = fetch_snapshot(
        args.manifest,
        dataset=args.dataset,
        requested_users=args.users,
        output_root=args.output,
        feedback_type=args.feedback_type,
        variant=args.variant,
        seed=args.seed,
        strategy=args.strategy,
    )
    result = {
        "output": str(output.resolve()),
        "requested_users": args.users,
        "source_snapshot": source_entry.get("id"),
        "source_users": int(source_entry["n_users"]),
        "sampling_strategy": args.strategy,
        "sampling_seed": args.seed,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
