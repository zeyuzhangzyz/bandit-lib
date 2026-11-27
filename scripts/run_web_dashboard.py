"""
Run the interactive HTML dashboard on a local port.

Usage:
    python scripts/run_web_dashboard.py
    python scripts/run_web_dashboard.py --port 9000 --no-browser
    python scripts/run_web_dashboard.py --storage-root storage
"""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from bandit_lib.evaluation.web_server import run_dashboard_server
except ImportError:
    import sys

    source_root = Path(__file__).resolve().parents[1] / "src"
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    from bandit_lib.evaluation.web_server import run_dashboard_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the interactive bandit dashboard locally.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind.")
    parser.add_argument("--port", type=int, default=8765, help="Port to bind.")
    parser.add_argument("--storage-root", default="storage", help="Unified data storage root.")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser.")
    args = parser.parse_args()

    run_dashboard_server(
        host=args.host,
        port=args.port,
        storage_root=args.storage_root,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
