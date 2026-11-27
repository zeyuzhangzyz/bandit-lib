"""
Entry point for ``python -m bandit_lib``.

Delegates to the same CLI as the ``bandit-lib`` console script so that
``python -m bandit_lib`` and ``bandit-lib`` are always equivalent.

Usage examples::

    python -m bandit_lib --help
    python -m bandit_lib list --agents
    python -m bandit_lib compare linucb ucb1 --steps 2000
"""

from bandit_lib.cli import main

if __name__ == "__main__":
    main()
