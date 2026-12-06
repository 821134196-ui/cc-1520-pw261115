"""Entry point: ``python3 run.py demo`` or ``python3 run.py test``."""

from __future__ import annotations

import sys
import unittest


def main(argv: list[str]) -> int:
    command = argv[1] if len(argv) > 1 else "demo"
    if command == "demo":
        from demo.demo import main as demo_main

        demo_main()
        return 0
    if command == "test":
        suite = unittest.defaultTestLoader.discover("tests")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if result.wasSuccessful() else 1
    print(f"unknown command {command!r}; use 'demo' or 'test'", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
