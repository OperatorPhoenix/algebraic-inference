#!/usr/bin/env python3
"""Standalone verification showcase for `algebraic-inference` (`import algebraic_inference as ai`)."""
from __future__ import annotations

import json
from algebraic_inference.cli import run_self_check


def main() -> int:
    rep = run_self_check()
    if rep["status"] != "PASS":
        raise RuntimeError(f"algebraic-inference self-check failed: {rep}")
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
