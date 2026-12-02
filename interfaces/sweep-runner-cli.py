#!/usr/bin/env python
"""Headless entry point. Equivalent to `sweep-runner.py --cli`."""

from __future__ import annotations

import sys

from sweeprunner.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
