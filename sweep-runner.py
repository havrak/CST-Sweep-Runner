#!/usr/bin/env python
"""
Default entry point: launch the GUI.

Pass --cli to run headless instead, so a scheduled or scripted sweep does not
need a second entry point:

    python sweep-runner.py                    # GUI
    python sweep-runner.py --cli --spec ...   # headless

The GUI is imported lazily so a headless machine without tkinter still works.
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    if "--cli" in argv:
        argv.remove("--cli")
        from sweeprunner.cli import main as cli_main
        return cli_main(argv)

    try:
        from interfaces.gui import main as gui_main
    except ImportError as exc:
        print(
            f"error: the GUI is unavailable ({exc}).\n"
            f"Run headless instead:  python sweep-runner.py --cli --spec <file>",
            file=sys.stderr,
        )
        return 1

    return gui_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
