"""
Headless entry point.

    python -m sweeprunner.cli --spec examples/sweep_example.toml --dry-run
    python -m sweeprunner.cli --spec examples/sweep_example.toml

`--dry-run` parses the spec, prints the run count and the first few
configurations, and exits without touching CST. That is the cheap check that the
ordering and point generation are what you intended before committing to a run
that may take hours.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .runner import default_progress, run_sweep
from .spec import SpecError, copy_spec_to_output, parse_spec


def _print_preview(spec, limit: int = 5) -> None:
    """Show the first few configurations so the ordering is visible."""
    print(f"\n{spec.summary()}")
    print(f"project : {spec.project_path}")
    print(f"output  : {spec.output_dir}")
    print(f"terms   : {'discovered at runtime' if spec.touchstone.discovers_terms else spec.touchstone.terms}")
    print(f"format  : {spec.touchstone.format}, "
          f"ref_ohms: {spec.touchstone.ref_ohms if spec.touchstone.renormalises else 'CST default'}")

    if spec.symbols.constants:
        print("\nconstants:")
        for name, value in spec.symbols.constants.items():
            print(f"  {name} = {value}")

    if spec.constraints:
        print("\nconstraints (a configuration must satisfy all of them):")
        for constraint in spec.constraints:
            print(f"  {constraint.expr}")

    print(f"\nfirst {limit} configurations (fastest-varying parameter last on each line):")
    for run_id, values in spec.combinations():
        rendered = "  ".join(f"{k}={v:g}" for k, v in values.items())
        print(f"  run {run_id:5d}  {rendered}")
        if run_id >= limit:
            break


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--spec", type=Path, required=True,
                        help="TOML sweep definition")
    parser.add_argument("--dry-run", action="store_true",
                        help="parse and preview, do not run CST")
    parser.add_argument("--stop-on-error", action="store_true",
                        help="abort on the first solver failure")
    parser.add_argument("--no-progress", action="store_true",
                        help="suppress the per-run line")
    parser.add_argument("--loud", action="store_true",
                        help="let CST show its own dialogs")
    parser.add_argument("--stages", action="store_true",
                        help="poll CST for its solver stage and print changes. "
                             "Verbose on a large sweep; useful for a slow or "
                             "stuck solve.")
    parser.add_argument("--stage-poll", type=float, default=2.0,
                        help="stage polling interval in seconds")
    parser.add_argument("--cst-install", type=Path, default=None,
                        help="CST install directory, e.g. "
                             "'C:/Program Files/CST Studio Suite 2026'. "
                             "Resolved automatically when omitted.")
    parser.add_argument("--overwrite", action="store_true",
                        help="run even though the output directory already holds "
                             "results from an earlier sweep. Off by default: run "
                             "IDs restart at 1, so the earlier results would be "
                             "replaced one file at a time.")
    parser.add_argument("--clear-results-every", type=int, default=0, metavar="N",
                        help="drop CST's accumulated results once N successful runs "
                             "have piled up, checked at the start of each run "
                             "(0 = never after the first run). CST keeps every solved "
                             "run in the live results tree, so the model-saving stage "
                             "grows with the sweep and eventually dominates the run "
                             "time. The tree is always emptied once before the first "
                             "run, because the project may already hold results from "
                             "earlier sessions. Only in-session history is dropped; the "
                             "Touchstone files stay in the output directory.")
    args = parser.parse_args(argv)

    try:
        spec = parse_spec(args.spec)
    except (FileNotFoundError, SpecError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    _print_preview(spec)

    if args.dry_run:
        print("\ndry run: nothing executed")
        return 0

    # A result set should carry its own definition.
    copied = copy_spec_to_output(spec)
    if copied is not None:
        print(f"\ncopied spec to {copied}")

    try:
        result = run_sweep(
            spec,
            progress=(None if args.no_progress else default_progress),
            stop_on_error=args.stop_on_error,
            quiet=not args.loud,
            cst_install=args.cst_install,
            report_stages=args.stages,
            stage_poll_s=args.stage_poll,
            overwrite=args.overwrite,
            clear_results_every=args.clear_results_every,
        )
    except SpecError as exc:
        # A refused overwrite is a usage problem, not a crash: no traceback.
        print(f"\nerror: {exc}", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        # Environment problems (missing CST, shadowed py4cst) are reported
        # without a traceback: they are setup errors, not bugs in the sweep.
        print(f"\nerror: {exc}", file=sys.stderr)
        return 1

    return 0 if result.n_failed == 0 else 2

if __name__ == "__main__":
    raise SystemExit(main())
