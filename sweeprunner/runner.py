"""
The sweep loop.

Applies each configuration, solves, captures the S-matrix, writes one Touchstone
file per run, and maintains the result-navigator CSV.

Design notes
------------
The project is opened once and never reopened: `session.CstSession` holds it for
the whole sweep. That is the difference between a 3000-run sweep taking hours and
taking days, since opening a project costs seconds and the solve costs about the
same.

Progress is reported after every run, and the navigator CSV is flushed each time,
so a crash or an abort leaves a valid partial result set rather than nothing.

Errors are logged and skipped by default. One bad configuration should not
destroy an overnight run; `stop_on_error=True` restores the opposite behaviour
for debugging.
"""

from __future__ import annotations

import csv
import glob
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import discovery
from .errors import SpecError
from .session import CstSession
from .spec import SweepSpec
from .touchstone import (
    order_terms,
    renormalise,
    touchstone_extension,
    write_touchstone,
)


# --------------------------------------------------------------------------- #
# Progress reporting
# --------------------------------------------------------------------------- #

@dataclass
class RunRecord:
    """Outcome of one configuration."""

    run_id: int
    values: dict[str, float]
    ok: bool
    solve_seconds: float
    error: str = ""


ProgressCallback = Callable[[RunRecord, int, int], None]


def default_progress(record: RunRecord, done: int, total: int) -> None:
    """
    One line per run, carrying the full configuration.

    The parameter values are printed on every line rather than only at the start
    of the sweep: a log that says "run 1847 FAIL" without saying which geometry
    failed is unusable on a 3000-run sweep, because the mapping from run ID back
    to configuration lives in a separate file.
    """
    status = "ok  " if record.ok else "FAIL"
    rendered = "  ".join(f"{k}={v:g}" for k, v in record.values.items())
    print(f"  run {record.run_id:5d}  {status}  "
          f"{record.solve_seconds:6.1f} s  {rendered}  "
          f"[{done}/{total}]", flush=True)
    if not record.ok:
        print(f"         error: {record.error}", flush=True)


# --------------------------------------------------------------------------- #
# Navigator CSV
# --------------------------------------------------------------------------- #

class NavigatorWriter:
    """
    Append-only writer for the result-navigator CSV.

    The format matches what the data processor already reads: a run-id column
    followed by one column per swept parameter, tab separated with every value
    quoted. Reproducing it exactly means the existing reader works unchanged.

    Flushed after every row, so a partial file is always valid.
    """

    def __init__(self, path: Path, parameter_names: list[str]) -> None:
        self.path = path
        self.parameter_names = parameter_names
        self._file = open(path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(
            self._file, delimiter="\t", quotechar='"',
            quoting=csv.QUOTE_ALL,
        )
        self._writer.writerow([" 3D Run ID"] + list(parameter_names))
        self._file.flush()

    def append(self, run_id: int, values: dict[str, float]) -> None:
        row = [str(run_id)] + [f"{values.get(name, float('nan')):g}"
                               for name in self.parameter_names]
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "NavigatorWriter":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


# --------------------------------------------------------------------------- #
# Result capture
# --------------------------------------------------------------------------- #

def capture_s_matrix(
    session: CstSession,
    terms: list[str],
    n_ports: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Read the S-matrix and frequency axis from the current results.

    Returns (s_mat, frequencies_ghz, ref_ohms) where `s_mat` has shape
    (n_ports, n_ports, n_freq) in Touchstone index order.

    Each term is read as a 1-D result item. The reference impedance comes from
    the first item that reports one, which is CST's own value for the port type
    in use — free-space for a Floquet port, 50 ohm for a discrete port.
    """
    results = session.results()
    module = results.get_3d()

    frequencies: np.ndarray | None = None
    ref_ohms = 50.0
    columns: list[np.ndarray] = []

    for name in terms:
        item = module.get_result_item(name, run_id=0)
        values = np.asarray(item.get_y_data(), dtype=complex)
        x_data = np.asarray(item.get_x_data(), dtype=float)

        if frequencies is None:
            frequencies = x_data
            try:
                imp = item.get_ref_imp_data()
                if imp:
                    ref_ohms = float(np.real(imp[0]))
            except Exception:  # noqa: BLE001 - not every item reports one
                pass
        elif x_data.shape != frequencies.shape:
            raise RuntimeError(
                f"term {name!r} has {x_data.size} frequency points, expected "
                f"{frequencies.size}"
            )

        columns.append(values)

    if frequencies is None or not columns:
        raise RuntimeError("no S-parameter data found in the results")

    # Columns arrive in the order given by `terms`, which `order_terms` has
    # already put into Touchstone order: column-major over the input port.
    n_freq = frequencies.size
    s_mat = np.zeros((n_ports, n_ports, n_freq), dtype=complex)
    k = 0
    for in_port in range(n_ports):
        for out_port in range(n_ports):
            s_mat[out_port, in_port, :] = columns[k]
            k += 1

    return s_mat, frequencies, ref_ohms


# --------------------------------------------------------------------------- #
# The sweep
# --------------------------------------------------------------------------- #

@dataclass
class SweepResult:
    """Summary of a completed sweep."""

    records: list[RunRecord] = field(default_factory=list)
    output_dir: Path | None = None

    @property
    def n_ok(self) -> int:
        return sum(1 for r in self.records if r.ok)

    @property
    def n_failed(self) -> int:
        return sum(1 for r in self.records if not r.ok)

    @property
    def total_seconds(self) -> float:
        return sum(r.solve_seconds for r in self.records)

    def failures(self) -> list[RunRecord]:
        return [r for r in self.records if not r.ok]


def existing_results(spec: SweepSpec) -> list[Path]:
    """
    Files in `spec.output_dir` that a fresh sweep of this spec would overwrite.

    Run IDs always restart at 1 and the navigator CSV is opened for writing
    rather than appended to, so a second sweep into the same directory silently
    replaces the first one run by run. That is never what is wanted on a sweep
    that takes hours, so the condition is detected up front and the caller
    decides: refuse (the default) or overwrite deliberately.

    Only the files this spec would produce are reported. A directory holding
    results from a *different* prefix is left alone by the writer, so it does
    not count as a conflict.
    """
    if not spec.output_dir.is_dir():
        return []

    found: list[Path] = []
    navigator = spec.output_dir / "result_navigator.csv"
    if navigator.is_file():
        found.append(navigator)

    pattern = str(spec.output_dir / f"{spec.prefix}-RunID_*")
    found.extend(sorted(Path(p) for p in glob.glob(pattern)))
    return found


def _refuse_existing(spec: SweepSpec, existing: list[Path]) -> None:
    """Raise the error that stops a sweep from trampling earlier results."""
    raise SpecError(
        f"{spec.output_dir} already contains {len(existing)} result file(s) "
        f"from an earlier sweep, for example {existing[0].name!r}. "
        f"Run IDs restart at 1, so running now would overwrite them. "
        f"Use an empty output directory, or allow it explicitly "
        f"(run_sweep(..., overwrite=True), CLI --overwrite, GUI confirmation)."
    )


def run_sweep(
    spec: SweepSpec,
    progress: ProgressCallback | None = default_progress,
    stop_on_error: bool = False,
    quiet: bool = True,
    cst_install: str | Path | None = None,
    report_stages: bool = False,
    stage_poll_s: float = 2.0,
    overwrite: bool = False,
    should_stop: Callable[[], bool] | None = None,
    clear_results_every: int = 0,
) -> SweepResult:
    """
    Execute a sweep and write the results.

    Parameters
    ----------
    spec
        Parsed sweep definition.
    progress
        Called after every run with (record, done, total). `None` silences it.
    stop_on_error
        Raise on the first solver failure instead of logging and continuing.
    quiet
        Run CST without its own dialogs.
    cst_install
        CST installation directory. Resolved automatically when omitted.
    report_stages
        Poll CST for its solver stage during each solve and print changes. Off by
        default: on a 3000-run sweep it would produce far more lines than the
        per-run output it accompanies. Useful when debugging a slow or stuck
        solve, or when the number of runs is small.
    stage_poll_s
        How often to poll for the stage, in seconds.
    overwrite
        Proceed even though the output directory already holds results from an
        earlier sweep. Off by default, because overwriting them is silent and
        irreversible.
    should_stop
        Polled between runs; a true return ends the sweep with the results
        gathered so far. Checked between runs rather than during one, because a
        solve in flight is not interruptible from here.
    clear_results_every
        Drop CST's accumulated results once N successful runs have piled up,
        checked at the *start* of each run. 0 (the default) means never again
        after the initial clear. CST holds every solved run in the live results
        tree, so the model-saving stage grows with the number of runs already
        done and starts to dominate the run time on a long sweep; discarding the
        tree periodically keeps each run at the cost of a short sweep.

        The tree is emptied once before the *first* run regardless of this
        value. A new session does not imply an empty project: the .cst file
        carries the results of every earlier session, so a sweep started on top
        of them pays their model-saving cost and grows a tree that mixes two
        sweeps.

        Clearing before a solve rather than after it means the last run of the
        sweep is never followed by a clear, so its results remain browsable in
        CST. Only in-session history is dropped -- everything is already in
        `spec.output_dir` -- and a failure to clear is logged rather than raised.

    Raises
    ------
    SpecError
        The output directory already holds results and `overwrite` is false.
    """
    if not overwrite:
        existing = existing_results(spec)
        if existing:
            _refuse_existing(spec, existing)

    spec.output_dir.mkdir(parents=True, exist_ok=True)

    result = SweepResult(output_dir=spec.output_dir)
    total = spec.total_runs

    navigator_path = spec.output_dir / "result_navigator.csv"
    parameter_names = spec.parameter_names()

    started = time.perf_counter()

    with CstSession(spec.project_path, quiet=quiet,
                    cst_install=cst_install) as session, \
            NavigatorWriter(navigator_path, parameter_names) as navigator:

        print(f"CST     : {discovery.describe(session.install)}")
        print(f"project : {spec.project_path}")

        # Inventory the results tree before anything depends on it. An empty tree
        # here is normal -- the project is saved without results and is cleared
        # before the first run -- so this is a record of what was there, not a
        # precondition.
        print("\n--- results inventory ---")
        print(session.describe_results())

        # ---- S-parameter terms ----
        # Explicit terms are checked up front. Discovered terms cannot be: they
        # live in the results tree, the project is saved without results, and the
        # tree is cleared before the first run -- so before a solve there is
        # nothing to read. Resolution is deferred to just after the first solve
        # and reused for every run after it.
        terms = list(spec.touchstone.terms)
        n_ports = 0
        extension = ""
        resolve_terms = spec.touchstone.discovers_terms
        if not resolve_terms:
            terms, n_ports = order_terms(terms)
            extension = touchstone_extension(n_ports)
            print(f"\nexplicit terms: {len(terms)} across {n_ports} ports")
            for name in terms:
                print(f"    {name}")
        else:
            print("\nterms     : discovered from the tree after the first solve")

        print(f"\n--- sweep: {total} run(s) ---")
        print(f"parameters: {parameter_names}  (first varies fastest)")
        if spec.constraints:
            print(f"constraints: {len(spec.constraints)} "
                  f"({spec.n_filtered} of {spec.n_combinations} combinations "
                  f"removed as non-viable)")
            for constraint in spec.constraints:
                print(f"    {constraint.expr}")
        print(f"output    : {spec.output_dir}")
        print(f"extension : {extension or '(from port count, after the first solve)'}")
        print(f"format    : {spec.touchstone.format}, "
              f"reference: "
              f"{spec.touchstone.ref_ohms if spec.touchstone.renormalises else 'CST default'}")
        print(f"solver    : {session.active_solver_name()}")
        if report_stages:
            print(f"stages    : polling every {stage_poll_s:g} s")
        if clear_results_every > 0:
            print(f"clearing  : CST results before the first run, then before a "
                  f"run once {clear_results_every} have accumulated")
        else:
            print("clearing  : CST results before the first run, never again "
                  "(they accumulate for the whole sweep)")
        print()

        # Empty the tree before the first solve, whatever the interval. A fresh
        # session does not imply an empty project: CST holds the results of
        # every run ever solved in that .cst file, so a sweep started on top of
        # them pays the model-saving cost for all of them and grows a tree that
        # mixes two sweeps. Clearing here costs a second or so, once.
        try:
            session.clear_results()
            print("cleared CST results before the first run", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  warning: could not clear CST results: {exc}", flush=True)

        # Successful runs whose results are sitting in CST's tree. The tree is
        # emptied at the *start* of a run rather than at the end of one: the
        # last run of the sweep is then never followed by a clear, so its results
        # stay browsable in CST afterwards, and the clear is paid before the
        # solve instead of after it.
        since_clear = 0

        # ---- the loop ----
        for done, (run_id, values) in enumerate(spec.combinations(), start=1):
            # Polled between runs: a solve already in flight is not interruptible
            # from here, so the stop takes effect at the next configuration.
            if should_stop is not None and should_stop():
                print(f"\nstop requested after {done - 1} run(s); "
                      f"leaving the partial result set in place", flush=True)
                break

            # Nothing below reads an earlier run's results: every Touchstone file
            # and navigator row is already on disk, the S-parameter term names
            # were resolved once from the first solve's tree, and
            # `capture_s_matrix` reads run_id=0, which is the current run. So the
            # accumulated history can go before the solve that would otherwise
            # have to save all of it.
            if clear_results_every and since_clear >= clear_results_every:
                try:
                    session.clear_results()
                    print(f"  cleared CST results before run {run_id} "
                          f"({since_clear} accumulated run(s) dropped; "
                          f"kept: {spec.output_dir})", flush=True)
                except Exception as exc:  # noqa: BLE001
                    # Warn and carry on: a sweep that cannot clear is merely
                    # slow, and refusing to run would be worse. The counter is
                    # reset either way so a persistent failure is reported once
                    # per interval rather than on every run.
                    print(f"  warning: could not clear CST results: {exc}",
                          flush=True)
                since_clear = 0

            record = RunRecord(run_id=run_id, values=values,
                               ok=False, solve_seconds=0.0)

            try:
                session.apply(values)

                if report_stages:
                    def on_stage(stage: str, _rid: int = run_id) -> None:
                        print(f"  run {_rid:5d}  stage: {stage}", flush=True)

                    record.solve_seconds = session.solve_with_progress(
                        on_stage=on_stage, poll_s=stage_poll_s)
                else:
                    record.solve_seconds = session.solve()

                # First solve of the sweep: the tree now holds a real result set,
                # so the terms can finally be read. Resolved once and reused, as
                # clearing the tree mid-sweep would otherwise lose them.
                if resolve_terms:
                    discovered = session.s_parameter_tree_items()
                    terms, n_ports = order_terms(discovered)
                    extension = touchstone_extension(n_ports)
                    resolve_terms = False
                    print(f"\ndiscovered {len(terms)} S-parameters across "
                          f"{n_ports} ports (extension {extension})")
                    for name in terms:
                        print(f"    {name}")
                    print()

                s_mat, freqs, ref_ohms = capture_s_matrix(
                    session, terms, n_ports,
                )

                if spec.touchstone.renormalises:
                    s_mat = renormalise(s_mat, ref_ohms,
                                        spec.touchstone.ref_ohms)
                    ref_ohms = spec.touchstone.ref_ohms

                out_path = spec.output_dir / (
                    f"{spec.prefix}-RunID_{run_id:04d}{extension}"
                )
                write_touchstone(
                    out_path,
                    frequencies_ghz=freqs,
                    s_mat=s_mat,
                    ref_ohms=ref_ohms,
                    fmt=spec.touchstone.format,
                    parameters=values,
                    comment_lines=[f"Project: {spec.project_path.name}"],
                )

                navigator.append(run_id, values)
                record.ok = True

            except Exception as exc:  # noqa: BLE001
                record.error = str(exc)
                if stop_on_error:
                    raise
                print(f"  run {run_id:5d}  FAIL  {exc}", flush=True)

            result.records.append(record)
            if record.ok:
                since_clear += 1

            if progress is not None:
                progress(record, done, total)

    elapsed = time.perf_counter() - started
    print(f"\nsweep finished in {elapsed / 60:.1f} min: "
          f"{result.n_ok} ok, {result.n_failed} failed")

    if result.n_failed:
        print("failed runs:")
        for rec in result.failures()[:10]:
            print(f"  run {rec.run_id:5d}  {rec.error}")
        if result.n_failed > 10:
            print(f"  ... and {result.n_failed - 10} more")

    return result
