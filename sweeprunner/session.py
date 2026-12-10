"""
CST session handling.

The point of this module is to hold ONE CST instance alive for the whole sweep.
Opening a project costs several seconds, so doing it per configuration would
dominate the runtime: a 3000-run sweep at 5 s per solve would spend four hours
just loading.

The pattern is therefore:

    with CstSession(project_path) as session:
        for values in sweep:
            session.apply(values)
            session.solve()

`apply` only stores parameter values and `solve` only runs the solver. The
project is opened once, at construction, and never reopened.

Attaching rather than spawning
------------------------------
`StartMode.ExistingOrNew` attaches to a CST instance that is already running if
one is available, and spawns one otherwise. That means the GUI can pick up the
session you have open by hand, while a headless run starts its own.
"""

from __future__ import annotations

import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

from . import discovery

# The library lives in the py4cst submodule. Importing it lazily keeps this
# module importable on a machine without CST, which matters for tests and for
# the parts of the package that only touch TOML.
_CST_IMPORT_ERROR: Exception | None = None

# An S-parameter tree item looks like "S-Parameters\SZmax(1),Zmax(1)" or
# "S-Parameters\S1,2". Matching on the leaf rather than a full path keeps this
# independent of the folder name, which varies with the port type.
_S_LEAF_RE = re.compile(r"(?:^|[\\/])S[A-Za-z0-9_]*(?:\(|,)", re.IGNORECASE)


def _looks_like_s_parameter(item: str) -> bool:
    """Whether a tree item path names an S-parameter."""
    return bool(_S_LEAF_RE.search(item))


# CST writes intermediate results per adaptive mesh pass under this folder. They
# are evaluated only at the convergence-check frequencies, so they carry the
# wrong frequency resolution and may hold a not-yet-converged solution.
_ADAPTIVE_RE = re.compile(r"[\\/]Adaptive Meshing[\\/]", re.IGNORECASE)


def _is_adaptive_pass(item: str) -> bool:
    """Whether a tree item is an intermediate adaptive-meshing result."""
    return bool(_ADAPTIVE_RE.search(item))


def _summarise_run_info(info: dict) -> str:
    """
    One line describing a solver run-info dictionary.

    The keys are not documented and differ between solver types, so this looks for
    the ones that usually carry the stage and progress, and falls back to dumping
    whatever is present. Guessing a fixed key would break silently on a solver
    that names things differently.
    """
    if not info:
        return "(no solver status available)"

    # Keys that carry the stage, in the order worth trying. Compared
    # case-insensitively because CST's own capitalisation varies by version.
    lowered = {str(k).lower(): v for k, v in info.items()}

    stage = None
    for key in ("solverstage", "stage", "status", "solverstatus", "state"):
        if key in lowered and lowered[key] not in (None, ""):
            stage = str(lowered[key])
            break

    parts: list[str] = []
    if stage:
        parts.append(stage)

    for key, label in (("pass", "pass"),
                       ("currentpass", "pass"),
                       ("progress", "progress"),
                       ("percentage", "%"),
                       ("solvertime", "solver s")):
        if key in lowered and lowered[key] not in (None, ""):
            parts.append(f"{label} {lowered[key]}")

    if parts:
        return "  ".join(parts)

    # Nothing recognised: show the raw dictionary so the keys are visible and the
    # summariser can be extended rather than guessed at.
    rendered = ", ".join(f"{k}={v}" for k, v in info.items())
    return f"raw: {rendered}"


def _require_cst():
    """
    Import the CST bindings, raising a clear error if unavailable.

    The three failure modes are distinguished, because they have different fixes
    and the generic message sent the reader looking in the wrong place:

        1. py4cst is not installed at all
        2. py4cst resolves to the submodule checkout directory rather than to
           the package inside it, because the CWD shadows the name
        3. py4cst imports but the CST Python library is not on the path
    """
    global _CST_IMPORT_ERROR

    try:
        import py4cst  # noqa: F401
    except ImportError as exc:
        _CST_IMPORT_ERROR = exc
        raise RuntimeError(
            "py4cst is not importable.\n"
            "Install it from the submodule checkout:\n"
            "    pip install -e vendor/py4cst\n"
            f"Underlying error: {exc}"
        ) from exc

    # A namespace package has no __file__, which is what a bare directory
    # checkout looks like. The real package always has one.
    if getattr(py4cst, "__file__", None) is None:
        location = list(getattr(py4cst, "__path__", []))
        _CST_IMPORT_ERROR = ImportError("py4cst is a namespace package")
        raise RuntimeError(
            "py4cst resolved to a directory rather than to the installed "
            "package, so `py4cst.cst` cannot be found.\n"
            f"Resolved to: {location}\n"
            "This happens when the submodule checkout sits in the working "
            "directory under the same name as the package, because the CWD "
            "takes precedence over site-packages.\n"
            "Fix: move the submodule out of the project root, e.g.\n"
            "    git mv py4cst vendor/py4cst\n"
            "    pip install -e vendor/py4cst"
        )

    try:
        from py4cst.cst import Interface, Parameters, Results
        return Interface, Parameters, Results
    except ImportError as exc:
        _CST_IMPORT_ERROR = exc
        raise RuntimeError(
            "py4cst imported but its CST bindings are unavailable. CST Studio "
            "Suite must be installed, and its Python library directory "
            "(`<install>/AMD64/python_cst_libraries`) must be reachable.\n"
            "py4cst adds it automatically when a CST installation is found "
            "under 'C:\\Program Files (x86)'. If CST lives elsewhere, pass the "
            "install directory explicitly to Interface().\n"
            f"Underlying error: {exc}"
        ) from exc


class CstSession:
    """
    A live CST project, held open across many solves.

    Parameters are applied with `apply()` and the solver is triggered with
    `solve()`. Nothing in this class knows about sweeps, run IDs or file
    formats; those belong to the runner.
    """

    def __init__(
        self,
        project_path: str | Path,
        quiet: bool = True,
        reuse_existing: bool = True,
        cst_install: str | Path | None = None,
    ) -> None:
        Interface, Parameters, _ = _require_cst()

        self.project_path = Path(project_path).resolve()
        if not self.project_path.is_file():
            raise FileNotFoundError(f"project not found: {self.project_path}")

        # Resolve the CST installation ourselves rather than letting py4cst
        # search. Its lookup checks only 'Program Files (x86)', while recent
        # releases install to 'Program Files', so its search fails on a machine
        # where CST is plainly present.
        self.install = discovery.resolve_install(cst_install)

        mode = (Interface.StartMode.ExistingOrNew if reuse_existing
                else Interface.StartMode.New)

        self._interface = Interface(
            version_or_install_dir=str(self.install.path),
            start_mode=mode,
        )
        self._interface.set_quiet_mode(quiet)

        self._project = self._open_or_attach()
        self._modeler = self._project.get_modeler()
        self._parameters = Parameters(self._project)

        self._solver_runs = 0

    # -- construction ---------------------------------------------------- #

    def _open_or_attach(self):
        """
        Use the already-open project if it is the one we want, else open it.

        Attaching matters because a spawned CST instance takes far longer to
        become usable than opening a project in an existing one, and because the
        GUI should pick up whatever the user has open.
        """
        target = str(self.project_path)

        try:
            active = self._interface.get_active_project()
            if Path(active.get_file_name()).resolve() == self.project_path:
                return active
        except Exception:  # noqa: BLE001 - no project open, or none active
            pass

        return self._interface.open_project(target)

    # -- parameters ------------------------------------------------------ #

    def apply(self, values: dict[str, float]) -> None:
        """
        Store a set of parameter values.

        Only stores; the model is not rebuilt until the solver runs, so applying
        several values in a row costs one rebuild rather than one per parameter.
        """
        for name, value in values.items():
            self._parameters.store(name, value)

    def read_parameter(self, name: str) -> float:
        """Current numeric value of one parameter."""
        return self._parameters.restore_as_number(name)

    def read_parameters(self, names: list[str]) -> dict[str, float]:
        """Current numeric values of several parameters."""
        return {name: self._parameters.restore_as_number(name) for name in names}

    def parameter_names(self) -> list[str]:
        """
        Every parameter defined in the project.

        The library exposes parameters by index rather than as a list, so this
        walks the count.
        """
        return [self._parameters.get_name(i)
                for i in range(self._parameters.get_count())]

    # -- solving --------------------------------------------------------- #

    def solve(self) -> float:
        """
        Run the solver on the current parameter values. Blocking.

        Returns the wall-clock time the solve took, in seconds, which the runner
        uses to estimate the remaining sweep time.
        """
        started = time.perf_counter()
        self._modeler.run_solver()
        elapsed = time.perf_counter() - started
        self._solver_runs += 1
        return elapsed

    def solve_with_progress(
        self,
        on_stage: "Callable[[str], None] | None" = None,
        poll_s: float = 2.0,
    ) -> float:
        """
        Run the solver, polling for its current stage and reporting changes.

        `run_solver()` blocks and reports nothing, so a long solve is silent. This
        starts the solver and polls `get_solver_run_info()`, calling `on_stage`
        whenever the reported stage changes.

        The returned dictionary from CST is not documented and its keys vary
        between solver types, so the whole dictionary is passed through rather
        than a guessed subset. `on_stage` receives a one-line summary of it.
        """
        started = time.perf_counter()
        self._modeler.start_solver()

        last_stage: str | None = None
        while self.is_solving():
            info = self.solver_run_info()
            stage = _summarise_run_info(info)
            if stage != last_stage:
                if on_stage is not None:
                    on_stage(stage)
                last_stage = stage
            time.sleep(poll_s)

        # One final read after the solver stops, so the terminal state is logged
        # rather than the last intermediate one.
        if on_stage is not None:
            final = _summarise_run_info(self.solver_run_info())
            if final != last_stage:
                on_stage(final)

        elapsed = time.perf_counter() - started
        self._solver_runs += 1
        return elapsed

    def solver_run_info(self) -> dict:
        """
        Whatever CST reports about the current or last solver run.

        Returned unmodified: the key names are not documented and differ between
        solver types, so filtering here would risk discarding the useful field.
        """
        try:
            return self._modeler.get_solver_run_info() or {}
        except Exception:  # noqa: BLE001 - informational only
            return {}

    def active_solver_name(self) -> str:
        """Name of the solver that would run, e.g. 'HF Frequency Domain'."""
        try:
            return self._modeler.get_active_solver_name()
        except Exception:  # noqa: BLE001
            return "unknown"

    def start_solver(self) -> None:
        """Start the solver without waiting. Pair with `is_solving`."""
        self._modeler.start_solver()

    def is_solving(self) -> bool:
        """Whether the solver is currently running."""
        return self._modeler.is_solver_running()

    def wait_for_solver(self, poll_s: float = 0.5) -> float:
        """Block until a previously started solve finishes."""
        started = time.perf_counter()
        while self.is_solving():
            time.sleep(poll_s)
        return time.perf_counter() - started

    def abort(self) -> None:
        """Abort a running solve."""
        self._modeler.abort_solver()

    @property
    def solve_count(self) -> int:
        """How many solves this session has performed."""
        return self._solver_runs

    # -- results --------------------------------------------------------- #

    def results(self):
        """
        A Results handle for the current project state.

        Constructed on demand rather than held, because CST invalidates the
        handle when the project is re-solved.

        The install directory must be passed here as well as to `Interface`:
        `Results.__init__` performs its own `load_win_cst_python_lib` call, and
        that lookup is the one that only searches 'Program Files (x86)'.
        """
        _, _, Results = _require_cst()
        return Results(
            self._project.get_file_name(),
            version_or_install_dir=str(self.install.path),
        )

    def list_tree_items(self, item_filter: str = "0D/1D") -> list[str]:
        """
        Every result item in the navigation tree, for the given filter.

        CST accepts only '0D/1D' and 'colormap' here. The library's own enum
        offers '1D', which CST rejects, so the filter is passed as a literal
        string and the valid values are listed in the error message rather than
        guessed at.
        """
        valid = ("0D/1D", "colormap")
        if item_filter not in valid:
            raise ValueError(
                f"unsupported tree filter {item_filter!r}; CST accepts "
                f"{valid}")

        module = self.results().get_3d()
        return module.get_tree_items(item_filter)

    def s_parameter_tree_items(self) -> list[str]:
        """
        The FINAL S-parameter entries in the navigation tree.

        CST writes two sets of S-parameters when adaptive meshing is enabled:

            1D Results\\Adaptive Meshing\\f=30\\S-Parameters\\...   per-pass, 3 frequencies
            1D Results\\S-Parameters\\...                        final, full sweep

        Only the second set is wanted. The adaptive entries are intermediate
        mesh-pass results evaluated at the convergence-check frequencies, so they
        carry the wrong frequency resolution and may hold a not-yet-converged
        solution. Returning them would produce a Touchstone file at three
        frequencies instead of the full sweep, which the downstream analysis
        cannot use.

        The filter string matters too: CST rejects '1D' and requires '0D/1D'.
        """
        items = self.list_tree_items("0D/1D")

        # The tree stores S-parameters under a folder whose name varies with the
        # port type, so the match is on the leaf name rather than a fixed path.
        candidates = [item for item in items if _looks_like_s_parameter(item)]

        # Drop the per-pass adaptive results, keeping the final set.
        final = [item for item in candidates if not _is_adaptive_pass(item)]

        if not final:
            if candidates:
                raise RuntimeError(
                    "only adaptive-meshing S-parameter passes were found, no "
                    "final result set.\n"
                    "The solver may not have completed. Items seen:\n"
                    + "\n".join(f"    {item}" for item in candidates[:20])
                )
            raise RuntimeError(
                "no S-parameter items found in the results tree.\n"
                f"CST returned {len(items)} 0D/1D item(s):\n"
                + "\n".join(f"    {item}" for item in items[:40])
                + ("\n    ..." if len(items) > 40 else "")
                + "\nIf the list is empty, the project has no solved results "
                  "yet. If it contains S-parameters under an unexpected name, "
                  "list them explicitly with output.touchstone.terms."
            )

        return final

    def describe_results(self) -> str:
        """
        A human-readable inventory of the results tree.

        Printed at startup so the port naming, the run IDs and the available
        item types are visible before anything depends on them.
        """
        module = self.results().get_3d()
        items = module.get_tree_items("0D/1D")

        lines = [f"results tree: {len(items)} 0D/1D item(s)"]

        candidates = [item for item in items if _looks_like_s_parameter(item)]
        s_items = [item for item in candidates if not _is_adaptive_pass(item)]
        adaptive = [item for item in candidates if _is_adaptive_pass(item)]

        lines.append(f"  S-parameter items: {len(s_items)} final, "
                     f"{len(adaptive)} adaptive-meshing (ignored)")
        for item in s_items[:20]:
            lines.append(f"    {item}")
        if len(s_items) > 20:
            lines.append(f"    ... and {len(s_items) - 20} more")

        if not s_items:
            lines.append("  all items:")
            for item in items[:40]:
                lines.append(f"    {item}")
            if len(items) > 40:
                lines.append(f"    ... and {len(items) - 40} more")

        try:
            run_ids = module.get_all_run_ids()
            lines.append(f"  run ids: {run_ids[:20]}"
                         + (" ..." if len(run_ids) > 20 else ""))
        except Exception as exc:  # noqa: BLE001 - informational only
            lines.append(f"  run ids: unavailable ({exc})")

        return "\n".join(lines)

    # -- lifecycle ------------------------------------------------------- #

    def clear_results(self) -> None:
        """
        Delete every result in the project, keeping the model and its parameters.

        CST keeps each solved run in the live results tree for the lifetime of
        the project, not only in the saved file, so the 'saving model' stage of
        a run grows as a sweep progresses and eventually dominates the run time.
        `save(include_results=False)` does not help: it only controls what is
        written to the .cst file, while the accumulation happens in memory.

        Everything this project produces is written to disk by the runner
        (Touchstone files, navigator CSV) and `capture_s_matrix` reads
        `run_id=0`, which is the *current* run, so no earlier result is ever
        read back. Calling this between runs -- before the next solve -- is
        therefore safe.
        """
        self._project.delete_results()

    def save(self, path: str | Path | None = None, include_results: bool = False) -> None:
        """
        Save the project.

        `include_results=False` is the default on purpose: accumulating results
        in the project file is what makes CST slow down dramatically as a sweep
        progresses, which is the behaviour that forced chunking in the first
        place.
        """
        if path is None:
            self._project.save(include_results=include_results)
        else:
            self._project.save(str(path), include_results=include_results)

    def close(self) -> None:
        """Close the project. The CST instance itself stays alive."""
        try:
            self._project.close()
        except Exception:  # noqa: BLE001 - already closed
            pass

    # -- context manager -------------------------------------------------- #

    def __enter__(self) -> "CstSession":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


@contextmanager
def open_session(
    project_path: str | Path,
    quiet: bool = True,
    reuse_existing: bool = True,
    cst_install: str | Path | None = None,
) -> Iterator[CstSession]:
    """Context manager wrapper around CstSession."""
    session = CstSession(
        project_path,
        quiet=quiet,
        reuse_existing=reuse_existing,
        cst_install=cst_install,
    )
    try:
        yield session
    finally:
        session.close()
