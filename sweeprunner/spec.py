"""
Sweep specification: parsing, point generation, ordering.

A sweep is described by a TOML file so it can be version-controlled and stored
alongside the results. This module turns that file into a concrete list of
parameter combinations, in a defined order, with the run IDs the rest of the
pipeline expects.

Ordering
--------
The FIRST parameter listed varies FASTEST, and the last varies slowest. That
matches the convention of the existing data: `a` is the tuning variable swept
densely within each fixed geometry, so it is listed first.

    [[parameter]]      # varies fastest
    name = "a"

    [[parameter]]      # varies slowest
    name = "H_pillar"

Scales
------
Each parameter may be given as an explicit point list, or as a range on a linear
or logarithmic scale:

    points = [1.0, 1.2, 1.4]          explicit
    start = 0.4 ; stop = 2.6 ; step = 0.02      linear, by step
    start = 0.4 ; stop = 2.6 ; count = 111     linear, by count
    scale = "log" ; start = 1e-2 ; stop = 1 ; count = 20    logarithmic

Logarithmic spacing needs `count` rather than `step`, because equal steps in log
space are not equal steps in linear space.
"""

from __future__ import annotations

import itertools
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .constraints import Constraint, Symbols, check_name_clashes, referenced_names
from .errors import SpecError

__all__ = [
    "Constraint",
    "ParameterSpec",
    "SpecError",
    "SweepSpec",
    "Symbols",
    "TouchstoneSpec",
    "copy_spec_to_output",
    "parse_spec",
    "save_spec",
    "to_toml",
]


# --------------------------------------------------------------------------- #
# One parameter
# --------------------------------------------------------------------------- #

@dataclass
class ParameterSpec:
    """One swept parameter, and the points it takes."""

    name: str
    values: np.ndarray

    # How the values were declared, so a save can round-trip the compact form
    # rather than unrolling to an explicit list. `None` means the parameter was
    # given as explicit points, which is also the form to write in that case.
    #
    # Example: {"scale": "linear", "start": 2.2, "stop": 5.4, "step": 0.4}
    origin: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.values.size == 0:
            raise SpecError(f"parameter {self.name!r} has no points")
        if not np.all(np.isfinite(self.values)):
            raise SpecError(f"parameter {self.name!r} contains non-finite points")
        if np.unique(self.values).size != self.values.size:
            raise SpecError(f"parameter {self.name!r} contains duplicate points")

    def __len__(self) -> int:
        return int(self.values.size)

    def __repr__(self) -> str:
        return f"ParameterSpec({self.name!r}, {len(self)} points)"

    def origin_is_faithful(self) -> bool:
        """
        Whether `origin` still regenerates exactly these values.

        A spec loaded from a file and then edited in the GUI could keep an
        `origin` that no longer describes its values. Writing that back would
        silently change the sweep on the next load, so the writer checks before
        trusting it and falls back to explicit points when it disagrees.
        """
        if self.origin is None:
            return False

        try:
            regenerated = _points_from_entry(dict(self.origin))[0]
        except SpecError:
            return False

        if regenerated.shape != self.values.shape:
            return False

        return bool(np.allclose(regenerated, self.values, rtol=1e-12, atol=0.0))


def _points_from_entry(
    entry: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """
    Turn one TOML parameter table into an array of points.

    Returns (values, origin). `origin` is the declaration the values came from,
    or None when they were given as an explicit list. It is carried through to
    the writer so a saved spec keeps the compact range form rather than
    unrolling to a long point list.

    Accepts an explicit list, or a range described by start/stop plus either a
    step or a count. The scale decides whether the spacing is linear or
    logarithmic.
    """
    if "points" in entry:
        values = np.asarray(entry["points"], dtype=float)
        if values.size == 0:
            raise SpecError("'points' is empty")
        return values, None

    for required in ("start", "stop"):
        if required not in entry:
            raise SpecError(
                f"parameter needs either 'points' or 'start' and 'stop'; "
                f"'{required}' is missing"
            )

    start = float(entry["start"])
    stop = float(entry["stop"])
    scale = str(entry.get("scale", "linear")).lower()

    if scale not in ("linear", "log"):
        raise SpecError(f"unknown scale {scale!r}; expected 'linear' or 'log'")

    # The declaration to echo back on save, with only the keys that were used.
    origin: dict[str, Any] = {"scale": scale, "start": start, "stop": stop}
    for key in ("step", "count"):
        if key in entry:
            origin[key] = entry[key]

    if scale == "log":
        if start <= 0 or stop <= 0:
            raise SpecError("logarithmic scale needs positive start and stop")
        if start == stop:
            raise SpecError("logarithmic scale needs start != stop")

        if "count" in entry:
            count = int(entry["count"])
            if count < 1:
                raise SpecError("'count' must be at least 1")
            return np.geomspace(start, stop, count), origin

        if "step" in entry:
            # A step on a log scale is a ratio, not an increment. Interpret it
            # as a multiplier so the meaning stays unambiguous.
            raise SpecError(
                "logarithmic scale needs 'count', not 'step'; equal steps in "
                "log space are not equal steps in linear space"
            )

        raise SpecError("logarithmic scale needs 'count'")

    # linear
    if "count" in entry:
        count = int(entry["count"])
        if count < 1:
            raise SpecError("'count' must be at least 1")
        if count == 1:
            return np.asarray([start], dtype=float), origin
        return np.linspace(start, stop, count), origin

    if "step" in entry:
        step = float(entry["step"])
        if step == 0:
            raise SpecError("'step' must be non-zero")

        # Inclusive of `stop` when it lands on a step, otherwise the last point
        # below it. Floating point makes exact landing unreliable, so a small
        # tolerance is allowed before extending by one point.
        n = int(np.floor((stop - start) / step + 1e-9)) + 1
        if n < 1:
            raise SpecError(
                f"'step' {step} with start {start} and stop {stop} gives no points"
            )
        return start + step * np.arange(n), origin

    raise SpecError("linear range needs either 'step' or 'count'")


# --------------------------------------------------------------------------- #
# S-parameter selection
# --------------------------------------------------------------------------- #

@dataclass
class TouchstoneSpec:
    """
    How to turn CST results into a Touchstone file.

    `terms` may be left empty, in which case the runner discovers every
    S-parameter in the results tree and writes the whole matrix. When given, it
    is an explicit list of CST tree-item names such as

        terms = ["SZmax(1),Zmax(1)", "SZmax(2),Zmax(2)"]

    which is the escape hatch for naming that cannot be discovered reliably.
    """

    # Explicit tree-item names. Empty means "discover everything".
    terms: list[str] = field(default_factory=list)

    # "MA" (magnitude-angle) or "RI" (real-imaginary).
    format: str = "MA"

    # 0 keeps CST's own reference impedance, which for a Floquet port is the
    # free-space wave impedance. A positive number renormalises to that value.
    #
    # Zero rather than None is used because TOML has no null: writing `null`
    # produces a file that fails to parse, and the round trip through the GUI
    # would break on the first save.
    ref_ohms: float = 0.0

    def __post_init__(self) -> None:
        self.format = self.format.upper()
        if self.format not in ("MA", "RI"):
            raise SpecError(
                f"unknown Touchstone format {self.format!r}; expected 'MA' or 'RI'"
            )
        if self.ref_ohms < 0:
            raise SpecError(
                "'ref_ohms' must be zero (use CST's own impedance) or positive"
            )

    @property
    def renormalises(self) -> bool:
        """True when the data should be renormalised to `ref_ohms`."""
        return self.ref_ohms > 0

    @property
    def discovers_terms(self) -> bool:
        """True when the runner should enumerate terms from the results tree."""
        return not self.terms


# --------------------------------------------------------------------------- #
# The whole sweep
# --------------------------------------------------------------------------- #

@dataclass
class SweepSpec:
    """A parsed sweep definition."""

    project_path: Path
    output_dir: Path
    prefix: str
    parameters: list[ParameterSpec]
    touchstone: TouchstoneSpec = field(default_factory=TouchstoneSpec)

    # Named values and conditions that decide which configurations are viable.
    # Empty by default, so a plain Cartesian sweep behaves exactly as before.
    symbols: Symbols = field(default_factory=Symbols)
    constraints: list[Constraint] = field(default_factory=list)

    # Copied into the output directory so a result set carries its own
    # definition and can be reproduced without hunting for the original file.
    source_path: Path | None = None

    def __post_init__(self) -> None:
        if not self.parameters:
            raise SpecError("a sweep needs at least one parameter")

        names = [p.name for p in self.parameters]
        if len(set(names)) != len(names):
            raise SpecError(f"duplicate parameter names: {names}")

        # A name clash or a typo is a specification error, not a run-time
        # surprise: catch it here so a long sweep cannot start and then fail
        # hours in.
        check_name_clashes(names, self.symbols)
        self.symbols.validate(names)

        available = set(names) | set(self.symbols.constants)
        for constraint in self.constraints:
            unknown = sorted(referenced_names(constraint.expr) - available)
            if unknown:
                raise SpecError(
                    f"constraint {constraint.expr!r} uses unknown name(s): "
                    + ", ".join(unknown))

    # -- size ------------------------------------------------------------- #

    @property
    def n_combinations(self) -> int:
        """Size of the full Cartesian product, before constraints."""
        return int(np.prod([len(p) for p in self.parameters]))

    @property
    def total_runs(self) -> int:
        """Number of configurations actually run, after constraints."""
        if not self.constraints:
            return self.n_combinations
        return sum(1 for _ in self.combinations())

    @property
    def n_filtered(self) -> int:
        """Configurations removed by constraints."""
        return self.n_combinations - self.total_runs

    def parameter_names(self) -> list[str]:
        """Parameter names, fastest-varying first."""
        return [p.name for p in self.parameters]

    # -- generation -------------------------------------------------------- #

    def _surviving(self) -> Iterator[dict[str, float]]:
        """Yield the configurations that satisfy every constraint."""
        value_lists = [p.values for p in reversed(self.parameters)]
        names = list(reversed(self.parameter_names()))

        for combo in itertools.product(*value_lists):
            values = {name: float(v) for name, v in zip(names, combo)}
            if self._accepts(values):
                yield values

    def _accepts(self, values: dict[str, float]) -> bool:
        """
        True when every constraint holds for one configuration.

        A constant or a constraint can fail to *evaluate* for some configurations
        even though it is well formed — `1/(ratio - 1)` is the obvious case. That
        is a property of the sweep, not of the expression, so the failure is
        re-raised with the offending values attached; without them the message
        names an expression but not the point in the sweep that broke it.
        """
        if not self.constraints:
            return True
        try:
            scope = self.symbols.resolve(values)
            return all(c.holds(scope) for c in self.constraints)
        except SpecError as exc:
            rendered = ", ".join(f"{k}={v:g}" for k, v in values.items())
            raise SpecError(f"at {rendered}: {exc}") from None

    def combinations(self) -> Iterator[tuple[int, dict[str, float]]]:
        """
        Yield (run_id, values) for every configuration, run IDs starting at 1.

        The run ID matches the convention of the existing CST exports
        (`..._3D_Run_RunID_<id>.s2p`), so the data processor reads the output
        unchanged.

        Iteration order is such that the FIRST parameter varies fastest, which
        is the reverse of `itertools.product`'s natural order — hence the
        reversal before and after.

        Constraints are applied before the ID is assigned, so the surviving runs
        are numbered contiguously from 1 with no gaps. A gap would look like a
        failed solve to anything reading the run IDs, and the Touchstone files
        would carry numbers that no longer match their position in the sweep.
        """
        run_id = 1
        for values in self._surviving():
            yield run_id, values
            run_id += 1

    def summary(self) -> str:
        """One-line description, for logging before a long run."""
        parts = [f"{p.name} x{len(p)}" for p in self.parameters]
        text = (f"{self.total_runs} runs: "
                + " , ".join(parts)
                + "  (first parameter varies fastest)")
        if self.constraints:
            text += (f"\n{self.n_filtered} of {self.n_combinations} "
                     f"combinations removed by {len(self.constraints)} "
                     "constraint(s)")
        return text


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #

def _require(table: dict, key: str, where: str) -> Any:
    if key not in table:
        raise SpecError(f"missing required key {key!r} in [{where}]")
    return table[key]


def parse_spec(path: str | Path) -> SweepSpec:
    """
    Parse a TOML sweep definition.

    Relative paths inside the file are resolved against the file's own
    directory, not the working directory, so a spec can be moved around with its
    project.
    """
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"spec not found: {source}")

    with open(source, "rb") as fh:
        raw = tomllib.load(fh)

    base = source.parent

    project_table = raw.get("project", {})
    project_path = Path(_require(project_table, "path", "project"))
    if not project_path.is_absolute():
        project_path = (base / project_path).resolve()

    output_table = raw.get("output", {})
    output_dir = Path(_require(output_table, "dir", "output"))
    if not output_dir.is_absolute():
        output_dir = (base / output_dir).resolve()

    prefix = str(output_table.get("prefix", "sweep"))

    # ---- touchstone ----
    ts_table = output_table.get("touchstone", {})
    touchstone = TouchstoneSpec(
        terms=[str(t) for t in ts_table.get("terms", [])],
        format=str(ts_table.get("format", "MA")),
        # 0 (or absent) means "use CST's own reference impedance".
        ref_ohms=float(ts_table.get("ref_ohms", 0.0) or 0.0),
    )

    # ---- parameters ----
    entries = raw.get("parameter", [])
    if not isinstance(entries, list) or not entries:
        raise SpecError("a sweep needs at least one [[parameter]] table")

    parameters = []
    for index, entry in enumerate(entries):
        if "name" not in entry:
            raise SpecError(f"[[parameter]] #{index + 1} has no 'name'")
        name = str(entry["name"])
        try:
            values, origin = _points_from_entry(entry)
        except SpecError as exc:
            raise SpecError(f"parameter {name!r}: {exc}") from exc
        parameters.append(
            ParameterSpec(name=name, values=values, origin=origin))

    return SweepSpec(
        project_path=project_path,
        output_dir=output_dir,
        prefix=prefix,
        parameters=parameters,
        touchstone=touchstone,
        symbols=_parse_constants(raw.get("constants", {})),
        constraints=_parse_constraints(raw.get("constraint", [])),
        source_path=source,
    )


def _parse_constants(table: Any) -> Symbols:
    """
    Read `[constants]`.

    Each value is a number or an expression string; strings are kept as text and
    evaluated per configuration, which is what lets a derived symbol such as
    `a_max` depend on the swept `ratio`.
    """
    if not isinstance(table, dict):
        raise SpecError("[constants] must be a table of name = value pairs")
    return Symbols(constants=dict(table))


def _parse_constraints(entries: Any) -> list[Constraint]:
    """Read `[[constraint]]` tables, each with an `expr`."""
    if not isinstance(entries, list):
        raise SpecError("[[constraint]] must be an array of tables")

    constraints = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or "expr" not in entry:
            raise SpecError(
                f"[[constraint]] #{index + 1} has no 'expr'")
        try:
            constraints.append(Constraint(str(entry["expr"])))
        except SpecError as exc:
            raise SpecError(f"[[constraint]] #{index + 1}: {exc}") from exc
    return constraints


def copy_spec_to_output(spec: SweepSpec) -> Path | None:
    """
    Copy the TOML definition into the output directory.

    A result set should carry its own definition, so that a later reader can see
    exactly how it was produced without searching for the original file.
    """
    if spec.source_path is None:
        return None

    spec.output_dir.mkdir(parents=True, exist_ok=True)
    destination = spec.output_dir / f"{spec.prefix}-sweep.toml"
    destination.write_bytes(spec.source_path.read_bytes())
    return destination


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #

def _toml_string(value: str) -> str:
    """
    Quote a string for TOML.

    Backslashes have to be escaped, which matters on Windows where every project
    path contains them. Writing `C:\\Program Files\\...` unescaped produces a file
    that parses to something different from what was written.
    """
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _toml_number(value: float) -> str:
    """Render a float so it round-trips without exponent surprises."""
    if float(value).is_integer():
        return str(int(value))
    return repr(float(value))


def _parameter_lines(param: ParameterSpec) -> list[str]:
    """
    Serialise one parameter.

    When the parameter was declared as a range and that range still regenerates
    exactly these values, the compact form is written back. Unrolling a linear or
    logarithmic sweep into a point list would turn a three-line declaration into
    hundreds of numbers, which makes the saved file unreadable and hides the
    intent.

    The `origin_is_faithful` check matters because a spec loaded and then edited
    in the GUI could carry an `origin` that no longer describes its values.
    Writing that back would silently change the sweep on the next load, so an
    unfaithful origin falls back to explicit points.
    """
    lines = ["[[parameter]]", f"name = {_toml_string(param.name)}"]

    if param.origin_is_faithful():
        origin = param.origin
        assert origin is not None  # guaranteed by origin_is_faithful

        lines.append(f"scale = {_toml_string(str(origin['scale']))}")
        lines.append(f"start = {_toml_number(float(origin['start']))}")
        lines.append(f"stop = {_toml_number(float(origin['stop']))}")

        if "step" in origin:
            lines.append(f"step = {_toml_number(float(origin['step']))}")
        if "count" in origin:
            lines.append(f"count = {int(origin['count'])}")

        return lines

    rendered = ", ".join(_toml_number(v) for v in param.values)
    lines.append(f"points = [{rendered}]")
    return lines


def to_toml(spec: SweepSpec) -> str:
    """
    Serialise a sweep specification as TOML text.

    This exists so the GUI can save what it has built and reload it later. The
    output is deliberately explicit — absolute paths and explicit point lists —
    so that what is written is exactly what will run.
    """
    lines = [
        "# Sweep definition written by CST Sweep Runner.",
        "# Relative paths resolve against this file's directory.",
        "",
        "[project]",
        f"path = {_toml_string(str(spec.project_path))}",
        "",
        "[output]",
        f"dir = {_toml_string(str(spec.output_dir))}",
        f"prefix = {_toml_string(spec.prefix)}",
        "",
        "[output.touchstone]",
        f"format = {_toml_string(spec.touchstone.format)}",
    ]

    # TOML has no null, so 0 is the sentinel for "use CST's own impedance".
    lines.append(f"ref_ohms = {_toml_number(spec.touchstone.ref_ohms)}")

    if spec.touchstone.terms:
        rendered = ", ".join(_toml_string(t) for t in spec.touchstone.terms)
        lines.append(f"terms = [{rendered}]")

    lines.append("")
    for index, param in enumerate(spec.parameters):
        if index:
            lines.append("")
        lines.extend(_parameter_lines(param))

    # Constants and constraints go last: they refer to the parameters above, so
    # reading the file top to bottom introduces every name before it is used.
    if spec.symbols.constants:
        lines.append("")
        lines.extend(_constant_lines(spec.symbols))

    for constraint in spec.constraints:
        lines.append("")
        lines.append("[[constraint]]")
        lines.append(f"expr = {_toml_string(constraint.expr)}")

    return "\n".join(lines) + "\n"


def _constant_lines(symbols: Symbols) -> list[str]:
    """
    Serialise `[constants]`, preserving declaration order.

    Numbers are written as numbers and expressions as strings, so a reload
    distinguishes a literal from a derived symbol and does not try to parse
    `0.4` as an expression.
    """
    lines = ["[constants]"]
    for name, value in symbols.constants.items():
        if isinstance(value, str):
            lines.append(f"{name} = {_toml_string(value)}")
        else:
            lines.append(f"{name} = {_toml_number(value)}")
    return lines


def save_spec(spec: SweepSpec, path: str | Path) -> Path:
    """Write a specification to a TOML file."""
    destination = Path(path)
    destination.write_text(to_toml(spec), encoding="utf-8")
    return destination
