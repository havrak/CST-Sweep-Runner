"""
Tests for sweep point generation, ordering and spec parsing.

These cover the parts of the package that are pure Python and numpy, so they run
anywhere. The CST-dependent code in `session.py` and `runner.py` needs a live
licence and is exercised by hand instead.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sweeprunner.spec import (
    ParameterSpec,
    SpecError,
    SweepSpec,
    TouchstoneSpec,
    _points_from_entry,
    parse_spec,
)


# --------------------------------------------------------------------------- #
# Point generation
# --------------------------------------------------------------------------- #

class TestPointGeneration:
    def test_explicit_points_used_verbatim(self):
        values, origin = _points_from_entry({"points": [1.0, 2.5, 3.0]})
        assert values.tolist() == [1.0, 2.5, 3.0]
        assert origin is None

    def test_linear_step_includes_stop_when_it_lands(self):
        values, origin = _points_from_entry(
            {"scale": "linear", "start": 2.0, "stop": 3.0, "step": 0.5})
        assert values.tolist() == [2.0, 2.5, 3.0]
        assert origin == {"scale": "linear", "start": 2.0, "stop": 3.0,
                          "step": 0.5}

    def test_linear_step_stops_below_stop(self):
        """An inexact step must not overshoot."""
        values, _ = _points_from_entry(
            {"scale": "linear", "start": 0.0, "stop": 1.0, "step": 0.3})
        assert values.tolist() == pytest.approx([0.0, 0.3, 0.6, 0.9])

    def test_linear_step_tolerates_float_error(self):
        """
        0.1 does not accumulate exactly, so a naive floor would drop the last
        point. The implementation allows a small tolerance.
        """
        values, _ = _points_from_entry(
            {"scale": "linear", "start": 0.0, "stop": 0.3, "step": 0.1})
        assert len(values) == 4
        assert values[-1] == pytest.approx(0.3)

    def test_linear_by_count(self):
        values, origin = _points_from_entry(
            {"scale": "linear", "start": 0.0, "stop": 1.0, "count": 3})
        assert values.tolist() == pytest.approx([0.0, 0.5, 1.0])
        assert origin == {"scale": "linear", "start": 0.0, "stop": 1.0,
                          "count": 3}

    def test_linear_count_one_gives_start(self):
        values, _ = _points_from_entry(
            {"scale": "linear", "start": 2.0, "stop": 5.0, "count": 1})
        assert values.tolist() == [2.0]

    def test_log_by_count(self):
        values, origin = _points_from_entry(
            {"scale": "log", "start": 1.0, "stop": 100.0, "count": 3})
        assert values.tolist() == pytest.approx([1.0, 10.0, 100.0])
        assert origin == {"scale": "log", "start": 1.0, "stop": 100.0,
                          "count": 3}

    def test_log_rejects_step(self):
        """
        Equal steps in log space are not equal steps in linear space, so a `step`
        on a log scale is ambiguous and must be refused rather than guessed.
        """
        with pytest.raises(SpecError, match="needs 'count'"):
            _points_from_entry(
                {"scale": "log", "start": 1.0, "stop": 10.0, "step": 1.0})

    def test_log_rejects_non_positive_start(self):
        with pytest.raises(SpecError, match="positive"):
            _points_from_entry(
                {"scale": "log", "start": 0.0, "stop": 10.0, "count": 5})

    def test_missing_start_raises(self):
        with pytest.raises(SpecError, match="start"):
            _points_from_entry({"scale": "linear", "stop": 1.0, "step": 0.1})

    def test_unknown_scale_raises(self):
        with pytest.raises(SpecError, match="unknown scale"):
            _points_from_entry(
                {"scale": "quadratic", "start": 0.0, "stop": 1.0, "count": 3})


# --------------------------------------------------------------------------- #
# Parameter validation
# --------------------------------------------------------------------------- #

class TestParameterSpec:
    def test_rejects_empty(self):
        with pytest.raises(SpecError, match="no points"):
            ParameterSpec(name="a", values=np.array([]))

    def test_rejects_duplicates(self):
        with pytest.raises(SpecError, match="duplicate"):
            ParameterSpec(name="a", values=np.array([1.0, 1.0, 2.0]))

    def test_rejects_non_finite(self):
        with pytest.raises(SpecError, match="non-finite"):
            ParameterSpec(name="a", values=np.array([1.0, np.nan]))

    def test_len(self):
        assert len(ParameterSpec("a", np.arange(5.0))) == 5


# --------------------------------------------------------------------------- #
# Ordering
# --------------------------------------------------------------------------- #

class TestOrdering:
    @staticmethod
    def _spec(parameters: list[ParameterSpec]) -> SweepSpec:
        return SweepSpec(
            project_path=Path("p.cst"),
            output_dir=Path("out"),
            prefix="t",
            parameters=parameters,
        )

    def test_first_parameter_varies_fastest(self):
        """
        The first declared parameter changes on every consecutive run, and the
        last changes only once the others are exhausted. This is what puts `a`
        innermost and the geometry parameters outside it.
        """
        spec = self._spec([
            ParameterSpec("a", np.array([1.0, 2.0])),
            ParameterSpec("H", np.array([10.0, 20.0, 30.0])),
        ])

        combos = list(spec.combinations())
        assert [c[0] for c in combos] == [1, 2, 3, 4, 5, 6]
        assert [c[1]["a"] for c in combos] == [1.0, 2.0, 1.0, 2.0, 1.0, 2.0]
        assert [c[1]["H"] for c in combos] == [10.0, 10.0, 20.0, 20.0, 30.0, 30.0]

    def test_run_ids_start_at_one(self):
        """Run IDs must match the `RunID_<id>` convention of the existing data."""
        spec = self._spec([ParameterSpec("a", np.array([1.0, 2.0]))])
        assert [rid for rid, _ in spec.combinations()] == [1, 2]

    def test_total_runs(self):
        spec = self._spec([
            ParameterSpec("a", np.arange(4.0)),
            ParameterSpec("b", np.arange(3.0)),
            ParameterSpec("c", np.arange(2.0)),
        ])
        assert spec.total_runs == 24

    def test_values_are_floats(self):
        """Values must be plain floats, not numpy scalars, for TOML and CSV."""
        spec = self._spec([ParameterSpec("a", np.array([1, 2]))])
        _, values = next(spec.combinations())
        assert isinstance(values["a"], float)

    def test_duplicate_names_rejected(self):
        with pytest.raises(SpecError, match="duplicate parameter names"):
            self._spec([
                ParameterSpec("a", np.array([1.0])),
                ParameterSpec("a", np.array([2.0])),
            ])

    def test_empty_spec_rejected(self):
        with pytest.raises(SpecError, match="at least one"):
            self._spec([])


# --------------------------------------------------------------------------- #
# Spec file parsing
# --------------------------------------------------------------------------- #

MINIMAL = """
[project]
path = "proj.cst"

[output]
dir = "out"
prefix = "TEST"

[[parameter]]
name = "a"
points = [1.0, 2.0]
"""


class TestSpecParsing:
    def test_minimal_spec(self, tmp_path: Path):
        path = tmp_path / "sweep.toml"
        path.write_text(MINIMAL, encoding="utf-8")

        spec = parse_spec(path)
        assert spec.prefix == "TEST"
        assert spec.total_runs == 2
        assert spec.parameter_names() == ["a"]

    def test_relative_paths_resolve_against_spec_dir(self, tmp_path: Path):
        """
        A spec must be movable with its project, so relative paths resolve
        against the spec file rather than the working directory.
        """
        path = tmp_path / "sweep.toml"
        path.write_text(MINIMAL, encoding="utf-8")

        spec = parse_spec(path)
        assert spec.project_path == (tmp_path / "proj.cst").resolve()
        assert spec.output_dir == (tmp_path / "out").resolve()

    def test_absolute_paths_kept(self, tmp_path: Path):
        target = tmp_path / "elsewhere" / "proj.cst"
        path = tmp_path / "sweep.toml"
        path.write_text(
            MINIMAL.replace('"proj.cst"', f'"{target.as_posix()}"'),
            encoding="utf-8",
        )
        spec = parse_spec(path)
        assert spec.project_path == target.resolve()

    def test_touchstone_defaults(self, tmp_path: Path):
        path = tmp_path / "sweep.toml"
        path.write_text(MINIMAL, encoding="utf-8")
        spec = parse_spec(path)

        assert spec.touchstone.discovers_terms
        assert spec.touchstone.format == "MA"
        assert spec.touchstone.ref_ohms == 0.0
        assert not spec.touchstone.renormalises

    def test_touchstone_overrides(self, tmp_path: Path):
        path = tmp_path / "sweep.toml"
        path.write_text(
            MINIMAL + """
[output.touchstone]
format = "RI"
ref_ohms = 50.0
terms = ["SZmax(1),Zmax(1)", "SZmax(2),Zmax(1)"]
""",
            encoding="utf-8",
        )
        spec = parse_spec(path)

        assert spec.touchstone.format == "RI"
        assert spec.touchstone.ref_ohms == 50.0
        assert not spec.touchstone.discovers_terms
        assert spec.touchstone.terms[0] == "SZmax(1),Zmax(1)"

    def test_missing_parameter_table_raises(self, tmp_path: Path):
        path = tmp_path / "bad.toml"
        path.write_text(
            '[project]\npath = "p.cst"\n\n[output]\ndir = "out"\n',
            encoding="utf-8",
        )
        with pytest.raises(SpecError, match="at least one"):
            parse_spec(path)

    def test_missing_project_path_raises(self, tmp_path: Path):
        path = tmp_path / "bad.toml"
        path.write_text(
            '[output]\ndir = "out"\n\n[[parameter]]\nname="a"\npoints=[1.0]\n',
            encoding="utf-8",
        )
        with pytest.raises(SpecError, match="path"):
            parse_spec(path)

    def test_missing_output_dir_raises(self, tmp_path: Path):
        path = tmp_path / "bad.toml"
        path.write_text(
            '[project]\npath="p.cst"\n\n[[parameter]]\nname="a"\npoints=[1.0]\n',
            encoding="utf-8",
        )
        with pytest.raises(SpecError, match="dir"):
            parse_spec(path)

    def test_parameter_error_names_the_parameter(self, tmp_path: Path):
        """A bad parameter must be identified in the message, not just reported."""
        path = tmp_path / "bad.toml"
        path.write_text(
            MINIMAL + """
[[parameter]]
name = "H_pillar"
scale = "log"
start = 0.0
stop = 5.0
count = 3
""",
            encoding="utf-8",
        )
        with pytest.raises(SpecError, match="H_pillar"):
            parse_spec(path)

    def test_spec_copied_into_output(self, tmp_path: Path):
        """A result set should carry its own definition."""
        from sweeprunner.spec import copy_spec_to_output

        path = tmp_path / "sweep.toml"
        path.write_text(MINIMAL, encoding="utf-8")
        spec = parse_spec(path)

        copied = copy_spec_to_output(spec)
        assert copied is not None
        assert copied.is_file()
        assert copied.name == "TEST-sweep.toml"
        assert copied.read_text(encoding="utf-8") == MINIMAL


class TestTouchstoneSpec:
    def test_discovers_by_default(self):
        assert TouchstoneSpec().discovers_terms

    def test_explicit_terms_disable_discovery(self):
        assert not TouchstoneSpec(terms=["SZmax(1),Zmax(1)"]).discovers_terms

    def test_format_is_case_insensitive(self):
        assert TouchstoneSpec(format="ma").format == "MA"

    def test_unknown_format_rejected(self):
        with pytest.raises(SpecError, match="unknown Touchstone format"):
            TouchstoneSpec(format="XX")

    def test_negative_impedance_rejected(self):
        with pytest.raises(SpecError, match="zero"):
            TouchstoneSpec(ref_ohms=-1.0)

    def test_zero_means_cst_default(self):
        """TOML has no null, so 0 is the sentinel for 'use CST's own value'."""
        spec = TouchstoneSpec(ref_ohms=0.0)
        assert not spec.renormalises

    def test_positive_impedance_renormalises(self):
        assert TouchstoneSpec(ref_ohms=50.0).renormalises
