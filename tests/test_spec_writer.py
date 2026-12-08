"""
Tests for serialising a sweep specification back to TOML.

Round-tripping matters because the GUI saves what it has built and reloads it
later, so anything lost in the write is lost silently.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sweeprunner.spec import (
    ParameterSpec,
    SweepSpec,
    TouchstoneSpec,
    parse_spec,
    save_spec,
    to_toml,
)


def _spec(tmp_path: Path, **overrides) -> SweepSpec:
    defaults = dict(
        project_path=tmp_path / "proj.cst",
        output_dir=tmp_path / "out",
        prefix="TEST",
        parameters=[
            ParameterSpec("a", np.array([0.4, 0.6, 0.8])),
            ParameterSpec("H_pillar", np.array([2.2, 3.0])),
        ],
    )
    defaults.update(overrides)
    return SweepSpec(**defaults)


class TestRoundTrip:
    def test_survives_write_and_parse(self, tmp_path: Path):
        """The core requirement: what is saved is what comes back."""
        original = _spec(tmp_path)
        path = tmp_path / "sweep.toml"
        save_spec(original, path)

        reloaded = parse_spec(path)

        assert reloaded.project_path == original.project_path
        assert reloaded.output_dir == original.output_dir
        assert reloaded.prefix == original.prefix
        assert reloaded.parameter_names() == original.parameter_names()
        assert reloaded.total_runs == original.total_runs

    def test_point_values_preserved(self, tmp_path: Path):
        original = _spec(tmp_path)
        path = tmp_path / "sweep.toml"
        save_spec(original, path)

        reloaded = parse_spec(path)
        for before, after in zip(original.parameters, reloaded.parameters):
            assert after.values.tolist() == pytest.approx(before.values.tolist())

    def test_awkward_floats_round_trip(self, tmp_path: Path):
        """
        Values that do not print tidily must still come back exactly. A naive
        step-based range would not guarantee this, which is why the writer emits
        explicit point lists.
        """
        values = np.array([0.1 + 0.2, 1 / 3, 1e-3, 1234.5678])
        original = _spec(
            tmp_path, parameters=[ParameterSpec("a", values)])
        path = tmp_path / "sweep.toml"
        save_spec(original, path)

        reloaded = parse_spec(path)
        assert reloaded.parameters[0].values.tolist() == pytest.approx(
            values.tolist(), rel=1e-12)


class TestTomlQuoting:
    def test_windows_backslashes_escaped(self, tmp_path: Path):
        """
        A Windows path written unescaped would parse to something different from
        what was written, silently pointing the sweep at the wrong project.
        """
        spec = _spec(
            tmp_path,
            project_path=Path(r"C:\Program Files\CST Studio Suite 2026\p.cst"),
        )
        text = to_toml(spec)
        assert "\\\\" in text

        # And it must survive a real parse.
        path = tmp_path / "sweep.toml"
        save_spec(spec, path)
        reloaded = parse_spec(path)
        assert reloaded.project_path == Path(
            r"C:\Program Files\CST Studio Suite 2026\p.cst")

    def test_quotes_escaped(self, tmp_path: Path):
        spec = _spec(tmp_path, prefix='weird"prefix')
        path = tmp_path / "sweep.toml"
        save_spec(spec, path)
        assert parse_spec(path).prefix == 'weird"prefix'


class TestTouchstoneSection:
    def test_defaults_written(self, tmp_path: Path):
        text = to_toml(_spec(tmp_path))
        assert "format = \"MA\"" in text
        # TOML has no null, so 0 is the sentinel for "CST's own impedance".
        assert "ref_ohms = 0" in text
        assert "null" not in text
        # No explicit terms: discovery is the default.
        assert "terms =" not in text

    def test_ref_ohms_written(self, tmp_path: Path):
        spec = _spec(tmp_path, touchstone=TouchstoneSpec(ref_ohms=50.0))
        path = tmp_path / "sweep.toml"
        save_spec(spec, path)

        reloaded = parse_spec(path)
        assert reloaded.touchstone.ref_ohms == 50.0
        assert reloaded.touchstone.discovers_terms

    def test_explicit_terms_written(self, tmp_path: Path):
        spec = _spec(tmp_path, touchstone=TouchstoneSpec(
            terms=["SZmax(1),Zmax(1)", "SZmax(2),Zmax(1)"]))
        path = tmp_path / "sweep.toml"
        save_spec(spec, path)

        reloaded = parse_spec(path)
        assert reloaded.touchstone.terms == [
            "SZmax(1),Zmax(1)", "SZmax(2),Zmax(1)"]
        assert not reloaded.touchstone.discovers_terms


class TestOrderingPreserved:
    def test_parameter_order_survives(self, tmp_path: Path):
        """
        Ordering is the sweep's meaning: the first parameter varies fastest. If
        the writer reordered them, a reloaded spec would sweep differently.
        """
        spec = _spec(tmp_path, parameters=[
            ParameterSpec("a", np.array([1.0, 2.0])),
            ParameterSpec("H", np.array([10.0, 20.0])),
            ParameterSpec("ratio", np.array([1.0, 2.0])),
        ])
        path = tmp_path / "sweep.toml"
        save_spec(spec, path)

        reloaded = parse_spec(path)
        assert reloaded.parameter_names() == ["a", "H", "ratio"]

        # And the iteration order is identical.
        assert ([c[1]["a"] for c in reloaded.combinations()]
                == [c[1]["a"] for c in spec.combinations()])


class TestRangeFormPreserved:
    """
    A linear or logarithmic range must be written back as a range, not unrolled.

    Unrolling turns a three-line declaration into hundreds of numbers, which
    makes the saved file unreadable and hides the intent. The compact form is
    only used when it still regenerates the same values.
    """

    def _range_spec(self, tmp_path: Path) -> SweepSpec:
        text = """
[project]
path = "p.cst"

[output]
dir = "out"
prefix = "T"

[[parameter]]
name = "H"
scale = "linear"
start = 2.2
stop = 5.4
step = 0.4
"""
        source = tmp_path / "in.toml"
        source.write_text(text, encoding="utf-8")
        return parse_spec(source)

    def test_linear_range_written_as_range(self, tmp_path: Path):
        spec = self._range_spec(tmp_path)
        out = to_toml(spec)

        assert "scale = \"linear\"" in out
        assert "start = 2.2" in out
        assert "stop = 5.4" in out
        assert "step = 0.4" in out
        assert "points = [" not in out

    def test_linear_range_round_trips_identically(self, tmp_path: Path):
        spec = self._range_spec(tmp_path)
        path = tmp_path / "out.toml"
        save_spec(spec, path)

        reloaded = parse_spec(path)
        assert reloaded.parameters[0].values.tolist() == pytest.approx(
            spec.parameters[0].values.tolist())

    def test_log_range_written_as_range(self, tmp_path: Path):
        text = """
[project]
path = "p.cst"

[output]
dir = "out"

[[parameter]]
name = "infill"
scale = "log"
start = 0.01
stop = 1.0
count = 12
"""
        source = tmp_path / "in.toml"
        source.write_text(text, encoding="utf-8")
        spec = parse_spec(source)

        out = to_toml(spec)
        assert "scale = \"log\"" in out
        assert "count = 12" in out
        assert "points = [" not in out

        path = tmp_path / "out.toml"
        save_spec(spec, path)
        reloaded = parse_spec(path)
        assert reloaded.parameters[0].values.tolist() == pytest.approx(
            spec.parameters[0].values.tolist())

    def test_edited_values_fall_back_to_points(self, tmp_path: Path):
        """
        A spec loaded and then edited could keep an `origin` that no longer
        describes its values. Writing that back would silently change the sweep
        on reload, so the writer must notice and unroll instead.
        """
        spec = self._range_spec(tmp_path)
        edited = ParameterSpec(
            name="H",
            values=np.array([3.0, 4.0]),      # no longer the parsed range
            origin=spec.parameters[0].origin,
        )
        edited_spec = _spec(tmp_path, parameters=[edited])

        out = to_toml(edited_spec)
        assert "points = [3, 4]" in out
        assert "scale =" not in out

    def test_explicit_points_stay_points(self, tmp_path: Path):
        spec = _spec(tmp_path)
        out = to_toml(spec)
        assert "points = [" in out
        assert "scale =" not in out
