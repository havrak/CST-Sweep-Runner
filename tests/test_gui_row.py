"""
Tests for the GUI's parameter row, without opening a window.

`ParameterRow.to_spec()` and `_row_from_spec()` are the two functions that decide
whether a saved spec keeps its compact range form or gets unrolled into a point
list. They are pure logic, so they can be tested without tkinter.
"""

from __future__ import annotations

import numpy as np
import pytest

from interfaces.rows import ParameterRow, row_from_spec
from sweeprunner.spec import ParameterSpec, SpecError


class TestRowToSpec:
    def test_points_mode(self):
        row = ParameterRow(name="a", mode="points", points="1.0, 2.0 3.0")
        spec = row.to_spec()

        assert spec.values.tolist() == [1.0, 2.0, 3.0]
        assert spec.origin is None

    def test_linear_step_records_origin(self):
        """
        The declaration is carried into the spec, which is what lets a save write
        the range back instead of unrolling it.
        """
        row = ParameterRow(name="H", mode="linear", start="2.2", stop="3.4",
                           step="0.4")
        spec = row.to_spec()

        assert spec.values.tolist() == pytest.approx([2.2, 2.6, 3.0, 3.4])
        assert spec.origin == {"scale": "linear", "start": 2.2, "stop": 3.4,
                               "step": 0.4}
        assert spec.origin_is_faithful()

    def test_linear_count_records_origin(self):
        row = ParameterRow(name="a", mode="linear", start="0", stop="1",
                           count="3")
        spec = row.to_spec()

        assert spec.values.tolist() == pytest.approx([0.0, 0.5, 1.0])
        assert spec.origin["count"] == 3
        assert spec.origin_is_faithful()

    def test_log_records_origin(self):
        row = ParameterRow(name="infill", mode="log", start="0.01", stop="1.0",
                           count="5")
        spec = row.to_spec()

        assert spec.origin == {"scale": "log", "start": 0.01, "stop": 1.0,
                               "count": 5}
        assert spec.origin_is_faithful()

    def test_missing_name_raises(self):
        with pytest.raises(SpecError, match="no name"):
            ParameterRow(mode="linear", start="0", stop="1",
                         step="0.1").to_spec()

    def test_linear_needs_step_or_count(self):
        with pytest.raises(SpecError, match="step or count"):
            ParameterRow(name="a", mode="linear", start="0", stop="1").to_spec()

    def test_log_needs_count(self):
        with pytest.raises(SpecError, match="needs a count"):
            ParameterRow(name="a", mode="log", start="1", stop="10").to_spec()


class TestSpecToRow:
    def test_range_restored_as_range(self):
        """
        Loading must not flatten a range. If it did, the next save would unroll
        it into a point list and the file would become unreadable.
        """
        spec = ParameterSpec(
            name="H", values=np.array([2.2, 2.6, 3.0]),
            origin={"scale": "linear", "start": 2.2, "stop": 3.0, "step": 0.4})

        row = _row_from_spec(spec)
        assert row.mode == "linear"
        assert row.start == "2.2"
        assert row.stop == "3.0"
        assert row.step == "0.4"
        assert row.count == ""

    def test_log_restored_as_log(self):
        spec = ParameterSpec(
            name="infill", values=np.geomspace(0.01, 1.0, 5),
            origin={"scale": "log", "start": 0.01, "stop": 1.0, "count": 5})

        row = _row_from_spec(spec)
        assert row.mode == "log"
        assert row.count == "5"
        assert row.step == ""

    def test_points_restored_as_points(self):
        spec = ParameterSpec(name="a", values=np.array([1.0, 2.0, 3.0]))
        row = _row_from_spec(spec)

        assert row.mode == "points"
        assert row.points == "1 2 3"


class TestRoundTrip:
    """
    Row -> spec -> row must preserve the declaration.

    This is the property that matters for the GUI: loading a file, changing
    nothing, and saving again must produce the same file.
    """

    @pytest.mark.parametrize("row", [
        ParameterRow(name="H", mode="linear", start="2.2", stop="5.4", step="0.4"),
        ParameterRow(name="a", mode="linear", start="0", stop="1", count="11"),
        ParameterRow(name="infill", mode="log", start="0.01", stop="1", count="7"),
        ParameterRow(name="ratio", mode="points", points="1.0 1.2 1.4"),
    ])
    def test_declaration_survives(self, row):
        spec = row.to_spec()
        restored = _row_from_spec(spec)

        assert restored.name == row.name
        assert restored.mode == row.mode
        assert restored.start == row.start
        assert restored.stop == row.stop
        assert restored.step == row.step
        assert restored.count == row.count

        # And the values regenerate identically.
        again = restored.to_spec()
        assert again.values.tolist() == pytest.approx(spec.values.tolist())
