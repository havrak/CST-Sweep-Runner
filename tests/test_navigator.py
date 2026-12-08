"""
Tests for the result-navigator CSV writer.

The format must match what the data processor already reads: a run-id column,
then one column per swept parameter, tab separated with every value quoted.
Reproducing it exactly is what lets the existing reader consume a new sweep
without changes.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from sweeprunner.runner import NavigatorWriter


def _read_back(path: Path) -> list[list[str]]:
    """Read the file the way the data processor does: tab separated, quoted."""
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return [row for row in csv.reader(fh, delimiter="\t", quotechar='"')]


class TestNavigatorWriter:
    def test_header_has_run_id_first(self, tmp_path: Path):
        path = tmp_path / "result_navigator.csv"
        with NavigatorWriter(path, ["a", "H_pillar"]):
            pass

        rows = _read_back(path)
        assert rows[0] == [" 3D Run ID", "a", "H_pillar"]

    def test_rows_follow_header_order(self, tmp_path: Path):
        path = tmp_path / "result_navigator.csv"
        with NavigatorWriter(path, ["a", "H_pillar"]) as nav:
            nav.append(1, {"a": 1.5, "H_pillar": 3.8})
            nav.append(2, {"a": 2.0, "H_pillar": 4.2})

        rows = _read_back(path)
        assert rows[1] == ["1", "1.5", "3.8"]
        assert rows[2] == ["2", "2", "4.2"]

    def test_order_of_values_dict_does_not_matter(self, tmp_path: Path):
        """Columns follow the declared parameter order, not dict insertion."""
        path = tmp_path / "result_navigator.csv"
        with NavigatorWriter(path, ["a", "H_pillar"]) as nav:
            nav.append(1, {"H_pillar": 3.8, "a": 1.5})

        assert _read_back(path)[1] == ["1", "1.5", "3.8"]

    def test_missing_parameter_written_as_nan(self, tmp_path: Path):
        path = tmp_path / "result_navigator.csv"
        with NavigatorWriter(path, ["a", "H_pillar"]) as nav:
            nav.append(1, {"a": 1.5})

        assert _read_back(path)[1] == ["1", "1.5", "nan"]

    def test_flushed_after_each_row(self, tmp_path: Path):
        """
        A crash mid-sweep must leave a valid partial file, so each row is
        flushed rather than buffered.
        """
        path = tmp_path / "result_navigator.csv"
        nav = NavigatorWriter(path, ["a"])
        try:
            nav.append(1, {"a": 1.0})
            # Read without closing: the row must already be on disk.
            assert _read_back(path)[1] == ["1", "1"]
        finally:
            nav.close()

    def test_values_use_compact_formatting(self, tmp_path: Path):
        """Integer-valued floats should not be written as 1.000000."""
        path = tmp_path / "result_navigator.csv"
        with NavigatorWriter(path, ["a"]) as nav:
            nav.append(1, {"a": 2.0})

        assert _read_back(path)[1] == ["1", "2"]
