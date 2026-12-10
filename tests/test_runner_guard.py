"""
Tests for the guard that stops a sweep from overwriting earlier results.

Run IDs always restart at 1 and the navigator CSV is opened for writing, so a
second sweep into the same output directory replaces the first one run by run.
Nothing about that is visible until the files are gone, so the condition is
detected before the first solve and the caller has to opt in.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sweeprunner.errors import SpecError
from sweeprunner.runner import existing_results, run_sweep
from sweeprunner.spec import ParameterSpec, SweepSpec


def _spec(output_dir: Path, prefix: str = "TEST") -> SweepSpec:
    """A one-parameter sweep, enough to exercise the guard."""
    return SweepSpec(
        project_path=Path("unused.cst"),
        output_dir=output_dir,
        prefix=prefix,
        parameters=[ParameterSpec("a", np.array([1.0, 1.5]))],
    )


class TestExistingResults:
    def test_missing_directory_is_empty(self, tmp_path: Path):
        """A sweep into a directory that does not exist yet has nothing to lose."""
        assert existing_results(_spec(tmp_path / "not_yet")) == []

    def test_empty_directory_is_empty(self, tmp_path: Path):
        assert existing_results(_spec(tmp_path)) == []

    def test_navigator_alone_counts(self, tmp_path: Path):
        """The CSV is rewritten from scratch, so it is a conflict on its own."""
        (tmp_path / "result_navigator.csv").write_text("", encoding="utf-8")
        found = existing_results(_spec(tmp_path))
        assert [p.name for p in found] == ["result_navigator.csv"]

    def test_run_files_of_this_prefix_count(self, tmp_path: Path):
        (tmp_path / "TEST-RunID_0001.s2p").write_text("", encoding="utf-8")
        (tmp_path / "TEST-RunID_0002.s2p").write_text("", encoding="utf-8")
        found = existing_results(_spec(tmp_path))
        assert [p.name for p in found] == [
            "TEST-RunID_0001.s2p", "TEST-RunID_0002.s2p"]

    def test_other_prefix_is_ignored(self, tmp_path: Path):
        """
        Results from a different prefix are not touched by this spec's writer,
        so refusing to run would be a false alarm.
        """
        (tmp_path / "OTHER-RunID_0001.s2p").write_text("", encoding="utf-8")
        assert existing_results(_spec(tmp_path)) == []


class TestRunSweepRefuses:
    def test_raises_before_touching_cst(self, tmp_path: Path):
        """
        The guard runs before the CST session is opened, so the failure is
        immediate and costs no licence time.
        """
        (tmp_path / "TEST-RunID_0001.s2p").write_text("", encoding="utf-8")
        with pytest.raises(SpecError, match="overwrite"):
            run_sweep(_spec(tmp_path), progress=None)

    def test_error_names_the_conflict(self, tmp_path: Path):
        (tmp_path / "TEST-RunID_0007.s2p").write_text("", encoding="utf-8")
        with pytest.raises(SpecError) as info:
            run_sweep(_spec(tmp_path), progress=None)
        message = str(info.value)
        assert "TEST-RunID_0007.s2p" in message
        assert "1 result file" in message

    def test_overwrite_bypasses_the_guard(self, tmp_path: Path):
        """
        `overwrite=True` must not raise. The sweep then fails later for want of
        a CST installation, which is a different error and proves the guard was
        passed.
        """
        (tmp_path / "TEST-RunID_0001.s2p").write_text("", encoding="utf-8")
        with pytest.raises(Exception) as info:
            run_sweep(_spec(tmp_path), progress=None, overwrite=True)
        assert not isinstance(info.value, SpecError)
