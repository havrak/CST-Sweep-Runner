"""
Tests for result-tree filtering.

The case that prompted these: CST writes S-parameters twice when adaptive meshing
is on, once per mesh pass under `Adaptive Meshing\\f=<freq>\\` and once as the
final result set. Returning both makes a two-port network look like a sixteen-port
one, and picking the adaptive set gives three frequencies instead of the sweep.
"""

from __future__ import annotations

import pytest

from sweeprunner.session import (
    _is_adaptive_pass,
    _looks_like_s_parameter,
)


# Real paths, as CST emits them.
FINAL = [
    r"1D Results\S-Parameters\SZmax(1),Zmax(1)",
    r"1D Results\S-Parameters\SZmax(1),Zmax(2)",
    r"1D Results\S-Parameters\SZmax(2),Zmax(1)",
    r"1D Results\S-Parameters\SZmax(2),Zmax(2)",
]

ADAPTIVE = [
    rf"1D Results\Adaptive Meshing\f={f}\S-Parameters\SZmax({i}),Zmax({j})"
    for f in ("29.5", "30", "30.5")
    for j in (1, 2)
    for i in (1, 2)
]


class TestSDetection:
    @pytest.mark.parametrize("item", FINAL)
    def test_final_items_detected(self, item):
        assert _looks_like_s_parameter(item)

    @pytest.mark.parametrize("item", ADAPTIVE)
    def test_adaptive_items_also_look_like_s_parameters(self, item):
        """They match the S-parameter pattern; the adaptive check excludes them."""
        assert _looks_like_s_parameter(item)

    def test_plain_waveguide_naming(self):
        assert _looks_like_s_parameter(r"1D Results\S-Parameters\S1,2")

    def test_non_s_parameter_rejected(self):
        assert not _looks_like_s_parameter(r"1D Results\Power\Power (f=30)")

    def test_adaptive_not_confused_with_final(self):
        assert not any(_is_adaptive_pass(item) for item in FINAL)


class TestAdaptiveDetection:
    @pytest.mark.parametrize("item", ADAPTIVE)
    def test_adaptive_items_flagged(self, item):
        assert _is_adaptive_pass(item)

    @pytest.mark.parametrize("item", FINAL)
    def test_final_items_not_flagged(self, item):
        assert not _is_adaptive_pass(item)

    def test_case_insensitive(self):
        assert _is_adaptive_pass(
            r"1D Results\adaptive meshing\f=30\S-Parameters\SZmax(1),Zmax(1)")

    def test_forward_slashes(self):
        assert _is_adaptive_pass(
            "1D Results/Adaptive Meshing/f=30/S-Parameters/SZmax(1),Zmax(1)")


class TestCombinedFilter:
    def test_excludes_all_adaptive_entries(self):
        """
        The full tree from the failing run: 16 S-parameter items of which 12 are
        adaptive passes. Exactly 4 must survive.
        """
        everything = FINAL + ADAPTIVE

        candidates = [i for i in everything if _looks_like_s_parameter(i)]
        final = [i for i in candidates if not _is_adaptive_pass(i)]

        assert len(candidates) == 16
        assert len(final) == 4
        assert set(final) == set(FINAL)

    def test_two_port_count_matches(self):
        """The surviving set must be a complete 2x2, so order_terms accepts it."""
        everything = FINAL + ADAPTIVE
        final = [i for i in everything
                 if _looks_like_s_parameter(i) and not _is_adaptive_pass(i)]

        # 4 items for a 2-port network.
        assert len(final) == 2 * 2
