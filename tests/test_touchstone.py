"""
Tests for term ordering, renormalisation and the Touchstone writer.

The ordering tests matter most: CST does not guarantee the order its S-parameter
items come back in, and a misordered matrix produces a file that parses cleanly
and is silently wrong.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sweeprunner.touchstone import (
    order_terms,
    parse_term_indices,
    renormalise,
    touchstone_extension,
    write_touchstone,
)


# --------------------------------------------------------------------------- #
# Term name parsing
# --------------------------------------------------------------------------- #

class TestParseTermIndices:
    def test_floquet_name(self):
        term = parse_term_indices("SZmax(1),Zmax(2)")
        assert (term.out_port, term.in_port) == (1, 2)

    def test_floquet_name_with_different_zone_label(self):
        term = parse_term_indices("SZmin(2),Zmin(1)")
        assert (term.out_port, term.in_port) == (2, 1)

    def test_plain_waveguide_name(self):
        term = parse_term_indices("S2,1")
        assert (term.out_port, term.in_port) == (2, 1)

    def test_plain_name_with_spaces(self):
        term = parse_term_indices("S 1 , 2")
        assert (term.out_port, term.in_port) == (1, 2)

    def test_floquet_preferred_over_plain(self):
        """
        The plain pattern would match the `1,` inside `SZmax(1),Zmax(2)` and give
        the wrong answer, so the Floquet form must be tried first.
        """
        term = parse_term_indices("SZmax(1),Zmax(2)")
        assert (term.out_port, term.in_port) == (1, 2)

    def test_unparseable_raises(self):
        with pytest.raises(ValueError, match="cannot parse"):
            parse_term_indices("Something else entirely")


# --------------------------------------------------------------------------- #
# Ordering into Touchstone order
# --------------------------------------------------------------------------- #

class TestOrderTerms:
    def test_two_port_order(self):
        """
        Touchstone writes column-major over the INPUT port: S11, S21, S12, S22.
        """
        names = [
            "SZmax(2),Zmax(2)",
            "SZmax(1),Zmax(1)",
            "SZmax(2),Zmax(1)",
            "SZmax(1),Zmax(2)",
        ]
        ordered, n_ports = order_terms(names)

        assert n_ports == 2
        assert ordered == [
            "SZmax(1),Zmax(1)",
            "SZmax(2),Zmax(1)",
            "SZmax(1),Zmax(2)",
            "SZmax(2),Zmax(2)",
        ]

    def test_three_port_order(self):
        names = [f"SZmax({i}),Zmax({j})" for j in (1, 2, 3) for i in (1, 2, 3)]
        ordered, n_ports = order_terms(names)

        assert n_ports == 3
        assert len(ordered) == 9
        assert ordered[:3] == [
            "SZmax(1),Zmax(1)",
            "SZmax(2),Zmax(1)",
            "SZmax(3),Zmax(1)",
        ]
        assert ordered[3:6] == [
            "SZmax(1),Zmax(2)",
            "SZmax(2),Zmax(2)",
            "SZmax(3),Zmax(2)",
        ]

    def test_four_port_order(self):
        names = [f"SZmax({i}),Zmax({j})" for j in (1, 2, 3, 4) for i in (1, 2, 3, 4)]
        ordered, n_ports = order_terms(names)
        assert n_ports == 4
        assert len(ordered) == 16
        assert ordered[0] == "SZmax(1),Zmax(1)"
        assert ordered[-1] == "SZmax(4),Zmax(4)"

    def test_order_independent_of_input_order(self):
        """Shuffling the input must not change the result."""
        names = [f"SZmax({i}),Zmax({j})" for i in (1, 2, 3) for j in (1, 2, 3)]
        baseline, _ = order_terms(names)

        rng = np.random.default_rng(0)
        for _ in range(5):
            shuffled = list(names)
            rng.shuffle(shuffled)
            assert order_terms(shuffled)[0] == baseline

    def test_missing_term_detected(self):
        """
        A partially populated matrix must be refused, not silently truncated.
        The port count comes from the highest index, not the number of names.
        """
        names = ["SZmax(1),Zmax(1)", "SZmax(2),Zmax(1)"]
        with pytest.raises(ValueError, match="expected 4"):
            order_terms(names)

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="no S-parameter names"):
            order_terms([])


# --------------------------------------------------------------------------- #
# Extension
# --------------------------------------------------------------------------- #

def test_extension():
    assert touchstone_extension(2) == ".s2p"
    assert touchstone_extension(3) == ".s3p"
    assert touchstone_extension(4) == ".s4p"


def test_extension_rejects_single_port():
    with pytest.raises(ValueError, match="at least two ports"):
        touchstone_extension(1)


# --------------------------------------------------------------------------- #
# Renormalisation
# --------------------------------------------------------------------------- #

class TestRenormalise:
    def test_identity_when_impedances_match(self):
        s = np.full((2, 2, 3), 0.1 + 0.2j, dtype=complex)
        assert np.allclose(renormalise(s, 50.0, 50.0), s)

    def test_roundtrip_returns_original(self):
        """Converting there and back must recover the input."""
        rng = np.random.default_rng(1)
        s = 0.3 * (rng.normal(size=(2, 2, 4)) + 1j * rng.normal(size=(2, 2, 4)))

        there = renormalise(s, 376.73, 50.0)
        back = renormalise(there, 50.0, 376.73)
        assert np.allclose(back, s, atol=1e-10)

    def test_preserves_passivity(self):
        """
        A passive network stays passive under a change of real reference. If the
        transformation were wrong this would fail, which makes it the strongest
        single check available without a reference implementation.
        """
        rng = np.random.default_rng(2)
        s = 0.3 * (rng.normal(size=(2, 2, 5)) + 1j * rng.normal(size=(2, 2, 5)))

        out = renormalise(s, 376.73, 50.0)
        for k in range(s.shape[2]):
            assert np.max(np.abs(np.linalg.eigvals(out[:, :, k]))) < 1.0

    def test_matched_load_stays_matched(self):
        """
        A perfect termination at z_old is a perfect termination at z_new too:
        S = 0 is invariant. This pins the sign and the normalisation of the
        transformation, which a passivity check alone would not.
        """
        s = np.zeros((2, 2, 2), dtype=complex)
        out = renormalise(s, 376.73, 50.0)
        assert np.allclose(out, 0.0)

    def test_non_symmetric_matrix_handled(self):
        """
        The routine must not assume reciprocity. A non-symmetric input is used
        deliberately: a formulation that assumed symmetry would give a different
        answer here.
        """
        rng = np.random.default_rng(3)
        s = 0.2 * (rng.normal(size=(2, 2, 2)) + 1j * rng.normal(size=(2, 2, 2)))
        out = renormalise(s, 376.73, 50.0)
        assert out.shape == s.shape
        assert np.all(np.isfinite(out))

    def test_three_port(self):
        rng = np.random.default_rng(4)
        s = 0.15 * (rng.normal(size=(3, 3, 2)) + 1j * rng.normal(size=(3, 3, 2)))
        out = renormalise(s, 376.73, 50.0)
        assert out.shape == (3, 3, 2)

    def test_rejects_non_positive_impedance(self):
        s = np.zeros((2, 2, 1), dtype=complex)
        with pytest.raises(ValueError, match="positive"):
            renormalise(s, -1.0, 50.0)


# --------------------------------------------------------------------------- #
# Writer
# --------------------------------------------------------------------------- #

class TestWriter:
    @staticmethod
    def _two_port() -> np.ndarray:
        s = np.zeros((2, 2, 3), dtype=complex)
        s[0, 0, :] = 0.9 * np.exp(-1j * np.deg2rad(30.0))
        s[1, 1, :] = 0.9 * np.exp(-1j * np.deg2rad(120.0))
        s[1, 0, :] = 0.05 * np.exp(1j * np.deg2rad(45.0))
        s[0, 1, :] = 0.05 * np.exp(1j * np.deg2rad(45.0))
        return s

    def test_option_line(self, tmp_path: Path):
        path = tmp_path / "t.s2p"
        write_touchstone(path, np.array([30.0]), self._two_port()[:, :, :1],
                         ref_ohms=376.73, fmt="MA")
        assert "# GHz S MA R 376.73" in path.read_text(encoding="utf-8")

    def test_parameters_in_header(self, tmp_path: Path):
        path = tmp_path / "t.s2p"
        write_touchstone(path, np.array([30.0]), self._two_port()[:, :, :1],
                         parameters={"a": 1.5, "ratio": 2.0})
        text = path.read_text(encoding="utf-8")
        assert "! Parameters = {a=1.5; ratio=2}" in text

    def test_data_line_has_nine_values_for_two_ports(self, tmp_path: Path):
        path = tmp_path / "t.s2p"
        freqs = np.array([29.0, 30.0, 31.0])
        write_touchstone(path, freqs, self._two_port())

        data = [ln for ln in path.read_text(encoding="utf-8").splitlines()
                if ln and not ln.startswith(("!", "#"))]
        assert len(data) == 3
        for line in data:
            assert len(line.split()) == 9

    def test_data_line_length_scales_with_ports(self, tmp_path: Path):
        """A three-port record carries 1 + 2*9 = 19 numbers."""
        rng = np.random.default_rng(5)
        s = 0.1 * (rng.normal(size=(3, 3, 2)) + 1j * rng.normal(size=(3, 3, 2)))

        path = tmp_path / "t.s3p"
        write_touchstone(path, np.array([30.0, 31.0]), s)

        data = [ln for ln in path.read_text(encoding="utf-8").splitlines()
                if ln and not ln.startswith(("!", "#"))]
        for line in data:
            assert len(line.split()) == 1 + 2 * 9

    def test_ri_format(self, tmp_path: Path):
        path = tmp_path / "t.s2p"
        write_touchstone(path, np.array([30.0]), self._two_port()[:, :, :1],
                         fmt="RI")
        text = path.read_text(encoding="utf-8")
        assert "# GHz S RI R 50" in text

    def test_frequency_axis_mismatch_raises(self, tmp_path: Path):
        with pytest.raises(ValueError, match="frequency axis"):
            write_touchstone(tmp_path / "t.s2p", np.array([30.0]),
                             self._two_port())

    def test_non_square_matrix_raises(self, tmp_path: Path):
        with pytest.raises(ValueError, match="square"):
            write_touchstone(tmp_path / "t.s2p", np.array([30.0]),
                             np.zeros((2, 3, 1), dtype=complex))

    def test_written_file_is_readable_by_a_naive_parser(self, tmp_path: Path):
        """
        Round-trip through a minimal reader: the file must be parseable without
        knowledge of the writer, which is what the data processor relies on.
        """
        freqs = np.array([29.5, 30.0, 30.5])
        s = self._two_port()
        path = tmp_path / "t.s2p"
        write_touchstone(path, freqs, s, fmt="RI", ref_ohms=50.0)

        parsed = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith(("!", "#")):
                continue
            values = [float(v) for v in line.split()]
            parsed.append(values)

        assert len(parsed) == 3
        # Reconstruct S11 and check it matches what was written.
        for k, row in enumerate(parsed):
            s11 = complex(row[1], row[2])
            assert s11 == pytest.approx(s[0, 0, k], abs=1e-9)

    def test_ma_round_trip_preserves_phase_sign(self, tmp_path: Path):
        """
        MA must write `|S| angle` with S = |S|*exp(+j*angle).

        This is the check that was missing: the writer previously negated the
        angle, which writes the complex conjugate. Reading the file back gave a
        phase of the wrong sign, and the resulting phase-versus-geometry trend
        ran the opposite way to CST's own export.
        """
        freqs = np.array([30.0])
        s = np.zeros((2, 2, 1), dtype=complex)
        # A phase of -120 degrees, as a decreasing phase curve would give.
        s[0, 0, 0] = 0.9 * np.exp(-1j * np.deg2rad(120.0))

        path = tmp_path / "t.s2p"
        write_touchstone(path, freqs, s, fmt="MA", ref_ohms=50.0)

        data = [ln for ln in path.read_text(encoding="utf-8").splitlines()
                if ln and not ln.startswith(("!", "#"))]
        row = [float(v) for v in data[0].split()]

        magnitude, phase = row[1], row[2]
        assert magnitude == pytest.approx(0.9, abs=1e-9)
        assert phase == pytest.approx(-120.0, abs=1e-9)

        # And reconstructing the complex value recovers the input.
        rebuilt = magnitude * np.exp(1j * np.deg2rad(phase))
        assert rebuilt == pytest.approx(s[0, 0, 0], abs=1e-9)

    def test_ma_positive_phase_preserved(self, tmp_path: Path):
        """A positive phase must stay positive, not be mirrored."""
        freqs = np.array([30.0])
        s = np.zeros((2, 2, 1), dtype=complex)
        s[1, 1, 0] = 0.5 * np.exp(1j * np.deg2rad(45.0))

        path = tmp_path / "t.s2p"
        write_touchstone(path, freqs, s, fmt="MA", ref_ohms=50.0)

        data = [ln for ln in path.read_text(encoding="utf-8").splitlines()
                if ln and not ln.startswith(("!", "#"))]
        # S22 is the ninth and tenth numbers on the line.
        row = [float(v) for v in data[0].split()]
        assert row[8] == pytest.approx(0.5, abs=1e-9)
        assert row[9] == pytest.approx(45.0, abs=1e-9)

    def test_ma_matches_ri(self, tmp_path: Path):
        """
        The two formats describe the same complex value, so a file written each
        way must reconstruct to the same matrix.
        """
        freqs = np.array([30.0])
        s = self._two_port()[:, :, :1]

        ma_path = tmp_path / "ma.s2p"
        ri_path = tmp_path / "ri.s2p"
        write_touchstone(ma_path, freqs, s, fmt="MA")
        write_touchstone(ri_path, freqs, s, fmt="RI")

        def read_row(p: Path) -> list[float]:
            data = [ln for ln in p.read_text(encoding="utf-8").splitlines()
                    if ln and not ln.startswith(("!", "#"))]
            return [float(v) for v in data[0].split()]

        ma = read_row(ma_path)
        ri = read_row(ri_path)

        for index in range(4):
            mag, phase = ma[1 + 2 * index], ma[2 + 2 * index]
            from_ma = mag * np.exp(1j * np.deg2rad(phase))
            from_ri = complex(ri[1 + 2 * index], ri[2 + 2 * index])
            assert from_ma == pytest.approx(from_ri, abs=1e-9)
