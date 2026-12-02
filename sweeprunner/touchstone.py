"""
N-port Touchstone writer.

CST names its S-parameter tree items in a way that encodes the port and mode,
for example

    SZmax(1),Zmax(1)     port 1 mode 1 -> port 1 mode 1
    SZmax(1),Zmax(2)     port 1 mode 1 -> port 2 mode 1

but the order in which those items come back from the results tree is not
guaranteed. Touchstone requires a fixed order, so the names are parsed and the
matrix assembled by index rather than by position.

The writer handles any port count: `.s2p`, `.s3p`, `.s4p` and beyond. The number
of ports is inferred from the highest index found, so a sweep of a three-port
structure produces a `.s3p` without configuration.

Reference impedance
-------------------
CST records the reference impedance actually used, and for a Floquet port that is
the free-space wave impedance rather than 50 ohm. By default the file records
that value and the data is written unchanged.

Setting `ref_ohms` renormalises to the requested value, which is what a reader
expects if they assume a 50 ohm system. The renormalisation is not applied by
default because for a unit-cell Floquet problem the natural reference is the
Floquet impedance, and converting away from it would replace the physical
quantity with a different one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Matches the port index inside a CST tree item name. Handles the Floquet form
# `SZmax(1),Zmax(2)` and the plain waveguide form `S1,2` or `S1,2(1)`.
_FLQUET_RE = re.compile(
    r"S\s*Z\w*\s*\(\s*(\d+)\s*\)\s*,\s*Z\w*\s*\(\s*(\d+)\s*\)",
    re.IGNORECASE,
)
_PLAIN_RE = re.compile(
    r"S\s*(\d+)\s*,\s*(\d+)",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- #
# Tree-item naming
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class TermIndices:
    """The (from, to) port indices encoded in one CST tree-item name."""

    out_port: int
    in_port: int


def parse_term_indices(name: str) -> TermIndices:
    """
    Extract (out, to) indices from a CST S-parameter tree-item name.

    Tries the Floquet form first because it is the more specific pattern; the
    plain `S1,2` form would otherwise match the `1,` of `SZmax(1),...` and give
    the wrong answer.

    Raises ValueError when neither pattern matches, rather than guessing: a
    silently misparsed name would put the wrong data in the wrong matrix cell.
    """
    match = _FLQUET_RE.search(name)
    if match:
        return TermIndices(out_port=int(match.group(1)), in_port=int(match.group(2)))

    match = _PLAIN_RE.search(name)
    if match:
        return TermIndices(out_port=int(match.group(1)), in_port=int(match.group(2)))

    raise ValueError(
        f"cannot parse port indices from {name!r}; expected a name like "
        f"'SZmax(1),Zmax(2)' or 'S1,2'"
    )


def order_terms(names: list[str]) -> tuple[list[str], int]:
    """
    Sort CST S-parameter names into Touchstone order, and report the port count.

    Touchstone writes the matrix in column-major order over the *input* port:
    for two ports that is S11, S21, S12, S22. This function returns the names in
    that order, so the caller can pair them with the data columns positionally.

    The port count is the highest index found, not the number of names, so a
    partially populated matrix is detected rather than silently truncated.
    """
    if not names:
        raise ValueError("no S-parameter names to order")

    parsed = [(name, parse_term_indices(name)) for name in names]

    n_ports = max(max(t.out_port, t.in_port) for _, t in parsed)

    expected = n_ports * n_ports
    if len(parsed) != expected:
        raise ValueError(
            f"expected {expected} S-parameters for a {n_ports}-port network, "
            f"found {len(parsed)}: {sorted(n for n, _ in parsed)}"
        )

    # Column-major over the input port, which is the Touchstone convention.
    ordered = sorted(parsed, key=lambda pair: (pair[1].in_port, pair[1].out_port))
    return [name for name, _ in ordered], n_ports


# --------------------------------------------------------------------------- #
# Renormalisation
# --------------------------------------------------------------------------- #

def renormalise(s_mat: np.ndarray, z_old: float, z_new: float) -> np.ndarray:
    """
    Renormalise an S-matrix from one real reference impedance to another.

    Uses the standard transformation

        S' = A^-1 (S - R) (I - R S)^-1 A

    with r = (z_new - z_old)/(z_new + z_old), R = r I and A = sqrt(1 - r^2) I.
    For real positive impedances the sign factor in the usual formula is +1, so
    it is omitted here; the routine is not valid for complex references.

    `s_mat` is (n, n, n_freq); the operation is applied per frequency.
    """
    if z_old == z_new:
        return s_mat.copy()
    if z_old <= 0 or z_new <= 0:
        raise ValueError("reference impedances must be positive and real")

    n = s_mat.shape[0]
    r = (z_new - z_old) / (z_new + z_old)
    eye = np.eye(n)

    # S' = A^-1 (S - rI) (I - rS)^-1 A, with A = sqrt(1 - r^2) I.
    #
    # A is a real scalar multiple of the identity, so the A^-1 on the left and
    # the A on the right cancel exactly and the formula reduces to
    #
    #     S' = (S - rI) (I - rS)^-1
    #
    # The right-multiplication by an inverse is written as a transposed solve,
    # since numpy only solves on the left: X M^-1 = (M^-T X^T)^T.
    #
    # Doing it this way keeps the routine valid for non-symmetric S as well; a
    # formulation that assumes symmetry would silently give wrong answers for a
    # non-reciprocal structure.
    out = np.empty_like(s_mat)
    for k in range(s_mat.shape[2]):
        s = s_mat[:, :, k]
        out[:, :, k] = np.linalg.solve((eye - r * s).T, (s - r * eye).T).T

    return out


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #

def _format_value(z: complex, fmt: str) -> str:
    """
    One complex value as two numbers, in the requested representation.

    Touchstone MA is `magnitude angle` with the standard convention
    `S = |S| * exp(+j*angle)`. The angle is therefore `np.angle(z)` unmodified:
    negating it would write the conjugate, which reads back as the complex
    conjugate of the measured value and reverses the phase trend.

    CST's own VBA export helper (`GetPhase`) returns the same un-negated atan2
    result, so this matches what the reference export produces.
    """
    if fmt == "MA":
        return f"{abs(z):.15g} {np.angle(z, deg=True):.15g}"
    if fmt == "RI":
        return f"{z.real:.15g} {z.imag:.15g}"
    raise ValueError(f"unknown format {fmt!r}; expected 'MA' or 'RI'")


def write_touchstone(
    path: str | Path,
    frequencies_ghz: np.ndarray,
    s_mat: np.ndarray,
    ref_ohms: float = 50.0,
    fmt: str = "MA",
    parameters: dict[str, float] | None = None,
    comment_lines: list[str] | None = None,
) -> Path:
    """
    Write an n-port Touchstone file.

    Parameters
    ----------
    path
        Destination. The extension is not inferred; pass `.s2p`, `.s3p`, ...
        explicitly so the port count in the name always matches the contents.
    frequencies_ghz
        Frequency axis, in GHz.
    s_mat
        Complex S-matrix of shape (n_ports, n_ports, n_freq). The first index is
        the output port, the second the input port, matching Touchstone.
    ref_ohms
        Reference impedance recorded in the option line, and the impedance the
        data is assumed to be referred to. Renormalisation is the caller's job,
        via `renormalise`, so this function never silently changes the data.
    fmt
        `"MA"` for magnitude-angle, `"RI"` for real-imaginary.
    parameters
        Swept parameter values for this run, written into the header as
        `! Parameters = {name=value; ...}`. This is what lets the data processor
        identify a configuration without a sidecar file.
    comment_lines
        Extra header lines, without the leading `!`.

    Returns
    -------
    The path written.
    """
    path = Path(path)

    n_ports, n_ports_2, n_freq = s_mat.shape
    if n_ports != n_ports_2:
        raise ValueError(f"S-matrix must be square, got {s_mat.shape[:2]}")
    if frequencies_ghz.size != n_freq:
        raise ValueError(
            f"frequency axis has {frequencies_ghz.size} points but the "
            f"S-matrix has {n_freq}"
        )

    lines: list[str] = []

    lines.append("! Touchstone file generated by CST Sweep Runner")
    for extra in (comment_lines or []):
        lines.append(f"! {extra}")

    if parameters:
        body = "; ".join(f"{name}={value:g}"
                         for name, value in parameters.items())
        lines.append(f"! Parameters = {{{body}}}")

    lines.append(f"! Ports: {n_ports}   Format: {fmt}   Reference: {ref_ohms:g} ohm")
    lines.append(f"# GHz S {fmt} R {ref_ohms:g}")

    for k in range(n_freq):
        parts = [f"{frequencies_ghz[k]:.10g}"]
        for in_port in range(n_ports):
            for out_port in range(n_ports):
                parts.append(_format_value(s_mat[out_port, in_port, k], fmt))
        lines.append("  ".join(parts))

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def touchstone_extension(n_ports: int) -> str:
    """The conventional extension for a given port count: 2 -> .s2p."""
    if n_ports < 2:
        raise ValueError("a Touchstone network needs at least two ports")
    return f".s{n_ports}p"
