"""Shared fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# The package is importable from the repository root without installation.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def random_s_matrix():
    """Factory for a random passive-ish 2x2 S-matrix over a frequency axis."""
    import numpy as np

    def make(n_freq: int = 3, scale: float = 0.3, seed: int = 0):
        rng = np.random.default_rng(seed)
        return scale * (rng.normal(size=(2, 2, n_freq))
                        + 1j * rng.normal(size=(2, 2, n_freq)))

    return make
