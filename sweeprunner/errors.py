"""
Exceptions shared across the package.

`SpecError` lives here rather than in `spec.py` so that `constraints.py` can raise
it without importing the module that imports `constraints`. Both modules
re-export it, so `from sweeprunner.spec import SpecError` keeps working.
"""

from __future__ import annotations


class SpecError(ValueError):
    """A sweep specification is malformed or unsatisfiable."""
