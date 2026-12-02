"""
CST Sweep Runner.

A library for driving CST Microwave Studio parametric sweeps from Python, plus
thin interface scripts under `interfaces/`.

The package deliberately does not use `py4cst.parameter_sweep`: its iteration
order is fixed by dict insertion, it offers no scale control, and it does no run
bookkeeping. The sweep loop lives in `runner.py` instead, which is about eighty
lines and explicit about all three.

Modules
-------
session   one CST instance, held open across many solves
spec      TOML sweep definitions, point generation, ordering
runner    the sweep loop, run IDs, result capture
touchstone  n-port Touchstone writer with optional renormalisation
cli       headless entry point
"""

__version__ = "0.1.0"

from .spec import ParameterSpec, SweepSpec, SpecError, TouchstoneSpec, parse_spec
from .session import CstSession, open_session

__all__ = [
    "CstSession",
    "ParameterSpec",
    "SpecError",
    "SweepSpec",
    "TouchstoneSpec",
    "open_session",
    "parse_spec",
]
