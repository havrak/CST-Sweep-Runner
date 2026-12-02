"""
Editable parameter rows, independent of tkinter.

The row model lives here rather than in `gui.py` so it can be tested without a
display. It is the piece that decides whether a saved specification keeps its
compact range form or gets unrolled into a point list, which is worth testing
directly rather than through a window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sweeprunner.spec import ParameterSpec, SpecError


@dataclass
class ParameterRow:
    """One row of the parameter table, as edited in the GUI."""

    name: str = ""
    mode: str = "linear"          # "points" | "linear" | "log"
    start: str = ""
    stop: str = ""
    step: str = ""
    count: str = ""
    points: str = ""

    def to_spec(self) -> ParameterSpec:
        """
        Convert the row into a ParameterSpec, raising SpecError on bad input.

        A range is recorded as its declaration rather than only as values, so a
        save can write the compact form back. Unrolling a 100-point log sweep
        into a point list would make the file unreadable and hide the intent.
        """
        if not self.name.strip():
            raise SpecError("a parameter row has no name")

        if self.mode == "points":
            raw = [chunk for chunk in self.points.replace(",", " ").split()
                   if chunk]
            if not raw:
                raise SpecError(f"{self.name}: no points given")
            values = np.asarray([float(chunk) for chunk in raw], dtype=float)
            origin = None

        else:
            if not self.start.strip() or not self.stop.strip():
                raise SpecError(f"{self.name}: start and stop are required")
            start = float(self.start)
            stop = float(self.stop)

            origin = {"scale": self.mode, "start": start, "stop": stop}

            if self.mode == "log":
                if not self.count.strip():
                    raise SpecError(f"{self.name}: log scale needs a count")
                count = int(self.count)
                origin["count"] = count
                values = np.geomspace(start, stop, count)
            else:
                if self.step.strip():
                    step = float(self.step)
                    origin["step"] = step
                    n = int(np.floor((stop - start) / step + 1e-9)) + 1
                    values = start + step * np.arange(max(n, 0))
                elif self.count.strip():
                    count = int(self.count)
                    origin["count"] = count
                    values = np.linspace(start, stop, count)
                else:
                    raise SpecError(
                        f"{self.name}: linear scale needs step or count")

        return ParameterSpec(
            name=self.name.strip(), values=values, origin=origin)


def row_from_spec(param: ParameterSpec) -> ParameterRow:
    """
    Build an editable row from a ParameterSpec.

    A parameter declared as a range is restored as a range, with start, stop and
    either step or count filled in. Only genuinely explicit point lists land in
    the points field. Flattening everything would destroy the declaration and
    make the next save unreadable.
    """
    origin = param.origin
    if origin is None:
        return ParameterRow(
            name=param.name,
            mode="points",
            points=" ".join(f"{v:g}" for v in param.values),
        )

    def text(value) -> str:
        return f"{float(value):g}"

    return ParameterRow(
        name=param.name,
        mode=str(origin.get("scale", "linear")),
        start=text(origin["start"]) if "start" in origin else "",
        stop=text(origin["stop"]) if "stop" in origin else "",
        step=text(origin["step"]) if "step" in origin else "",
        count=str(int(origin["count"])) if "count" in origin else "",
    )
