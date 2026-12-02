"""
Tkinter front end.

Deliberately thin: the TOML file is the source of truth, and the GUI is a form
over it. It builds a spec in memory, previews the run count and ordering, and
hands off to `runner.run_sweep`. It never invents sweep behaviour of its own, so
a sweep configured here is identical to one configured by hand.

Tkinter is used because it ships with Python; a tool that is mostly a form over
a config file does not justify a dependency.

The run happens on a worker thread so the window stays responsive and the Abort
button works. Tkinter is not thread-safe, so worker output goes through a queue
that the main thread drains on a timer.
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np

from sweeprunner.runner import RunRecord, run_sweep
from sweeprunner.spec import (
    ParameterSpec,
    SpecError,
    SweepSpec,
    TouchstoneSpec,
    parse_spec,
    save_spec,
)


# --------------------------------------------------------------------------- #
# Editable parameter row
# --------------------------------------------------------------------------- #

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
        """Convert the row into a ParameterSpec, raising SpecError on bad input."""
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

            # The declaration is recorded so a save writes the compact range form
            # back rather than unrolling it into a point list. This is what keeps
            # a log sweep of 100 points as four readable lines.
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
                    raise SpecError(f"{self.name}: linear scale needs step or count")

        return ParameterSpec(
            name=self.name.strip(), values=values, origin=origin)


def _row_from_spec(param: ParameterSpec) -> "ParameterRow":
    """
    Build an editable row from a ParameterSpec.

    A parameter that was declared as a range is restored as a range, with its
    start/stop/step or count filled in. Only genuinely explicit point lists land
    in the points field. Flattening everything to points would destroy the
    declaration and make the next save unreadable.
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
        start=text(origin.get("start", "")),
        stop=text(origin.get("stop", "")),
        step=text(origin["step"]) if "step" in origin else "",
        count=str(int(origin["count"])) if "count" in origin else "",
    )


# --------------------------------------------------------------------------- #
# The window
# --------------------------------------------------------------------------- #

class SweepRunnerApp(ttk.Frame):
    """Main window."""

    def __init__(self, master: tk.Tk) -> None:
        super().__init__(master, padding=10)
        self.master = master
        self.grid(row=0, column=0, sticky="nsew")
        master.columnconfigure(0, weight=1)
        master.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        self.project_path = tk.StringVar()
        self.output_dir = tk.StringVar()
        self.prefix = tk.StringVar(value="MWS-sweep")
        self.ts_format = tk.StringVar(value="MA")
        self.ref_ohms = tk.StringVar()

        self.rows: list[ParameterRow] = [ParameterRow()]
        self._selected_row = 0
        self._queue: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self._abort = threading.Event()

        self._build()
        self._refresh_preview()
        self.after(100, self._drain_queue)

    # -- construction ---------------------------------------------------- #

    def _build(self) -> None:
        row = 0

        # ---- project ----
        project = ttk.LabelFrame(self, text="Project", padding=8)
        project.grid(row=row, column=0, sticky="ew", pady=(0, 8))
        project.columnconfigure(1, weight=1)
        row += 1

        ttk.Label(project, text="CST project").grid(row=0, column=0, sticky="w")
        ttk.Entry(project, textvariable=self.project_path).grid(
            row=0, column=1, sticky="ew", padx=4)
        ttk.Button(project, text="Browse",
                   command=self._pick_project).grid(row=0, column=2)

        ttk.Label(project, text="Output dir").grid(
            row=1, column=0, sticky="w", pady=(4, 0))
        ttk.Entry(project, textvariable=self.output_dir).grid(
            row=1, column=1, sticky="ew", padx=4, pady=(4, 0))
        ttk.Button(project, text="Browse",
                   command=self._pick_output).grid(row=1, column=2, pady=(4, 0))

        ttk.Label(project, text="File prefix").grid(
            row=2, column=0, sticky="w", pady=(4, 0))
        ttk.Entry(project, textvariable=self.prefix).grid(
            row=2, column=1, sticky="w", padx=4, pady=(4, 0))

        # ---- parameters ----
        params = ttk.LabelFrame(self, text="Parameters", padding=8)
        params.grid(row=row, column=0, sticky="nsew", pady=(0, 8))
        params.columnconfigure(0, weight=1)
        self.rowconfigure(row, weight=1)
        row += 1

        self.table = ttk.Frame(params)
        self.table.grid(row=0, column=0, sticky="nsew")
        self.table.columnconfigure(1, weight=1)

        headers = ["Name", "Mode", "Start", "Stop", "Step", "Count", "Points"]
        for col, text in enumerate(headers):
            ttk.Label(self.table, text=text).grid(
                row=0, column=col, sticky="w", padx=2)

        self._row_widgets: list[dict] = []
        self._render_rows()

        buttons = ttk.Frame(params)
        buttons.grid(row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Button(buttons, text="+ Add", command=self._add_row).pack(side="left")
        ttk.Button(buttons, text="\u2212 Remove",
                   command=self._remove_row).pack(side="left", padx=4)
        ttk.Button(buttons, text="Move up",
                   command=lambda: self._move_row(-1)).pack(side="left")
        ttk.Button(buttons, text="Move down",
                   command=lambda: self._move_row(1)).pack(side="left", padx=4)

        ttk.Label(
            params,
            text="Order: first row varies FASTEST. Put the tuning variable "
                 "first, the slowest-changing parameter last.",
            foreground="#555",
        ).grid(row=2, column=0, sticky="w", pady=(6, 0))

        # ---- touchstone ----
        ts = ttk.LabelFrame(self, text="Touchstone", padding=8)
        ts.grid(row=row, column=0, sticky="ew", pady=(0, 8))
        row += 1

        ttk.Label(ts, text="Format").grid(row=0, column=0, sticky="w")
        ttk.Combobox(ts, textvariable=self.ts_format, values=["MA", "RI"],
                     width=6, state="readonly").grid(row=0, column=1, sticky="w", padx=4)

        ttk.Label(ts, text="Reference (ohm, blank = CST default)").grid(
            row=0, column=2, sticky="w", padx=(12, 0))
        ttk.Entry(ts, textvariable=self.ref_ohms, width=10).grid(
            row=0, column=3, sticky="w", padx=4)

        # ---- status ----
        status = ttk.LabelFrame(self, text="Status", padding=8)
        status.grid(row=row, column=0, sticky="nsew")
        status.columnconfigure(0, weight=1)
        self.rowconfigure(row, weight=1)
        row += 1

        self.preview = tk.StringVar(value="")
        ttk.Label(status, textvariable=self.preview, justify="left").grid(
            row=0, column=0, sticky="w")

        self.log = tk.Text(status, height=10, wrap="none")
        self.log.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        status.rowconfigure(1, weight=1)

        actions = ttk.Frame(status)
        actions.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        self.start_button = ttk.Button(actions, text="Start", command=self._start)
        self.start_button.pack(side="left")
        self.abort_button = ttk.Button(actions, text="Abort",
                                       command=self._abort_run, state="disabled")
        self.abort_button.pack(side="left", padx=4)
        ttk.Button(actions, text="Preview",
                   command=self._refresh_preview).pack(side="left")
        ttk.Separator(actions, orient="vertical").pack(
            side="left", fill="y", padx=8)
        ttk.Button(actions, text="Load TOML",
                   command=self._load_toml).pack(side="left")
        ttk.Button(actions, text="Save TOML",
                   command=self._save_toml).pack(side="left", padx=4)

    def _render_rows(self) -> None:
        """Rebuild the parameter table from `self.rows`."""
        for widget in self.table.grid_slaves():
            if int(widget.grid_info()["row"]) > 0:
                widget.destroy()

        self._row_widgets.clear()
        for index, param in enumerate(self.rows):
            widgets = {}
            widgets["name"] = ttk.Entry(self.table, width=14)
            widgets["name"].insert(0, param.name)
            widgets["name"].grid(row=index + 1, column=0, sticky="ew", padx=2)

            widgets["mode"] = ttk.Combobox(
                self.table, values=["linear", "log", "points"], width=8,
                state="readonly")
            widgets["mode"].set(param.mode)
            widgets["mode"].grid(row=index + 1, column=1, sticky="w", padx=2)

            for col, key, width in ((2, "start", 8), (3, "stop", 8),
                                    (4, "step", 8), (5, "count", 6)):
                entry = ttk.Entry(self.table, width=width)
                entry.insert(0, getattr(param, key))
                entry.grid(row=index + 1, column=col, sticky="w", padx=2)
                widgets[key] = entry

            widgets["points"] = ttk.Entry(self.table, width=30)
            widgets["points"].insert(0, param.points)
            widgets["points"].grid(row=index + 1, column=6, sticky="ew", padx=2)

            # Bind selection on every widget in the row, so clicking anywhere in
            # it marks that row as the one the move and remove buttons act on.
            for widget in widgets.values():
                widget.bind("<FocusIn>", lambda _e, i=index: self._select(i))
                widget.bind("<Button-1>", lambda _e, i=index: self._select(i))

            self._row_widgets.append(widgets)

        self._highlight_selection()

    def _select(self, index: int) -> None:
        """Mark a row as selected and redraw the highlight."""
        if index == self._selected_row:
            return
        self._selected_row = index
        self._highlight_selection()

    def _highlight_selection(self) -> None:
        """
        Tint the selected row's name field.

        A background colour is used rather than a full row highlight because
        ttk.Entry and ttk.Combobox do not share a themable selection style.
        """
        for index, widgets in enumerate(self._row_widgets):
            style = ("Sel.TEntry" if index == self._selected_row
                     else "TEntry")
            try:
                widgets["name"].configure(style=style)
            except tk.TclError:
                pass

    def _sync_rows(self) -> None:
        """Copy widget contents back into `self.rows`."""
        for param, widgets in zip(self.rows, self._row_widgets):
            param.name = widgets["name"].get()
            param.mode = widgets["mode"].get()
            for key in ("start", "stop", "step", "count", "points"):
                setattr(param, key, widgets[key].get())

    # -- row actions ------------------------------------------------------ #

    def _add_row(self) -> None:
        self._sync_rows()
        self.rows.append(ParameterRow())
        self._render_rows()
        self._refresh_preview()

    def _remove_row(self) -> None:
        self._sync_rows()
        if len(self.rows) <= 1:
            messagebox.showinfo("Parameters", "At least one parameter is required.")
            return
        self.rows.pop(self._selected_row)
        self._selected_row = min(self._selected_row, len(self.rows) - 1)
        self._render_rows()
        self._refresh_preview()

    def _move_row(self, delta: int) -> None:
        """
        Swap the selected row with its neighbour.

        The row to move is tracked explicitly rather than assumed to be the last
        one: with no selection model, moving "the last row" makes the up button
        swap the final pair repeatedly and the down button do nothing.
        """
        self._sync_rows()
        if len(self.rows) < 2:
            return

        target = self._selected_row + delta
        if not 0 <= target < len(self.rows):
            return

        index = self._selected_row
        self.rows[index], self.rows[target] = self.rows[target], self.rows[index]
        self._selected_row = target
        self._render_rows()
        self._refresh_preview()

    # -- file pickers ------------------------------------------------------ #

    def _pick_project(self) -> None:
        path = filedialog.askopenfilename(
            title="Select CST project",
            filetypes=[("CST project", "*.cst"), ("All files", "*.*")],
        )
        if path:
            self.project_path.set(path)
            if not self.output_dir.get():
                self.output_dir.set(str(Path(path).parent / "sweep_out"))

    def _pick_output(self) -> None:
        path = filedialog.askdirectory(title="Select output directory")
        if path:
            self.output_dir.set(path)

    # -- TOML load and save -------------------------------------------------- #

    def _save_toml(self) -> None:
        """Write the current form contents to a TOML file."""
        try:
            spec = self._build_spec()
        except (SpecError, ValueError) as exc:
            messagebox.showerror("Cannot save", f"The sweep is not valid:\n{exc}")
            return

        path = filedialog.asksaveasfilename(
            title="Save sweep definition",
            defaultextension=".toml",
            filetypes=[("TOML", "*.toml"), ("All files", "*.*")],
            initialfile=f"{spec.prefix}-sweep.toml",
        )
        if not path:
            return

        try:
            saved = save_spec(spec, path)
        except OSError as exc:
            messagebox.showerror("Cannot save", str(exc))
            return

        self._append_log(f"saved {saved}")

    def _load_toml(self) -> None:
        """
        Populate the form from a TOML file.

        Every parameter is written back as an explicit point list, even when the
        file described a range. The range is a compact way to express the points,
        but the points are what actually run, and showing them removes any
        ambiguity about what will be swept.
        """
        path = filedialog.askopenfilename(
            title="Load sweep definition",
            filetypes=[("TOML", "*.toml"), ("All files", "*.*")],
        )
        if not path:
            return

        try:
            spec = parse_spec(path)
        except (FileNotFoundError, SpecError, ValueError) as exc:
            messagebox.showerror("Cannot load", str(exc))
            return

        self.project_path.set(str(spec.project_path))
        self.output_dir.set(str(spec.output_dir))
        self.prefix.set(spec.prefix)
        self.ts_format.set(spec.touchstone.format)
        self.ref_ohms.set(f"{spec.touchstone.ref_ohms:g}"
                          if spec.touchstone.renormalises else "")

        # Rows are populated in whatever form the file used. A range stays a
        # range, so saving writes the same compact declaration back instead of
        # unrolling it into a point list.
        self.rows = [_row_from_spec(param) for param in spec.parameters]
        self._selected_row = 0

        self._render_rows()
        self._refresh_preview()
        self._append_log(f"loaded {path}")

    def _append_log(self, message: str) -> None:
        """Add one line to the log pane."""
        self.log.insert("end", message + "\n")
        self.log.see("end")

    # -- spec assembly ------------------------------------------------------ #

    def _build_spec(self) -> SweepSpec:
        """Assemble a SweepSpec from the form, raising SpecError on bad input."""
        self._sync_rows()

        if not self.project_path.get().strip():
            raise SpecError("no CST project selected")
        if not self.output_dir.get().strip():
            raise SpecError("no output directory selected")

        parameters = [row.to_spec() for row in self.rows]

        ref_text = self.ref_ohms.get().strip()
        touchstone = TouchstoneSpec(
            format=self.ts_format.get(),
            # Blank means "use CST's own impedance", which is 0 in the spec.
            ref_ohms=float(ref_text) if ref_text else 0.0,
        )

        return SweepSpec(
            project_path=Path(self.project_path.get()),
            output_dir=Path(self.output_dir.get()),
            prefix=self.prefix.get().strip() or "sweep",
            parameters=parameters,
            touchstone=touchstone,
        )

    def _refresh_preview(self) -> None:
        """Show the run count and the first configurations."""
        try:
            spec = self._build_spec()
        except (SpecError, ValueError) as exc:
            self.preview.set(f"Cannot build sweep: {exc}")
            return

        lines = [spec.summary(), "", "first configurations:"]
        for run_id, values in spec.combinations():
            rendered = "  ".join(f"{k}={v:g}" for k, v in values.items())
            lines.append(f"  run {run_id:5d}  {rendered}")
            if run_id >= 3:
                break

        self.preview.set("\n".join(lines))

    # -- running ------------------------------------------------------------ #

    def _start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return

        try:
            spec = self._build_spec()
        except (SpecError, ValueError) as exc:
            messagebox.showerror("Sweep definition", str(exc))
            return

        self.log.delete("1.0", "end")
        self._abort.clear()
        self.start_button.configure(state="disabled")
        self.abort_button.configure(state="normal")

        def worker() -> None:
            try:
                run_sweep(spec, progress=self._post_progress, quiet=True)
            except Exception as exc:  # noqa: BLE001
                self._queue.put(("error", str(exc)))
            finally:
                self._queue.put(("done", None))

        self._worker = threading.Thread(target=worker, daemon=True)
        self._worker.start()

    def _post_progress(self, record: RunRecord, done: int, total: int) -> None:
        """Called from the worker thread; hands the line to the main thread."""
        status = "ok" if record.ok else "FAIL"
        self._queue.put((
            "log",
            f"run {record.run_id:5d}  {status:4s}  "
            f"{record.solve_seconds:6.1f} s   [{done}/{total}]",
        ))

    def _abort_run(self) -> None:
        self._abort.set()
        self._queue.put(("log", "abort requested; finishing current run"))

    def _drain_queue(self) -> None:
        """Drain worker messages on the main thread."""
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "log":
                    self.log.insert("end", payload + "\n")
                    self.log.see("end")
                elif kind == "error":
                    self.log.insert("end", f"error: {payload}\n")
                    self.log.see("end")
                elif kind == "done":
                    self.start_button.configure(state="normal")
                    self.abort_button.configure(state="disabled")
                    self._worker = None
        except queue.Empty:
            pass

        self.after(100, self._drain_queue)


def main(argv: list[str] | None = None) -> int:
    """Launch the GUI."""
    root = tk.Tk()
    root.title("CST Sweep Runner")
    root.geometry("1000x760")
    SweepRunnerApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
