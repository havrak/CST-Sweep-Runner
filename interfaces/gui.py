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
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from interfaces.rows import (
    ParameterRow,
    constraints_from_text,
    constraints_to_text,
    row_from_spec as _row_from_spec,
    symbols_from_text,
    symbols_to_text,
)
from sweeprunner.runner import RunRecord, existing_results, run_sweep
from sweeprunner.spec import (
    SpecError,
    SweepSpec,
    TouchstoneSpec,
    parse_spec,
    save_spec,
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
        self.prefix = tk.StringVar(value="sweep")
        self.ts_format = tk.StringVar(value="MA")
        self.ref_ohms = tk.StringVar()
        self.show_stages = tk.BooleanVar(value=False)
        self.clear_every = tk.StringVar(value="5")

        self.rows: list[ParameterRow] = [ParameterRow()]
        self._selected_row = 0
        self._queue: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self._abort = threading.Event()
        self._preview_job: str | None = None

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
        params.rowconfigure(0, weight=1)
        row += 1

        # The parameter list grows without bound, so it lives on a canvas with a
        # scrollbar. Without one, the fifth row onwards is pushed out of the
        # window and cannot be reached at all -- not even by resizing, since the
        # section does not expand.
        table_wrap = ttk.Frame(params)
        table_wrap.grid(row=0, column=0, sticky="nsew")
        table_wrap.columnconfigure(0, weight=1)
        table_wrap.rowconfigure(0, weight=1)

        canvas_bg = ttk.Style().lookup("TFrame", "background") or "#d9d9d9"
        self.table_canvas = tk.Canvas(
            table_wrap, height=190, highlightthickness=0, borderwidth=0,
            background=canvas_bg)
        self.table_canvas.grid(row=0, column=0, sticky="nsew")

        self.table_scroll = ttk.Scrollbar(
            table_wrap, orient="vertical", command=self.table_canvas.yview)
        self.table_scroll.grid(row=0, column=1, sticky="ns")
        self.table_canvas.configure(yscrollcommand=self.table_scroll.set)

        self.table = ttk.Frame(self.table_canvas)
        self._table_window = self.table_canvas.create_window(
            (0, 0), window=self.table, anchor="nw")

        # The canvas cannot know how tall its content is until the content says
        # so, and adding or removing a parameter row changes that again.
        self.table.bind("<Configure>", self._on_table_configure)
        self.table_canvas.bind("<Configure>", self._on_canvas_configure)
        self._bind_table_wheel()

        self.table.columnconfigure(1, weight=1)

        headers = ["Name", "Mode", "Start", "Stop", "Step", "Count", "Points"]
        for col, text in enumerate(headers):
            ttk.Label(self.table, text=text).grid(
                row=0, column=col, sticky="w", padx=2)

        self._row_widgets: list[dict] = []
        self._render_rows()

        buttons = ttk.Frame(params)
        buttons.grid(row=1, column=0, sticky="w", pady=(13, 0))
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

        # ---- constants and constraints ----
        # Placed between the parameters and the touchstone section because they
        # constrain the parameter list above; a constraint refers to parameter
        # names and to constants declared here.
        limits = ttk.LabelFrame(self, text="Constants and constraints", padding=8)
        limits.grid(row=row, column=0, sticky="ew", pady=(0, 8))
        limits.columnconfigure(0, weight=1)
        limits.columnconfigure(1, weight=1)
        row += 1

        ttk.Label(limits, text="Constants (name = number or expression)").grid(
            row=0, column=0, sticky="w")
        ttk.Label(limits, text="Constraints (one condition per line)").grid(
            row=0, column=1, sticky="w", padx=(8, 0))

        self.constants_text = tk.Text(limits, height=5, width=34, wrap="none")
        self.constants_text.grid(row=1, column=0, sticky="nsew")
        self.constraints_text = tk.Text(limits, height=5, width=34, wrap="none")
        self.constraints_text.grid(row=1, column=1, sticky="nsew", padx=(8, 0))

        # Editing either pane changes the surviving run count, so the preview is
        # refreshed on a short idle delay rather than only on button press.
        for widget in (self.constants_text, self.constraints_text):
            widget.bind("<KeyRelease>", self._schedule_preview)

        ttk.Label(
            limits,
            text="Constants are evaluated in order and may use swept parameter "
                 "names, so a limit can depend on the configuration. "
                 "A configuration runs only if every constraint holds.",
            foreground="#555",
            wraplength=760,
            justify="left",
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))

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

        ttk.Checkbutton(ts, text="Show solver stages (verbose)",
                        variable=self.show_stages).grid(
            row=0, column=4, sticky="w", padx=(16, 0))

        # CST keeps every solved run in the live results tree, so the model-saving
        # stage grows with the sweep and eventually dominates the run time. The
        # in-session history is worth discarding periodically; the Touchstone
        # files it was derived from are already on disk. Checked at the start of a
        # run, so the final run's results stay browsable in CST. The tree is
        # emptied once before the first run whatever this value says, because a
        # new session does not mean the project is empty.
        ttk.Label(ts, text="Clear CST results once").grid(
            row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Spinbox(ts, from_=0, to=1000000, increment=10, width=8,
                    textvariable=self.clear_every).grid(
            row=1, column=1, sticky="w", padx=4, pady=(8, 0))
        ttk.Label(ts, text="successful runs have accumulated "
                           "(cleared before the first run regardless; "
                           "0 = not again)").grid(
            row=1, column=2, columnspan=3, sticky="w", pady=(8, 0))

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

    # -- scrolling the parameter table ------------------------------------ #

    def _on_table_configure(self, _event: "tk.Event | None" = None) -> None:
        """Tell the canvas how tall the parameter table has become."""
        self.table_canvas.configure(scrollregion=self.table_canvas.bbox("all"))
        self._fit_table_width()

    def _on_canvas_configure(self, event: "tk.Event") -> None:
        """Keep the table as wide as the canvas, so its columns stay usable."""
        self.table_canvas.itemconfigure(self._table_window, width=event.width)
        self._fit_table_width()

    def _fit_table_width(self) -> None:
        """Hide the scrollbar when everything fits, show it otherwise."""
        canvas_height = self.table_canvas.winfo_height()
        needed = self.table.winfo_reqheight()
        if needed > canvas_height:
            self.table_scroll.grid()
        else:
            self.table_scroll.grid_remove()
            self.table_canvas.yview_moveto(0.0)

    def _bind_table_wheel(self) -> None:
        """
        Route the mouse wheel to the table only while the pointer is over it.

        A global binding would steal wheel events from the log pane and from the
        constants and constraints text boxes. Windows and macOS report wheel
        motion as <MouseWheel> with a delta in units of 120; X11 reports buttons
        4 and 5 instead.
        """
        def on_wheel(event: "tk.Event") -> str:
            if event.num == 4:
                step = -1
            elif event.num == 5:
                step = 1
            else:
                step = -1 if event.delta > 0 else 1
            self.table_canvas.yview_scroll(step, "units")
            return "break"

        def on_enter(_event: "tk.Event") -> None:
            self.table_canvas.bind_all("<MouseWheel>", on_wheel)
            self.table_canvas.bind_all("<Button-4>", on_wheel)
            self.table_canvas.bind_all("<Button-5>", on_wheel)

        def on_leave(event: "tk.Event") -> None:
            # Tk reports a crossing *between* two windows as a Leave on the parent
            # with detail NotifyInferior. Moving the pointer from the canvas onto
            # an entry row -- i.e. exactly where the user wants to scroll -- would
            # therefore unbind the wheel again. Only a genuine exit counts.
            if getattr(event, "detail", "") == "NotifyInferior":
                return
            self.table_canvas.unbind_all("<MouseWheel>")
            self.table_canvas.unbind_all("<Button-4>")
            self.table_canvas.unbind_all("<Button-5>")

        # Enter and leave are bound on the canvas, but wheel events land on the
        # entry widgets inside it, hence the bind_all indirection.
        self.table_canvas.bind("<Enter>", on_enter)
        self.table_canvas.bind("<Leave>", on_leave)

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
        # The row count just changed, so the scrollable extent did too.
        self._on_table_configure()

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

        self.constants_text.delete("1.0", "end")
        self.constants_text.insert("1.0", symbols_to_text(spec.symbols))
        self.constraints_text.delete("1.0", "end")
        self.constraints_text.insert("1.0", constraints_to_text(spec.constraints))

        self._render_rows()
        self._refresh_preview()
        self._append_log(f"loaded {path}")

    def _schedule_preview(self, _event=None) -> None:
        """Refresh the preview shortly after typing stops."""
        if self._preview_job is not None:
            self.after_cancel(self._preview_job)
        self._preview_job = self.after(300, self._refresh_preview)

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
            symbols=symbols_from_text(self.constants_text.get("1.0", "end")),
            constraints=constraints_from_text(
                self.constraints_text.get("1.0", "end")),
        )

    def _refresh_preview(self) -> None:
        """Show the run count and the first configurations."""
        self._preview_job = None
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

        try:
            clear_every = max(0, int(self.clear_every.get().strip() or "0"))
        except ValueError:
            messagebox.showerror("Sweep definition",
                                 "Clear CST results once: enter a whole number "
                                 "(0 = not again after the first run).")
            return

        # Run IDs restart at 1 and the navigator CSV is rewritten, so a sweep into
        # a directory that already holds results replaces them one file at a time.
        # That is easy to trigger by accident (same output dir, tweaked spec) and
        # impossible to undo, so it needs an explicit yes.
        overwrite = False
        existing = existing_results(spec)
        if existing:
            preview = "\n".join(p.name for p in existing[:5])
            if len(existing) > 5:
                preview += f"\n... and {len(existing) - 5} more"
            if not messagebox.askyesno(
                "Output directory is not empty",
                f"{spec.output_dir}\n\n"
                f"already holds {len(existing)} result file(s) from an earlier "
                f"sweep:\n\n{preview}\n\n"
                f"Run IDs restart at 1, so starting now will overwrite them. "
                f"Overwrite?",
                icon="warning", default="no",
            ):
                self.log.insert("end", "start cancelled: output directory is not "
                                       "empty\n")
                self.log.see("end")
                return
            overwrite = True

        self.log.delete("1.0", "end")
        self._abort.clear()
        self.start_button.configure(state="disabled")
        self.abort_button.configure(state="normal")

        def worker() -> None:
            try:
                run_sweep(
                    spec,
                    progress=self._post_progress,
                    quiet=True,
                    report_stages=self.show_stages.get(),
                    overwrite=overwrite,
                    should_stop=self._abort.is_set,
                    clear_results_every=clear_every,
                )
            except Exception as exc:  # noqa: BLE001
                self._queue.put(("error", str(exc)))
            finally:
                self._queue.put(("done", None))

        self._worker = threading.Thread(target=worker, daemon=True)
        self._worker.start()

    def _post_progress(self, record: RunRecord, done: int, total: int) -> None:
        """
        Called from the worker thread; hands the line to the main thread.

        The parameter values are included so the log is self-contained: without
        them a failed run can only be identified by looking up its ID elsewhere.
        """
        status = "ok  " if record.ok else "FAIL"
        rendered = "  ".join(f"{k}={v:g}" for k, v in record.values.items())
        self._queue.put((
            "log",
            f"run {record.run_id:5d}  {status}  "
            f"{record.solve_seconds:6.1f} s  {rendered}  [{done}/{total}]",
        ))
        if not record.ok:
            self._queue.put(("log", f"         error: {record.error}"))

    def _abort_run(self) -> None:
        """
        Ask the sweep to stop after the run that is currently solving.

        The flag is polled by `run_sweep` between runs, not during one, so this
        cannot cut a solve short -- it only prevents the next configuration from
        starting. The results gathered so far stay on disk.
        """
        self._abort.set()
        self.abort_button.configure(state="disabled")
        self._queue.put(("log", "stop requested; will not start the next "
                                "configuration. The run in flight finishes first."))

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
    app = SweepRunnerApp(root)

    # The parameter table scrolls inside a fixed-height canvas, but the sections
    # below it -- the constants panes, the touchstone row and the action buttons
    # -- are laid out at their natural size and simply get clipped when the
    # window is shrunk by hand. Taking the frame's requested size as the minimum
    # keeps them on screen under any font, theme or DPI setting, which a
    # hard-coded pixel guess would not.
    root.update_idletasks()
    min_height = app.winfo_reqheight()
    min_width = max(app.winfo_reqwidth(), 900)

    root.minsize(min_width, min_height)
    root.geometry(f"{max(1000, min_width)}x{min_height + 20}")
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
