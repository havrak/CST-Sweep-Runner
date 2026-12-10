# CST Sweep Runner

Drives CST Microwave Studio parametric sweeps from Python. Using  [JustArri/py4cst](https://github.com/JustArri/py4cst/tree/main) library. This project is designed for usecases where CST is used to generate a very large dataset - e.g. to train MLP based surrogage models. Code is largely written by DeepSeek V4.1 Flash.

I've needed to create a large dataset to train a neural-network based surrogate model. However, I've run into couple of problems with CST's built-in paramteric sweep.
- CST Touchstone export has tendency to stall.
    - Regardless if it's called using sweep postprocessing or after the sweep finished sometimes export will just stall and restart of entire CST is required.
    - I've previously solved this specific problem by using custom [VBA macro](https://github.com/havrak/3d-printed-reflectarray/blob/master/simulations/cst-scripts/vba-macros/cst_export_nonormalization.bas) to handle the export.
- Time to "save model" increases rapidly with number of runs.
    - I'm not sure what is going on, maybe CST resaves entired results tree, but the more runs are stored (without deleting results) the longer does "saving model" stage take.
    - This practically means that any sweep with over 1000+ configurations is unusuable, and realistically past 500 it's better to split. This is rather suboptimal since someone needs to manually setup new sweep and thus CST cannot run unattended over long periods (like overnight).
- CST cannot do a more complex sweeps
	- Let's say there is a geometry where limit of one parameter is decided by different parameter. If one does sweep across both there will either be configuration where that parameter cannot reach is maximum value (If user is conservative and want's do configure later sweeps to ensure full coverage.) or where that parameter crosses it's maximum value (Thus wasting computation time).
	- In this project it's possible to enforce conditions upon parameters - thus invalid configurations are not computed.

I've tested this tool only on one single project - unit cell illuminated by a single Floquet port. The code should be rather generic to make it usable for other projects, but can't guarantee anything. If there is a problem please start an issue.

## Layout

```
sweeprunner/          the library
    session.py        one CST instance, held open across many solves
    spec.py           TOML sweep definitions, point generation, ordering
    constraints.py    restricted expression evaluator, derived symbols, filters
    runner.py         the sweep loop, run IDs, result capture
    touchstone.py     n-port Touchstone writer, optional renormalisation
    cli.py            headless entry point
interfaces/
    gui.py            Tkinter front end
    rows.py           table-row model shared by the GUI
    sweep-runner-cli.py
sweep-runner.py       default entry point: GUI, or --cli for headless
examples/
    sweep_example.toml
tests/
lib/py4cst/           git submodule
```

## Setup

```bash
git submodule update --init --recursive
pip install -e lib/py4cst
pip install -e .
```

`pip install -e lib/py4cst` writes a `.pth` file pointing at `lib/py4cst/src`,
so the submodule's source is what gets imported and edits inside it take effect
immediately. There is no need for symlinks or hardlinks; for a directory on the
import path they would achieve nothing that the editable install does not already
do. `PYTHONPATH=lib/py4cst/src` is the equivalent without installing.

The submodule is already pinned to an exact commit, which is what a submodule
does. To move the pin, check out the wanted tag inside `lib/py4cst` and commit
the pointer:

```bash
cd lib/py4cst && git fetch --tags && git checkout v0.2.0 && cd ../..
git add lib/py4cst && git commit -m "bump py4cst to v0.2.0"
```

`git submodule set-branch --branch main` does the opposite: it makes the pin
follow a branch, so different clones get different code.

Note that `git submodule update` discards uncommitted edits inside `lib/py4cst`
without asking. Two of the changes this project depends on were made there
(the x86 install path lookup and `ItemFilter.ONE_D`); if they have to survive,
they must be committed inside the submodule and pushed to a fork that
`.gitmodules` points at, or the library has to be vendored rather than
submoduled.

CST Studio Suite must be installed. Its location is discovered automatically:
both `C:\Program Files` and `C:\Program Files (x86)` are searched for
`CST Studio Suite <year>` directories containing `AMD64\python_cst_libraries`.

This exists because `py4cst`'s own lookup checks only `Program Files (x86)`,
while recent releases install to `Program Files`, so it fails on a machine where
CST is plainly present. The install directory is resolved here and passed to
`Interface` explicitly.

To check what discovery finds:

```bash
python -m sweeprunner.discovery
```

Override with `--cst-install <path>` or the `CST_INSTALL_DIR` environment
variable when CST lives somewhere non-standard.

## Run

```bash
# check the spec without touching CST
python sweep-runner.py --cli --spec examples/sweep_example.toml --dry-run

# run it
python sweep-runner.py --cli --spec examples/sweep_example.toml

# GUI
python sweep-runner.py
```

`--dry-run` prints the run count and the first few configurations, which is the
cheap way to confirm the ordering before committing to a sweep that may take
hours.

## Sweep definition

A TOML file. Relative paths resolve against the file's own directory, and a copy
is written into the output directory so a result set carries its own definition.

```toml
[project]
path = "my_project.cst"

[output]
dir = "out"
prefix = "MWS-sweep-01"

[output.touchstone]
format = "MA"
ref_ohms = 0

[[parameter]]              # varies FASTEST
name = "a"
points = [0.4, 0.6, 0.8, 1.0]

[[parameter]]              # varies SLOWEST
name = "H_pillar"
scale = "linear"
start = 2.2
stop = 5.4
step = 0.4
```

**Ordering: the first `[[parameter]]` varies fastest, the last slowest.** To
sweep the tuning variable `a` inside each fixed geometry, declare `a` first and
the geometry parameters after it.

### Point generation

| form | meaning |
|---|---|
| `points = [...]` | explicit list |
| `scale = "linear"`, `start`, `stop`, `step` | linear by step |
| `scale = "linear"`, `start`, `stop`, `count` | linear by count |
| `scale = "log"`, `start`, `stop`, `count` | logarithmic |

Logarithmic scale requires `count`, not `step`: equal steps in log space are not
equal steps in linear space, and silently reinterpreting one as the other would
be a trap. The parser raises rather than guessing.

A saved spec keeps whichever form it was declared in: a linear or logarithmic
range is written back as a range, not unrolled into a point list. Unrolling would
turn a three-line declaration into hundreds of numbers and hide the intent. The
compact form is only used when it still regenerates exactly the same values, so a
spec edited in the GUI falls back to explicit points rather than silently
changing the sweep.

### Derived symbols and viability constraints

Swept parameters are not always independent. In the unit-cell project the pillar
is an ellipse rotated 45 degrees to the array axes, sitting in a square cell of
period `P`; its axis-aligned bounding box has half-extent
`sqrt((a**2 + b**2)/2)` with `b = a/ratio`, so the semi-major axis is capped by

```
a <= (P/2) * sqrt(2) / sqrt(1 + 1/ratio**2)
```

which grows with `ratio`. Sweeping one `a` range across several ratios therefore
computes cells whose ellipse does not fit, and pays solver time for them.

A spec may carry derived symbols and any number of conditions:

```toml
[constants]
P_ratio   = 0.4
lambda0   = 9.9931                  # 299.792458/30 mm
P         = "P_ratio * lambda0"
a_max     = "P/2 * sqrt(2) / sqrt(1 + 1/ratio**2)"
clearance = 0.01
a_limit   = "a_max - clearance"

[[constraint]]
expr = "a <= a_limit"
```

- A `[constants]` value is either a number or an expression in quotes. Entries
  are evaluated in declaration order, so a later one may use an earlier one.
- Any entry may mention a swept parameter; it is then re-evaluated per
  configuration. Symbols are never written to CST, they only make conditions
  readable.
- A `[constants]` name that collides with a swept parameter is refused rather
  than silently shadowing it. `H_base = 0.6` as a constant while `H_base` is also
  a `[[parameter]]` is an error; the parameter is already in scope.
- Every `[[constraint]]` must hold for a configuration to run. All of them are
  ANDed. Over-filtering to zero runs is allowed but reported.
- Run IDs are assigned after filtering, so they are contiguous `1..N`. A gap
  would suggest a run was lost.
- Names in a condition are checked at parse time; unknown names are an error, so
  a typo does not silently drop every configuration.

Expressions are evaluated by a whitelisted AST walker, not `eval`. Arithmetic,
comparisons, `and`/`or`/`not`, and the functions `sqrt, hypot, exp, log, log10,
log2, sin, cos, tan, asin, acos, atan, atan2, degrees, radians, floor, ceil, abs,
min, max` are available; constants `pi` and `e` are predefined. Attributes,
subscripts, lambdas, comprehensions, calls to anything not on that list and
keyword arguments are rejected with a `SpecError`, so a spec file cannot execute
code.

The GUI has a "Constants and constraints" panel with one text box for each, and
re-previews the run count 300 ms after typing stops.

## Touchstone output

One file per run, named `{prefix}-{run_id:04d}.s{np}`. The port count is inferred
from the results, so a three-port structure produces `.s3p` with no configuration.

**Terms are discovered by default.** The runner enumerates every S-parameter in
the results tree and orders them by parsing the port indices out of each name, so
it works for Floquet ports (`SZmax(1),Zmax(2)`), plain waveguide ports (`S1,2`)
and any port count. Set `output.touchstone.terms` explicitly only when discovery
cannot be trusted, e.g. when the tree holds S-parameters from several port
groups.

**No CST Touchstone export is used.** CST's own exporter has a tendency to stall;
the runner reads the result items directly and writes the file itself.

**Reference impedance.** CST records the impedance actually used, which for a
Floquet port is the free-space wave impedance rather than 50 ohm. `ref_ohms = 0`
keeps that value and writes the data unchanged, because converting a unit-cell
Floquet S-parameter away from its own reference would replace the physical
quantity with a different one. A positive value renormalises, for readers who
assume a 50 ohm system.

Zero rather than `null` because TOML has no null: `ref_ohms = null` is a parse
error, so a spec written that way would not survive a save-and-reload through the
GUI.

## Result navigator

`result_navigator.csv` is written incrementally and flushed after every run, in
the same tab-separated, fully quoted format the data processor already reads. A
crashed or aborted sweep therefore leaves a valid partial result set.

## Solver stage reporting

`--stages` polls CST for its current solver stage and prints changes:

```
  run    17  stage: Adaptive meshing  pass 2
  run    17  stage: Solving
  run    17  stage: Storing results
```

Off by default: on a 3000-run sweep it produces far more lines than the per-run
output it accompanies. Useful when a solve is unexpectedly slow or appears stuck,
or when the run count is small.

The stage summary is built from whatever `get_solver_run_info()` returns. Its
keys are not documented and differ between solver types, so the summariser looks
for the common ones and falls back to printing the raw dictionary — which is what
shows the actual key names if they turn out to be different.

The GUI exposes the same thing as a "Show solver stages" checkbox.

## Session reuse

The project is opened once and held for the whole sweep. Opening costs several
seconds, so doing it per configuration would dominate the runtime on a large
sweep.

`StartMode.ExistingOrNew` attaches to a running CST instance when one is
available, so the GUI picks up whatever you have open by hand.

`save(include_results=False)` is the default on purpose: accumulating results in
the project file is what makes CST slow down dramatically as a sweep progresses.

## Failure handling

A failed solve is logged and skipped by default, so one bad configuration does
not destroy an overnight run. `--stop-on-error` restores the opposite behaviour
for debugging. Failures are listed at the end.
