# LVAD Speed-Controller Comparison

Lumped-parameter (7-chamber) cardiovascular model comparing five LVAD speed
controllers — Fixed 3700 RPM, MAP-PID, Preload-PID, FASMC, SPC — over a 600 s
rest / exercise / recovery protocol.

## One source of truth

The simulation logic lives in four importable modules. The notebook does
**analysis only** (metrics, tables, figures). There is nothing to "keep in
sync": the notebook imports the modules, it never re-defines them.

```
exercise_protocol.py   smooth_param, ExerciseProtocol           (no deps on the others)
controllers.py         FuzzySMController, SynchronizedPulsatile  (no deps on the others)
        │  └────────────┐
        ▼               ▼
cardio_model.py        target, CardioModel  (imports both above; Controllers 1&2 are methods)
        │
        ▼
analysis.py            run configs, palette, PHASES, figure style, beat extractors, run_all_models
        │
        ▼
lvad_analysis.ipynb    from analysis import *  →  figures + LaTeX tables
```

Import graph is acyclic. To change physics or a controller, edit the `.py`
file — never paste logic back into a cell.

> Equivalence: the refactor reproduces the original notebook's results
> bit-for-bit (max difference 0.0 across rpm, pressures, volumes, LVEDP, CO for
> all six configs). It is a reorganisation, not a re-derivation.

## Run locally

```bash
pip install -r requirements.txt
jupyter lab lvad_analysis.ipynb      # run cells top-to-bottom
```

Keep the notebook in the same folder as the four `.py` files.

## Run on Colab

Open `lvad_analysis.ipynb` in Colab. The first cell installs deps and checks
the modules are importable. Colab's runtime can't see your local files, so make
the four `.py` files visible — pick **one** (uncomment it in cell 1):

- **A — GitHub (recommended for the papers).** `git clone` your repo, then
  `sys.path.insert(0, 'lvad')`. Reproducible and version-pinned for reviewers.
- **B — Google Drive.** `drive.mount(...)` then add the folder holding the
  `.py` files to `sys.path`.
- **C — Manual upload.** Drag the four `.py` files into the Colab file panel.

Then run top-to-bottom. `SIM_T_MAX = 600.0` is the full protocol; set `120.0`
for a fast 0-40-80-120 s smoke run (ramp midpoints scale automatically).

## Files

| file | role |
|---|---|
| `cardio_model.py` | ODE plant + 600 s Euler loop; Controllers 1 & 2 inlined as methods |
| `controllers.py` | FASMC (fuzzy sliding-mode) and SPC (synchronized pulsatile) classes |
| `exercise_protocol.py` | parameter tables + sigmoid rest→exercise blend |
| `analysis.py` | everything the figure cells share; `run_all_models()` runs all 7 |
| `lvad_analysis.ipynb` | analysis-only notebook (metrics A/B/RV/C/D/R/E/F/G) |
| `requirements.txt` | dependencies (floors, not hard pins) |
