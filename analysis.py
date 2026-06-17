"""
analysis.py
===========
Shared, reusable analysis infrastructure for the LVAD controller comparison.

This holds the things the metric notebooks all need but should not each
re-define: the run configurations, the colour palette, the phase windows, the
beat-by-beat extractors, and a one-call helper that runs every model.

Import it at the top of the analysis notebook:

    from analysis import *
    comp_models = run_all_models()           # 600 s rest/exercise/recovery

Then each METRICS cell uses comp_models, COMP_PALETTE, CONTROLLERS, BASELINES,
PHASES and the get_beat_by_beat_* functions directly. The figure/table code
itself stays in the notebook (that part is genuinely interactive work).

The beat-extractors below are the canonical "H1" set. Section-specific
extractors (RV pressures, pump flow, etc.) can be added here too as the papers
grow, so there is one home for them instead of duplicates across cells.
"""

import numpy as np
import matplotlib as mpl

# Re-export the engine so a single `from analysis import *` gives the notebook
# everything it needs (some metric cells call smooth_param / target directly).
from exercise_protocol import smooth_param, ExerciseProtocol      # noqa: F401
from controllers import (                                          # noqa: F401
    FuzzySMController, SynchronizedPulsatileController,
)
from cardio_model import CardioModel, target                       # noqa: F401

# ── Phase windows (seconds) for the 600 s protocol ──────────────────────────
PHASES = {
    'Rest':     (0.0,   242.5),
    'Exercise': (242.5, 422.5),
    'Recovery': (422.5, 600.0),
}

# ── Controller run configurations (HF patient + LVAD) ───────────────────────
COMPARISON_CONFIGS = {
    'Fixed 3700':  dict(patient_condition='lv_failure', lvad_add='yes',
                        omega=3700, exercise='yes'),
    'MAP-PID':     dict(patient_condition='lv_failure', lvad_add='yes',
                        omega=3700, controller1='yes', exercise='yes',
                        Kp=12.95, Ki=50),
    'Preload-PID': dict(patient_condition='lv_failure', lvad_add='yes',
                        omega=3700, controller2='yes', exercise='yes',
                        Kp2=150, Ki2=17.07, Kd2=5),
    'FASMC':       dict(patient_condition='lv_failure', lvad_add='yes',
                        omega=3700, controller3='yes', exercise='yes',
                        lambda_val=3.2416, k_eq=0.6710, phi=0.1397),
    'SPC':         dict(patient_condition='lv_failure', lvad_add='yes',
                        omega=3700, controller4='yes', exercise='yes',
                        lambda_val=3.2416, k_eq=0.6710, phi=0.1397,
                        spc_b_rest=594.3, spc_b_ex=1084.2),
}

# ── Non-LVAD reference baselines ─────────────────────────────────────────────
BASELINE_CONFIGS = {
    'Healthy (no LVAD)': dict(patient_condition='healthy',    exercise='yes'),
    'HF (no LVAD)':      dict(patient_condition='lv_failure', exercise='yes'),
}

CONTROLLERS = list(COMPARISON_CONFIGS)      # ranking order
BASELINES = list(BASELINE_CONFIGS)
BASELINE_NAMES = set(BASELINE_CONFIGS)

# ── Consistent colours across every figure ──────────────────────────────────
COMP_PALETTE = {
    'Fixed 3700':        'black',
    'MAP-PID':           'tab:blue',
    'Preload-PID':       'tab:green',
    'FASMC':             'tab:red',
    'SPC':               'tab:purple',
    'Healthy (no LVAD)': 'tab:gray',
    'HF (no LVAD)':      'tab:orange',
}

# ── Shared figure presentation (was redefined in every metrics cell) ─────────
# Applied once on import so any single figure cell runs standalone after
# `from analysis import *`, without depending on an earlier cell having run.
FW = 6.10    # full textwidth (in)  — 441 pt at 300 DPI

PHASE_COLORS = {
    'Rest':     '#4472C4',
    'Exercise': '#C0504D',
    'Recovery': '#9BBB59',
}

PAPER_STYLE = {
    'font.family'       : 'serif',
    'font.size'         : 10,
    'axes.labelsize'    : 11,
    'axes.titlesize'    : 11,
    'xtick.labelsize'   : 9,
    'ytick.labelsize'   : 9,
    'legend.fontsize'   : 9,
    'figure.dpi'        : 150,       # screen preview
    'lines.linewidth'   : 1.8,
    'axes.linewidth'    : 0.8,
    'grid.linewidth'    : 0.5,
    'grid.alpha'        : 0.35,
    'savefig.dpi'       : 300,
    'savefig.bbox'      : 'tight',
    'savefig.pad_inches': 0.05,
}


def apply_paper_style():
    """Apply the thesis figure style. Called once on import; re-callable."""
    mpl.rcParams.update(PAPER_STYLE)


apply_paper_style()


def run_all_models(sim_t_max=600.0, verbose=True):
    """Run every controller and baseline on one identical protocol.

    Returns a dict {name: CardioModel}. Set sim_t_max=120.0 for the short
    0-40-80-120 s protocol; ramp midpoints scale automatically.
    """
    models = {}
    for name, cfg in {**COMPARISON_CONFIGS, **BASELINE_CONFIGS}.items():
        if verbose:
            print(f"Running {name} ...", flush=True)
        models[name] = CardioModel(sim_t_max=sim_t_max, **cfg)
    if verbose:
        print(f"Done. {len(models)} models "
              f"({len(COMPARISON_CONFIGS)} controllers + "
              f"{len(BASELINE_CONFIGS)} baselines).")
    return models


# ─────────────────────────────────────────────────────────────────────────────
# Beat-by-beat extractors (canonical "H1" set)
# ─────────────────────────────────────────────────────────────────────────────
def _beat_times(model, dt=0.001):
    """Common beat-time reconstruction used by every extractor."""
    times = []
    t_cycle = 0.0
    current = 0.0
    for step in range(len(model.baroreflex)):
        T = model.baroreflex[step][3]
        t_cycle += dt
        current += dt
        if t_cycle >= T:
            times.append(current)
            t_cycle -= T
    return times


def get_beat_by_beat_co(model, dt=0.001):
    if not getattr(model, 'flows', None):
        return [], []
    times, co_list = [], []
    t_cycle = 0.0
    current = 0.0
    s = 0.0
    n = 0
    has_lvad = (model.lvad_add == 'yes')
    for step in range(len(model.flows)):
        T = model.baroreflex[step][3]
        Q_av = model.flows[step][0]
        Q_irp = model.flows[step][10] if has_lvad else 0.0
        s += (Q_av + Q_irp)
        n += 1
        t_cycle += dt
        current += dt
        if t_cycle >= T:
            co_list.append((s / n) * 60.0 / 1000.0 if n else 0.0)
            times.append(current)
            t_cycle -= T
            s = 0.0
            n = 0
    return times, co_list


def get_beat_by_beat_map(model):
    if not getattr(model, 'Pao_average_list', None):
        return [], []
    times = _beat_times(model)
    n = min(len(times), len(model.Pao_average_list))
    return times[:n], list(model.Pao_average_list[:n])


def get_beat_by_beat_pi(model):
    times = _beat_times(model)
    src = (model.PI_irp_list
           if model.lvad_add == 'yes' and model.PI_irp_list
           else model.PI_ao_list)
    n = min(len(times), len(src))
    return times[:n], list(src[:n])


def get_beat_by_beat_rpm(model):
    times = _beat_times(model)
    if not model.rpm_history:
        return times, [np.nan] * len(times)
    n = min(len(times), len(model.rpm_history))
    return times[:n], list(model.rpm_history[:n])


def get_beat_by_beat_sv(model, dt=0.001):
    if not getattr(model, 'flows', None):
        return [], []
    times, sv_list = [], []
    t_cycle = 0.0
    current = 0.0
    vol = 0.0
    has_lvad = (model.lvad_add == 'yes')
    for step in range(len(model.flows)):
        T = model.baroreflex[step][3]
        Q_av = model.flows[step][0]
        Q_irp = model.flows[step][10] if has_lvad else 0.0
        vol += (Q_av + Q_irp) * dt
        t_cycle += dt
        current += dt
        if t_cycle >= T:
            sv_list.append(vol)
            times.append(current)
            t_cycle -= T
            vol = 0.0
    return times, sv_list


def get_beat_by_beat_lvedp(model):
    if not getattr(model, 'LVEDP', None):
        return [], []
    times = _beat_times(model)
    n = min(len(times), len(model.LVEDP))
    return times[:n], list(model.LVEDP[:n])


def get_beat_by_beat_lvedv(model):
    """Beat-boundary LV volume = LVEDV (mL). Uses model.LVEDV (stored in __init__)."""
    if not getattr(model, 'LVEDV', None):
        return [], []
    times = _beat_times(model)
    n = min(len(times), len(model.LVEDV))
    return times[:n], list(model.LVEDV[:n])


def get_beat_by_beat_hr(model):
    if not getattr(model, 'baroreflex', None):
        return [], []
    times, hr = [], []
    t_cycle = 0.0
    current = 0.0
    for step in range(len(model.baroreflex)):
        T = model.baroreflex[step][3]
        t_cycle += 0.001
        current += 0.001
        if t_cycle >= T:
            hr.append(60.0 / T)
            times.append(current)
            t_cycle -= T
    return times, hr
