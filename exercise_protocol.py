"""
exercise_protocol.py
=====================
Rest -> exercise -> recovery protocol for the lumped-parameter cardiovascular
model. Holds the four parameter tables (healthy/HF x rest/exercise) and the
sigmoid blending logic. Kept separate from CardioModel because the protocol is
a stimulus definition, not part of the cardiovascular plant.

The numerical behaviour is identical to the original inline implementation:
the same sigmoid (smooth_param), the same ramp midpoints (0.42 / 0.68 * t_max),
the same steepness (k = 0.15) and the same dictionaries.
"""

import math


def smooth_param(t, rest_val, ex_val, t_mid_up, t_mid_down, k):
    """Sigmoid-blended parameter between rest and exercise phases.

    blend goes 0 -> 1 -> 0 across the exercise window, so the returned value
    rests at `rest_val`, ramps to `ex_val`, then ramps back.
    """
    alpha_up = 1.0 / (1.0 + math.exp(-k * (t - t_mid_up)))
    alpha_down = 1.0 / (1.0 + math.exp(-k * (t - t_mid_down)))
    blend = alpha_up - alpha_down
    return rest_val + (ex_val - rest_val) * blend


class ExerciseProtocol:
    """Time-varying parameter schedule for the rest/exercise/recovery test.

    Parameters
    ----------
    t_max : float
        Total simulated duration (s). Ramp midpoints scale with it.
    t_mid_up_frac, t_mid_down_frac : float
        Fractions of t_max at which the rest->exercise and exercise->rest
        sigmoids are centred (defaults reproduce the validated protocol).
    k_sigmoid : float
        Sigmoid steepness (higher = sharper transition).
    """

    def __init__(self, t_max, t_mid_up_frac=0.42, t_mid_down_frac=0.68,
                 k_sigmoid=0.15):
        self.t_max = float(t_max)
        self.t_mid_up = self.t_max * t_mid_up_frac
        self.t_mid_down = self.t_max * t_mid_down_frac
        self.k = float(k_sigmoid)

        # ── Rest values (healthy) ──────────────────────────────────────────
        self.rest_h = dict(
            R_svr0=0.62, E_lv_max0=1.8, E_rv_max0=0.6, T0=0.58,
            E_ra_max=0.25, E_la_max=0.25, R_pvr=0.12,
            C_sv=20.5, V0_sv=2500.0, V0_pv=150.0,
            R_sv=0.023, R_pv=0.011, R_MV=0.005, E_lv_min=0.04,
            target_MAP=86.0,
        )
        # ── Exercise values (healthy) ──────────────────────────────────────
        self.ex_h = dict(
            R_svr0=0.62 * 0.5, E_lv_max0=1.8, E_rv_max0=0.6 * 2.0, T0=0.58 * 0.7,
            E_ra_max=0.25 * 1.5, E_la_max=0.25 * 1.5, R_pvr=0.12 * 0.7,
            C_sv=20.5 * 0.72, V0_sv=2500 * 0.85, V0_pv=150 * 0.8,
            R_sv=0.023 * 0.8, R_pv=0.011, R_MV=0.005, E_lv_min=0.04,
            target_MAP=100.0,
        )
        # ── Rest values (LV failure) ───────────────────────────────────────
        self.rest_f = dict(
            R_svr0=0.71, E_lv_max0=0.05, E_rv_max0=0.6, T0=0.52,
            E_ra_max=0.25, E_la_max=0.25, R_pvr=0.14,
            C_sv=20.5, V0_sv=2500.0, V0_pv=150.0,
            R_sv=0.023, R_pv=0.011, R_MV=0.005, E_lv_min=0.04,
            target_MAP=85.0,
        )
        # ── Exercise values (LV failure) ───────────────────────────────────
        self.ex_f = dict(
            R_svr0=0.71 * 0.68, E_lv_max0=0.05 * 1.5, E_rv_max0=0.6 * 1.5, T0=0.52 * 0.82,
            E_ra_max=0.25 * 1.2, E_la_max=0.25 * 1.5, R_pvr=0.14 * 0.8,
            C_sv=20.5 * 0.8, V0_sv=2500 * 0.85, V0_pv=150 * 0.8,
            R_sv=0.023 * 0.8, R_pv=0.011, R_MV=0.005, E_lv_min=0.06,
            target_MAP=95.0,
        )

    def tables(self, patient_condition):
        """Return (rest_dict, exercise_dict) for the given patient condition."""
        if patient_condition == 'healthy':
            return self.rest_h, self.ex_h
        return self.rest_f, self.ex_f

    def level(self, t):
        """Exercise level xi(t) in [0, 1] — the bare sigmoid blend.

        This is the same quantity the controllers use to set CO targets and
        pulsatile amplitude. Returns 0 at rest, 1 at peak exercise.
        """
        au = 1.0 / (1.0 + math.exp(-self.k * (t - self.t_mid_up)))
        ad = 1.0 / (1.0 + math.exp(-self.k * (t - self.t_mid_down)))
        return max(0.0, min(1.0, au - ad))

    def value(self, key, t, patient_condition):
        """Smoothly-blended value of one parameter at time t."""
        rest, ex = self.tables(patient_condition)
        return smooth_param(t, rest[key], ex[key],
                            self.t_mid_up, self.t_mid_down, self.k)
