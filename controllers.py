"""
controllers.py
==============
Stateful LVAD speed controllers used by CardioModel.

Only the two controllers that carry real internal state live here as classes:

    FuzzySMController              -- Controller 3 (FASMC)
    SynchronizedPulsatileController -- Controller 4 (SPC)

Controllers 1 (MAP-PID) and 2 (Preload-PID) are NOT here: they are a dozen
lines of PID arithmetic with almost no state, so they live as private methods
on CardioModel (_apply_map_pid / _apply_preload_pid). Promoting them to classes
would add abstraction without adding clarity.

This module imports nothing from cardio_model, so there is no import cycle.
"""

import math
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


class FuzzySMController:
    """Fuzzy Adaptive Sliding Mode Controller for HeartMate III speed.

    Called ONCE per cardiac cycle (~0.8 s) from inside CardioModel. The fuzzy
    engine adapts the sliding-mode switching gain eta from |sigma| and the
    exercise level; the control law integrates rpm_dot with a boundary layer to
    suppress chattering.
    """

    PI_FLOOR = 0.15   # class-level constant (kept from original)

    def __init__(self, lambda_val=2.0, k_eq=0.5, phi=0.5, rpm_init=3700.0):
        # --- SMC tuning constants ---
        self.lambda_val = lambda_val   # sliding surface slope
        self.k_eq = k_eq               # equivalent control gain
        self.phi = phi                 # boundary-layer thickness for sat()
        self.current_rpm = float(rpm_init)

        # --- Internal memory for finite-difference derivative ---
        self.prev_error = 0.0
        self.prev_CO = 0.0
        self.first_call = True   # skip de/dt on first sample (no history)

        self.setup_fuzzy_system()

    # ------------------------------------------------------------------
    def setup_fuzzy_system(self):
        """Build antecedents, consequent, membership functions, and 9 rules."""

        # --- Universes of discourse ---
        sigma_abs = ctrl.Antecedent(np.arange(0.0, 10.01, 0.1), 'sigma_abs')
        ex_level = ctrl.Antecedent(np.arange(0.0, 1.001, 0.01), 'ex_level')
        eta = ctrl.Consequent(np.arange(0.1, 5.01, 0.05), 'eta')

        # --- Triangular MFs: |sigma| (Small / Medium / Large) ---
        sigma_abs['Small'] = fuzz.trimf(sigma_abs.universe, [0.0, 0.0, 3.0])
        sigma_abs['Medium'] = fuzz.trimf(sigma_abs.universe, [1.5, 4.0, 7.0])
        sigma_abs['Large'] = fuzz.trimf(sigma_abs.universe, [5.0, 10.0, 10.0])

        # --- Triangular MFs: exercise_level (Rest / Transition / Exercise) ---
        ex_level['Rest'] = fuzz.trimf(ex_level.universe, [0.0, 0.0, 0.5])
        ex_level['Transition'] = fuzz.trimf(ex_level.universe, [0.0, 0.5, 1.0])
        ex_level['Exercise'] = fuzz.trimf(ex_level.universe, [0.5, 1.0, 1.0])

        # --- Triangular MFs: eta switching gain ---
        eta = ctrl.Consequent(np.arange(0.1, 50.01, 0.5), 'eta')
        eta['Low'] = fuzz.trimf(eta.universe, [0.1, 0.1, 10.0])
        eta['Medium'] = fuzz.trimf(eta.universe, [5.0, 20.0, 35.0])
        eta['High'] = fuzz.trimf(eta.universe, [20.0, 35.0, 50.0])
        eta['VeryHigh'] = fuzz.trimf(eta.universe, [35.0, 50.0, 50.0])

        # --- 9-rule Mamdani rule base ---
        rules = [
            ctrl.Rule(ex_level['Rest'] & sigma_abs['Small'], eta['Low']),
            ctrl.Rule(ex_level['Rest'] & sigma_abs['Medium'], eta['Medium']),
            ctrl.Rule(ex_level['Rest'] & sigma_abs['Large'], eta['High']),
            ctrl.Rule(ex_level['Transition'] & sigma_abs['Small'], eta['Medium']),
            ctrl.Rule(ex_level['Transition'] & sigma_abs['Medium'], eta['High']),
            ctrl.Rule(ex_level['Transition'] & sigma_abs['Large'], eta['VeryHigh']),
            ctrl.Rule(ex_level['Exercise'] & sigma_abs['Small'], eta['Medium']),
            ctrl.Rule(ex_level['Exercise'] & sigma_abs['Medium'], eta['High']),
            ctrl.Rule(ex_level['Exercise'] & sigma_abs['Large'], eta['VeryHigh']),
        ]

        # Mamdani inference with centroid defuzzification (skfuzzy default)
        self.eta_sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))

        # Store handles (optional, for inspection / plotting)
        self.sigma_abs_ant = sigma_abs
        self.ex_level_ant = ex_level
        self.eta_cons = eta

    # ------------------------------------------------------------------
    def compute_control(self, CO_actual, CO_target, exercise_level,
                        dt, Plv_min, Qirp_min, pi_irp=0.5):
        """Discrete update -- call once per cardiac cycle.

        Returns the new pump speed (rpm), clamped to a hardware floor.
        """
        # 1. Tracking error (L/min)
        e_t = -CO_target + CO_actual
        if abs(e_t) < 0.1:                 # within 0.1 L/min of target
            self.prev_error = e_t
            return self.current_rpm        # hold steady -- no micro-adjustments

        # 2. Numerical de/dt via backward difference
        if self.first_call or dt <= 0:
            de_dt = 0.0
            self.first_call = False
        else:
            de_dt = (e_t - self.prev_error) / dt

        # 3. Sliding surface
        sigma = de_dt + self.lambda_val * e_t
        abs_sigma = float(np.clip(abs(sigma), 0.0, 10.0))   # confine to universe

        # 4. Fuzzy engine -> adaptive switching gain
        self.eta_sim.input['sigma_abs'] = abs_sigma
        self.eta_sim.input['ex_level'] = float(np.clip(exercise_level, 0.0, 1.0))
        try:
            self.eta_sim.compute()
            eta_val = float(self.eta_sim.output['eta'])
        except Exception:
            # Defensive fallback if no rule fires (shouldn't happen, but safe)
            eta_val = 1.0

        # 5. Boundary-layer saturation (chattering abatement)
        s_over_phi = sigma / self.phi
        sat_val = float(np.clip(s_over_phi, -1.0, 1.0))

        # 6. SMC control law:  rpm_dot = -k_eq*sigma - eta*sat(sigma/phi)
        rpm_dot = -self.k_eq * sigma - eta_val * sat_val

        # 7. Euler integrate + slew-rate cap (+/-200 rpm per cycle)
        delta_rpm = float(np.clip(rpm_dot * dt, -200.0, 200.0))
        new_rpm = self.current_rpm + delta_rpm

        # 8. Safety interlocks
        if Plv_min < 2.0:
            new_rpm -= 100.0    # suction prevention
        if Qirp_min < 0.0:
            new_rpm += 50.0     # regurgitation prevention

        # 9. Hardware clamp [3600, +inf) rpm
        self.current_rpm = float(np.clip(new_rpm, 3600.0, None))

        # 10. Save state for next call
        self.prev_error = e_t
        self.prev_CO = CO_actual

        return self.current_rpm


class SynchronizedPulsatileController:
    """Controller 4 -- Synchronized Pulsatile Controller (SPC).

    Governing law, evaluated EVERY timestep inside CardioModel's main loop:

        omega(t) = a + b * sin( 2*pi * t_cycle / T  +  phi )

    where
        a    : base speed (rpm), the beat-averaged output of an INTERNAL
               FuzzySMController run in parallel (a separate instance, not the
               standalone FASMC).
        b    : pulsatile amplitude (rpm), linear in exercise level
               (b_rest at rest -> b_ex at peak).
        T    : cardiac period (s), supplied once per beat.
        phi  : phase offset (rad), refined each beat from the detected
               systole-onset so omega peaks at mid-systole (co-pulsation),
               low-passed to suppress beat-to-beat jitter.

    Because the sine uses t_cycle (intra-beat phase) rather than global time,
    omega completes exactly one sinusoid per cardiac cycle and stays
    phase-locked to systole even as HR changes.

    Safety envelope:
        - base a slew-rate limited to +/-200 rpm per beat (inside the internal
          FASMC's compute_control)
        - anti-suction override:       Plv_min  < 2 mmHg -> a -= 100 rpm
        - anti-regurgitation override: Qirp_min < 0      -> a +=  50 rpm
        - instantaneous rpm clamped to [RPM_MIN, PEAK_MAX]
    """

    RPM_MIN = 3000.0      # diastolic floor (regurgitation edge)
    BASE_MAX = 4100.0     # cap on the BASE speed a
    PEAK_MAX = 5400.0     # ceiling on the INSTANTANEOUS speed
    Q_FLOOR = 5.0         # mL/s -- anti-reflux threshold
    AREFLUX_RAMP = 50.0   # rpm/step speed bump when flow is below the floor

    def __init__(self, b_rest=500.0, b_ex=1000.0, phi_init=-math.pi / 4,
                 rpm_init=3700.0, fasmc_kwargs=None):
        self.b_rest = float(b_rest)
        self.b_ex = float(b_ex)
        self.phi = float(phi_init)
        self._phi_lp = float(phi_init)          # low-passed phase (anti-jitter)
        self.a = float(rpm_init)                 # base speed (rpm)
        self._areflux_floor = self.RPM_MIN
        # Internal FASMC produces the base a(t) -- reused in parallel.
        fk = fasmc_kwargs or dict(lambda_val=2.0, k_eq=0.5, phi=0.5,
                                  rpm_init=rpm_init)
        self.fasmc = FuzzySMController(**fk)

    # ---- amplitude rule ---------------------------------------------------
    def amplitude(self, exercise_level):
        e = max(0.0, min(1.0, exercise_level))
        return self.b_rest + (self.b_ex - self.b_rest) * e

    # ---- base speed a(t): beat-averaged FASMC output (once per beat) ------
    def update_base(self, CO_actual, CO_target, exercise_level, dt,
                    Plv_min, Qirp_min, pi_irp=0.5):
        self.a = self.fasmc.compute_control(
            CO_actual=CO_actual, CO_target=CO_target,
            exercise_level=exercise_level, dt=dt,
            Plv_min=Plv_min, Qirp_min=Qirp_min, pi_irp=pi_irp,
        )
        return self.a

    # ---- phase phi: peak omega at mid-systole (once per beat) -------------
    def update_phase(self, onset_tc, T):
        # End-systole time (s) follows the activation E_n, peaking near
        # t_cycle = 0.2 + 0.15*T. Mid-systole is halfway from onset to there.
        es_tc = 0.2 + 0.15 * T
        mid = onset_tc + 0.5 * (es_tc - onset_tc)
        # Want sine to PEAK (argument = +pi/2) at mid-systole:
        #   2*pi*mid/T + phi = pi/2  ->  phi = pi/2 - 2*pi*mid/T
        phi_target = math.pi / 2.0 - 2.0 * math.pi * (mid / max(T, 1e-6))
        phi_target = (phi_target + math.pi) % (2.0 * math.pi) - math.pi  # wrap
        self._phi_lp = 0.7 * self._phi_lp + 0.3 * phi_target             # low-pass
        self.phi = self._phi_lp
        return self.phi

    # ---- safety overrides on the base a -----------------------------------
    def apply_safety(self, Plv_min, Qirp_min):
        if Plv_min < 2.0:
            self.a -= 100.0
        if Qirp_min < 0.0:
            self.a += 50.0
        self.a = float(np.clip(self.a, self.RPM_MIN, self.PEAK_MAX))
        return self.a

    def instantaneous_omega(self, t_cycle, T, exercise_level, q_irp_prev=None):
        b = self.amplitude(exercise_level)
        w = self.a + b * math.sin(2.0 * math.pi * (t_cycle / max(T, 1e-6)) + self.phi)
        # Bao-style anti-reflux: if pump flow is collapsing, hold/raise speed
        if q_irp_prev is not None and q_irp_prev < self.Q_FLOOR:
            w = max(w, self._areflux_floor)
            self._areflux_floor = min(self._areflux_floor + self.AREFLUX_RAMP,
                                      self.BASE_MAX)
        else:
            self._areflux_floor = self.RPM_MIN
        if w < self.RPM_MIN:
            w = self.RPM_MIN
        elif w > self.PEAK_MAX:
            w = self.PEAK_MAX
        return w
