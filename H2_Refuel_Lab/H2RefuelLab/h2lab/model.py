"""Transient model of a hydrogen fuel-cell vehicle tank during refueling or defueling.

Control volumes
---------------
1. Hydrogen gas in the tank (uniform state, real-gas properties from the chosen EOS)
2. Tank liner (thin polymer layer touching the gas)
3. Tank shell (carbon-fiber composite behind the liner)

Governing equations (rigid tank, no shaft work, KE/PE negligible)
----------------------------------------------------------------
    dm/dt        = mdot_in - mdot_out
    dU/dt        = mdot_in * h_in - mdot_out * h - Q_gw          (gas)
    C_l dT_l/dt  = Q_gw - Q_ls                                   (liner)
    C_s dT_s/dt  = Q_ls - Q_sa                                   (shell)
    Q_gw = h_i A_i (T - T_l),  Q_ls = G (T_l - T_s),  Q_sa = UA_o (T_s - T_amb)
    T, P = EOS(rho = m/V, u = U/m)

Valve: compressible orifice, mdot = CdA * opening * sqrt(rho_up P_up) * psi(P_down/P_up)
Inner heat transfer: forced convection driven by the inlet jet,
    h_i = h_nat + h_jet * (mdot / mdot_ref)^0.67   (Re^0.67 scaling of jet-driven correlations)

Controllers (fill)
------------------
    manual   : fixed valve opening
    ramp     : station follows a fixed average pressure ramp rate (APRR), like a J2601 table fill
    adaptive : PI controller that speeds the ramp up or slows it down in real time to hold the
               MEASURED gas temperature just under a setpoint (MC-formula-like intelligent filling)
Controllers (defuel): manual opening, or adaptive (keeps gas above a minimum-temperature setpoint).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import List, Optional

import numpy as np
from scipy.integrate import solve_ivp

from .eos import RHO_REF_H70, get_eos
from .vehicles import (C_TO_K, P_MAX_J2601, T_MAX_J2601, T_MIN_J2601, VEHICLES, Station, Vehicle)

K_H2 = 1.41            # ratio of specific heats used in the orifice equation
MDOT_REF = 0.05        # reference flow for the jet heat-transfer correlation [kg/s]
P_BAND = 3e6           # pressure band of the valve's tracking controller [Pa]

# ---- hardware options --------------------------------------------------------
# Control-valve trim: flow-area fraction f as a function of stem position x (0..1)
VALVE_TYPES = {
    "linear": "Linear trim (f = x)",
    "equal_pct": "Equal-percentage trim (f = R^(x−1), R = 30)",
    "quick_open": "Quick-opening trim (f = √x)",
}
VALVE_R = 30.0


def valve_area_fraction(x: float, kind: str) -> float:
    x = min(max(x, 0.0), 1.0)
    if x <= 0.0:
        return 0.0
    if kind == "equal_pct":
        return VALVE_R ** (x - 1.0)
    if kind == "quick_open":
        return math.sqrt(x)
    return x


# Tank inlet (injector) geometry. The jet-driven heat-transfer coefficient scales with the
# jet Reynolds number Re = 4 (mdot/n) / (pi d mu), i.e. h ~ Re^0.67 (Woodfield/Monde-type
# correlations). C is a geometry factor (a tilted jet scrubs the wall), and 'strat' is a
# stratification factor for low-momentum inlets: the hot spot runs above the mixed mean.
INLETS = {
    "axial":    dict(name="Straight axial nozzle, 3 mm", d=3.0e-3, n=1, C=1.00, strat=0.00),
    "narrow":   dict(name="Narrow high-velocity jet, 1.5 mm", d=1.5e-3, n=1, C=1.00, strat=0.00),
    "tilted":   dict(name="Tilted nozzle aimed at the wall, 3 mm", d=3.0e-3, n=1, C=1.35, strat=0.00),
    "multi":    dict(name="Multi-hole spreader, 4 × 2 mm", d=2.0e-3, n=4, C=1.00, strat=0.02),
    "diffuser": dict(name="Low-velocity diffuser, 8 mm", d=8.0e-3, n=1, C=1.00, strat=0.08),
}
D_REF = 3.0e-3          # reference nozzle diameter for the jet correlation [m]
CD_NOZZLE = 0.85
P_ATM = 0.101325e6

FAULT_LABELS = {
    "precooler_failure": "Precooler failure",
    "supply_drop": "Station supply pressure drop",
    "valve_stuck_open": "Control valve fails open (excess flow)",
    "valve_closure": "Emergency stop (valve slams shut)",
    "sensor_bias": "Temperature sensor reads low",
    "leak": "Leak at the tank fitting",
    "filter_clog": "Clogged inlet filter",
    "comm_loss": "Vehicle communication lost",
}


@dataclass
class Fault:
    kind: str
    time: float
    value: float = 0.0          # supply_drop: new pressure [Pa]; sensor_bias: error [K];
                                # leak: hole diameter [m]; filter_clog: open-area fraction left


@dataclass
class Params:
    mode: str = "fill"                          # 'fill' or 'defuel'
    eos: str = "coolprop"
    vehicle: Vehicle = field(default_factory=lambda: VEHICLES["mirai"])
    station: Station = field(default_factory=Station)
    T_amb: float = 25 + C_TO_K
    P0: float = 2e6                             # initial tank pressure [Pa]
    T0: Optional[float] = None                  # initial gas temperature (None = ambient)
    control: str = "ramp"                       # 'manual', 'ramp', 'adaptive'
    opening: float = 1.0                        # manual valve opening 0..1
    ramp_rate: float = 25e6 / 60                # APRR for 'ramp' [Pa/s]
    T_setpoint: float = 80 + C_TO_K             # adaptive fill: target max measured gas T [K]
    T_setpoint_low: float = -35 + C_TO_K        # adaptive defuel: target min measured gas T [K]
    ramp_max: float = 60e6 / 60                 # adaptive: fastest allowed ramp [Pa/s]
    soc_target: float = 0.98                    # fill ends here
    P_back: float = 0.101325e6                  # defuel: vent/back pressure [Pa]
    P_end_defuel: float = 5e6                   # defuel ends at this tank pressure [Pa]
    T_max: float = T_MAX_J2601
    T_min: float = T_MIN_J2601
    P_max: float = P_MAX_J2601
    trip_on_limit: bool = True                  # safety system stops the process at a limit
    valve_type: str = "linear"                  # control-valve trim (see VALVE_TYPES)
    inlet: str = "axial"                        # tank injector geometry (see INLETS)
    prv: bool = False                           # pressure relief valve on the tank
    prv_set: float = 85e6                       # PRV set (cracking) pressure [Pa]
    prv_cda: float = 2.0e-6                     # PRV fully-lifted flow area x Cd [m^2]
    fallback_rate: float = 10e6 / 60            # ramp used when vehicle communication is lost [Pa/s]
    chill_cap: float = 100e3                    # precooler cooling capacity: max heat it can pull from the gas [W]
    mdot_max: float = 0.100                     # dispenser flow limit [kg/s] (0.1 kg/s = effectively no limit)
    comm_soc_cap: float = 0.95                  # non-communication fills stop at this SOC
    soak_time: float = 0.0                      # keep simulating with valve shut after the end [s]
    h_nat: float = 80.0                         # inner natural-convection coefficient [W/m^2-K]
    h_jet: float = 600.0                        # inner jet-driven coefficient at MDOT_REF [W/m^2-K]
    heat_transfer: bool = True                  # False = adiabatic (for validation)
    t_max: float = 1800.0                       # safety cap on simulated time [s]
    faults: List[Fault] = field(default_factory=list)
    rtol: float = 1e-7
    atol: float = 1e-9

    def __post_init__(self):
        if self.T0 is None:
            self.T0 = self.T_amb


# ----------------------------------------------------------------------------
# Valve
# ----------------------------------------------------------------------------
def orifice_mdot(cda: float, rho_up: float, p_up: float, p_down: float, k: float = K_H2) -> float:
    """Compressible orifice flow with the upstream density from the real-gas EOS.
    Reduces exactly to the ideal-gas orifice equation when rho_up = P_up/(R T_up)."""
    if cda <= 0 or p_up <= p_down:
        return 0.0
    r = p_down / p_up
    r_crit = (2 / (k + 1)) ** (k / (k - 1))
    if r <= r_crit:
        psi = math.sqrt(k) * (2 / (k + 1)) ** ((k + 1) / (2 * (k - 1)))
    else:
        psi = math.sqrt(2 * k / (k - 1) * (r ** (2 / k) - r ** ((k + 1) / k)))
    return cda * math.sqrt(rho_up * p_up) * psi


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
STATE_NAMES = ["m", "U", "Tw", "Ts", "Pset", "I", "Min", "Mout", "Hin", "Hout", "Qgw", "Qwa", "Ecool"]
IX = {n: i for i, n in enumerate(STATE_NAMES)}


class TankModel:
    def __init__(self, p: Params):
        self.p = p
        self.eos = get_eos(p.eos)
        self.V = p.vehicle.V
        self.Ai = p.vehicle.area_inner
        self.Cl = p.vehicle.C_liner
        self.Cs = p.vehicle.C_shell
        self.Gls = p.vehicle.G_ls
        self.UAo = p.vehicle.UA_out
        self._hin_cache = {}

    # -- faults ---------------------------------------------------------------
    def active(self, t: float) -> dict:
        a = {}
        for f in self.p.faults:
            if f.time <= t + 1e-9:
                a[f.kind] = f
        return a

    # -- station inlet ----------------------------------------------------------
    def inlet(self, t: float, act: dict):
        """Supply pressure, inlet temperature, inlet enthalpy, precooling COP."""
        st = self.p.station
        P_s = act["supply_drop"].value if "supply_drop" in act else st.P_supply
        T_in = st.T_precool
        if "precooler_failure" in act:     # outlet warms toward ambient, time constant 20 s
            tau = 20.0
            T_in = self.p.T_amb - (self.p.T_amb - st.T_precool) * math.exp(-(t - act["precooler_failure"].time) / tau)
        rho_in, h_in = self._state_in(P_s, T_in)
        return P_s, T_in, rho_in, h_in

    def _state_in(self, P_s, T_in):
        """Density and enthalpy of the gas entering the tank (cached on rounded P, T)."""
        key = (round(P_s), round(T_in, 3))
        if key not in self._hin_cache:
            rho_in = self.eos.rho_PT(P_s, T_in)
            self._hin_cache[key] = (rho_in, self.eos.h(rho_in, T_in))
            if len(self._hin_cache) > 4000:
                self._hin_cache.clear()
        return self._hin_cache[key]

    # -- everything the RHS and post-processing need ---------------------------
    def aux(self, t: float, y, act: Optional[dict] = None) -> dict:
        p = self.p
        if act is None:
            act = self.active(t)
        m, U, Tw, Ts, Pset, I = y[0], y[1], y[2], y[3], y[4], y[5]
        rho = m / self.V
        u = U / m
        T, P = self.eos.state(rho, u)
        bias = act["sensor_bias"].value if "sensor_bias" in act else 0.0
        T_meas = T - bias

        # ---- valve opening ------------------------------------------------------
        # ramp/adaptive fill: a fast inner loop opens the valve to make tank pressure
        # track the setpoint Pset; the outer loop (below) decides how fast Pset rises.
        if p.mode == "fill":
            opening = p.opening if p.control == "manual" else min(max((Pset - P) / P_BAND, 0.0), 1.0)
        else:
            opening = p.opening        # adaptive defuel overrides this below
        e = 0.0
        if p.mode == "defuel" and p.control == "adaptive":
            opening = 1.0              # predict at full opening, then decide (below)
        opening = self._fault_valve(opening, act)

        flows = self._flows(t, act, opening, rho, u, T, P, Tw, Ts)

        # ---- outer loop: model-predictive temperature control ----------------------
        # The controller predicts the measured temperature 20 s ahead from the energy
        # balance (du/dt = [mdot_in (h_in - u) - mdot_out (h - u) - Q_gw] / m) and runs a
        # PI law on that prediction, so it slows the ramp BEFORE the gas gets too hot.
        dudt = (flows["mdot_in"] * (flows["h_in"] - u) - flows["mdot_out"] * (flows["h"] - u) - flows["Q_gw"]) / m
        T_pred = T_meas + 20.0 * dudt / CV_APPROX
        rate = 0.0
        if p.mode == "fill" and p.control == "ramp":
            rate = p.ramp_rate
        elif p.mode == "fill" and p.control == "adaptive":
            e = (p.T_setpoint - T_pred) / 10.0
            rate = p.ramp_max * min(max(0.35 * e + 0.05 * I, 0.0), 1.0)
            if "comm_loss" in act:          # no tank temperature from the car: fixed fallback ramp
                rate, e = p.fallback_rate, 0.0
        elif p.mode == "defuel" and p.control == "adaptive":
            e = (T_pred - p.T_setpoint_low) / 10.0
            opening = self._fault_valve(min(max(0.5 + 0.5 * e + 0.05 * I, 0.02), 1.0), act)
            flows = self._flows(t, act, opening, rho, u, T, P, Tw, Ts)
        mdot_in, mdot_out, h_in, T_in, P_s = (flows[k] for k in ["mdot_in", "mdot_out", "h_in", "T_in", "P_s"])
        h, h_i, Q_gw, Q_ls, Q_wa, q_cool = (flows[k] for k in ["h", "h_i", "Q_gw", "Q_ls", "Q_wa", "q_cool"])

        strat = INLETS[p.inlet]["strat"]
        T_in_now = flows["T_in"] if p.mode == "fill" else T
        T_hot = T + strat * max(T - T_in_now, 0.0) * (1.0 if (mdot_in > 0 or p.mode == "defuel") else 0.3)
        return dict(T_hot=T_hot, mdot_leak=flows["mdot_leak"], mdot_prv=flows["mdot_prv"], prv_lift=flows["prv_lift"],
                    cda=flows["cda"], T=T, P=P, rho=rho, u=u, h=h, Tw=Tw, Ts=Ts, Q_ls=Q_ls, T_meas=T_meas, T_pred=T_pred, opening=opening, rate=rate, e=e,
                    mdot_in=mdot_in, mdot_out=mdot_out, h_in=h_in, T_in=T_in, P_s=P_s, h_i=h_i,
                    Q_gw=Q_gw, Q_wa=Q_wa, q_cool=q_cool, soc=rho / RHO_REF_H70)

    def _fault_valve(self, opening, act):
        if "valve_stuck_open" in act:
            opening = 1.0
        if "valve_closure" in act or getattr(self, "_shut", False):
            opening = 0.0
        return opening

    def _flows(self, t, act, opening, rho, u, T, P, Tw, Ts):
        p = self.p
        inl = INLETS[p.inlet]
        # station control valve (trim characteristic) in series with the tank injector nozzle
        cda_v = p.station.CdA * valve_area_fraction(opening, p.valve_type)
        if "filter_clog" in act:
            cda_v *= act["filter_clog"].value
        cda_n = CD_NOZZLE * inl["n"] * math.pi * inl["d"] ** 2 / 4
        cda = 0.0 if cda_v <= 0 else 1.0 / math.sqrt(1.0 / cda_v ** 2 + 1.0 / cda_n ** 2)
        mdot_in = mdot_out = 0.0
        P_s, T_in, rho_in, h_in = self.inlet(t, act)
        if p.mode == "fill":
            mdot_in = min(orifice_mdot(cda, rho_in, P_s, P), p.mdot_max)
            # Precooler capacity: gas leaves the bank at ambient, and the chiller can only remove
            # chill_cap watts. If mdot*cp*(T_amb - T_set) exceeds that, the outlet runs warmer:
            # T_in = T_amb - chill_cap / (mdot*cp). Warmer gas is less dense, so mdot drops a little;
            # two fixed-point passes settle it.
            for _ in range(2):
                need = mdot_in * CP_EFF * (p.T_amb - T_in)
                if mdot_in <= 0 or need <= p.chill_cap:
                    break
                T_in = max(T_in, p.T_amb - p.chill_cap / (mdot_in * CP_EFF))
                rho_in, h_in = self._state_in(P_s, T_in)
                mdot_in = min(orifice_mdot(cda, rho_in, P_s, P), p.mdot_max)
        else:
            mdot_out = orifice_mdot(cda, rho, P, p.P_back)
        mdot_leak = 0.0
        if "leak" in act:
            d = act["leak"].value
            mdot_leak = orifice_mdot(0.62 * math.pi * d * d / 4, rho, P, P_ATM)
        mdot_prv, prv_lift = 0.0, 0.0
        if p.prv and P > p.prv_set:
            prv_lift = min((P - p.prv_set) / (0.04 * p.prv_set), 1.0)     # full lift at 4% overpressure
            mdot_prv = orifice_mdot(p.prv_cda * prv_lift, rho, P, P_ATM)
        mdot_vent = mdot_out
        mdot_out = mdot_out + mdot_leak + mdot_prv
        h = u + P / rho                       # enthalpy of gas leaving = tank state
        mdot_jet = mdot_in + mdot_vent        # flow through the injector drives the mixing
        if p.heat_transfer:
            re_ratio = (mdot_jet / inl["n"]) / MDOT_REF * (D_REF / inl["d"])
            h_i = p.h_nat + p.h_jet * inl["C"] * re_ratio ** 0.67 * inl["n"] ** 0.5
            Q_gw = h_i * self.Ai * (T - Tw)
            Q_ls = self.Gls * (Tw - Ts)
            Q_wa = self.UAo * (Ts - p.T_amb)
        else:
            h_i = Q_gw = Q_ls = Q_wa = 0.0
        q_cool = 0.0
        if p.mode == "fill" and mdot_in > 0 and T_in < p.T_amb:
            T_hot = p.T_amb + 15.0
            cop = p.station.carnot_fraction * T_in / (T_hot - T_in)
            q_cool = mdot_in * CP_EFF * (p.T_amb - T_in) / cop
        return dict(mdot_in=mdot_in, mdot_out=mdot_out, h_in=h_in, T_in=T_in, P_s=P_s, h=h, h_i=h_i,
                    Q_gw=Q_gw, Q_ls=Q_ls, Q_wa=Q_wa, q_cool=q_cool, mdot_leak=mdot_leak, mdot_prv=mdot_prv,
                    prv_lift=prv_lift, cda=cda)

    def rhs(self, t, y, act):
        a = self.aux(t, y, act)
        p = self.p
        dPset = 0.0
        dI = 0.0
        if p.mode == "fill" and p.control in ("ramp", "adaptive") and not getattr(self, "_shut", False):
            # setpoint advances at the commanded rate but smoothly stops if it gets more
            # than one band ahead of the tank pressure (prevents wind-up when flow-limited)
            lead = (a["P"] + P_BAND - y[4]) / (0.25 * P_BAND)
            dPset = a["rate"] * min(max(lead, 0.0), 1.0)
            if p.control == "adaptive":
                dI = a["e"] - 0.05 * y[5]          # leaky integrator: no wind-up, no switching
        elif p.mode == "defuel" and p.control == "adaptive":
            dI = a["e"] - 0.05 * y[5]
        return [
            a["mdot_in"] - a["mdot_out"],
            a["mdot_in"] * a["h_in"] - a["mdot_out"] * a["h"] - a["Q_gw"],
            (a["Q_gw"] - a["Q_ls"]) / self.Cl if p.heat_transfer else 0.0,
            (a["Q_ls"] - a["Q_wa"]) / self.Cs if p.heat_transfer else 0.0,
            dPset, dI,
            a["mdot_in"], a["mdot_out"],
            a["mdot_in"] * a["h_in"], a["mdot_out"] * a["h"],
            a["Q_gw"], a["Q_wa"], a["q_cool"],
        ]

    # -- events -----------------------------------------------------------------
    def events(self, act):
        p = self.p
        ev = []

        def done(t, y, *_):
            a = self.aux(t, y, act)
            if p.mode == "fill":
                tgt = min(p.soc_target, p.comm_soc_cap) if "comm_loss" in act else p.soc_target
                return a["soc"] - tgt
            return p.P_end_defuel - a["P"]
        done.terminal, done.direction = True, 1
        ev.append(("target reached", done))

        def tmax(t, y, *_):
            return self.aux(t, y, act)["T_hot"] - p.T_max
        tmax.terminal, tmax.direction = p.trip_on_limit, 1
        ev.append(("temperature limit (high) — safety trip", tmax))

        def tmin(t, y, *_):
            return p.T_min - self.aux(t, y, act)["T"]
        tmin.terminal, tmin.direction = p.trip_on_limit, 1
        ev.append(("temperature limit (low) — safety trip", tmin))

        def pmax(t, y, *_):
            return self.aux(t, y, act)["P"] - p.P_max
        pmax.terminal, pmax.direction = p.trip_on_limit, 1
        ev.append(("pressure limit — safety trip", pmax))

        def stalled(t, y, *_):
            a = self.aux(t, y, act)
            return (a["mdot_in"] + a["mdot_out"]) - 1e-6 if t > 5 else 1.0
        stalled.terminal, stalled.direction = True, -1
        ev.append(("flow stopped", stalled))
        return ev


CP_EFF = 14_300.0   # cp of H2 used for the precooler duty estimate [J/kg-K]
CV_APPROX = 10_200.0  # cv used only by the controller's temperature predictor [J/kg-K]


# ----------------------------------------------------------------------------
# Result container
# ----------------------------------------------------------------------------
@dataclass
class Result:
    t: np.ndarray
    y: np.ndarray
    a: dict                 # arrays of auxiliary quantities
    stop_reason: str
    t_end_process: float    # when filling/defuel ended (before any soak)
    params: Params
    eos_name: str

    def __getattr__(self, name):
        a = self.__dict__.get("a", {})
        if name in a:
            return a[name]
        if name in IX:
            return self.__dict__["y"][IX[name]]
        raise AttributeError(name)

    @property
    def stop_time(self):
        return float(self.t[-1])

    @property
    def mass(self):
        return self.y[IX["m"]]

    @property
    def T_C(self):
        return self.a["T"] - C_TO_K

    @property
    def P_MPa(self):
        return self.a["P"] / 1e6

    def residuals(self):
        """Relative mass and energy residuals (gas CV and gas+wall CV)."""
        y = self.y
        v = self.params.vehicle
        Cl, Cs = (v.C_liner, v.C_shell) if self.params.heat_transfer else (0.0, 0.0)
        m, U, Tw, Ts = y[IX["m"]], y[IX["U"]], y[IX["Tw"]], y[IX["Ts"]]
        Min, Mout, Hin, Hout, Qgw, Qwa = (y[IX[k]] for k in ["Min", "Mout", "Hin", "Hout", "Qgw", "Qwa"])
        rm = (m - m[0]) - (Min - Mout)
        rg = (U - U[0]) - (Hin - Hout - Qgw)
        rt = (U - U[0] + Cl * (Tw - Tw[0]) + Cs * (Ts - Ts[0])) - (Hin - Hout - Qwa)
        ms = max(m[0], Min.max(), Mout.max())
        es = max(abs(U[0]), np.abs(Hin).max(), np.abs(Hout).max(), 1.0)
        return rm / ms, rg / es, rt / es


# ----------------------------------------------------------------------------
# Solver
# ----------------------------------------------------------------------------
def simulate(p: Params, n_out: int = 400) -> Result:
    """Integrate with RK45. Runs are split at fault times (step changes happen between
    solver segments); terminal events end the process; an optional soak phase follows
    with the valve shut, so the gas can be watched cooling or warming back toward ambient."""
    mdl = TankModel(p)
    eos = mdl.eos
    rho0 = eos.rho_PT(p.P0, p.T0)
    m0 = rho0 * mdl.V
    U0 = m0 * eos.u(rho0, p.T0)
    # tank wall starts in equilibrium with the gas
    y0 = np.array([m0, U0, p.T0, p.T0, p.P0, 0, 0, 0, 0, 0, 0, 0, 0], float)

    t_cap = p.t_max
    f_times = sorted({f.time for f in p.faults if 0 < f.time < t_cap})
    edges = [0.0] + f_times + [t_cap]

    ts, ys = [np.array([0.0])], [y0[:, None]]
    stop_reason = "time limit"
    mdl._shut = False
    for t0, t1 in zip(edges[:-1], edges[1:]):
        act = mdl.active(t0)
        if "valve_closure" in act:            # emergency stop ends the process immediately
            stop_reason = "emergency stop (valve slammed shut)"
            break
        named = mdl.events(act)
        sol = solve_ivp(mdl.rhs, (t0, t1), y0, method="RK45", args=(act,), rtol=p.rtol, atol=p.atol,
                        max_step=1.0, events=[f for _, f in named])
        ts.append(sol.t[1:]); ys.append(sol.y[:, 1:])
        y0 = sol.y[:, -1]
        if sol.status == 1:
            hits = [(te[0], i) for i, te in enumerate(sol.t_events) if len(te) and named[i][1].terminal]
            if hits:
                stop_reason = named[min(hits)[1]][0]
                break
    t_end_process = float(ts[-1][-1])

    if p.soak_time > 0:
        mdl._shut = True
        act = mdl.active(t_end_process)
        sol = solve_ivp(mdl.rhs, (t_end_process, t_end_process + p.soak_time), y0, method="RK45",
                        args=(act,), rtol=p.rtol, atol=p.atol, max_step=5.0)
        ts.append(sol.t[1:]); ys.append(sol.y[:, 1:])

    t = np.concatenate(ts)
    Y = np.concatenate(ys, axis=1)
    # resample to a uniform grid for plotting/animation (keeps exact end points)
    tg = np.linspace(0, t[-1], n_out)
    Yg = np.vstack([np.interp(tg, t, Y[i]) for i in range(Y.shape[0])])

    keys = ["T", "P", "rho", "Tw", "Ts", "Q_ls", "T_meas", "T_pred", "opening", "rate", "mdot_in", "mdot_out", "T_in", "P_s",
            "h_i", "Q_gw", "Q_wa", "q_cool", "soc", "h_in", "h", "u",
            "T_hot", "mdot_leak", "mdot_prv", "prv_lift", "cda"]
    A = {k: np.zeros(n_out) for k in keys}
    s = np.zeros(n_out)
    for j in range(n_out):
        mdl._shut = tg[j] > t_end_process + 1e-9
        a = mdl.aux(tg[j], Yg[:, j])
        for k in keys:
            A[k][j] = a[k]
        s[j] = eos.s(a["rho"], a["T"])
    A["s"] = s - s[0]
    A["v"] = 1 / A["rho"]
    return Result(t=tg, y=Yg, a=A, stop_reason=stop_reason, t_end_process=t_end_process, params=p,
                  eos_name=eos.name)


def default_params(**kw) -> Params:
    return Params(**kw)
