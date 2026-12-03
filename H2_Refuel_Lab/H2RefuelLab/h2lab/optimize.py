"""Strategy sweeps: fill time vs. peak temperature vs. precooling energy."""
from dataclasses import replace

import numpy as np

from .model import Params, simulate
from .vehicles import C_TO_K, Station


def sweep(base: Params, rates_MPa_min=(5, 10, 15, 20, 25, 30, 35, 40),
          precools_C=(-40, -35, -30, -25, -20, -10, 0)):
    """Run a fixed-ramp fill for every (precool, ramp rate) pair, plus the adaptive
    controller at each precool. Returns a list of dict rows."""
    rows = []
    for Tp in precools_C:
        st = replace(base.station, T_precool=Tp + C_TO_K)
        cases = [("ramp", r) for r in rates_MPa_min] + [("adaptive", None)]
        for ctl, rate in cases:
            p = replace(base, station=st, control=ctl, faults=[], soak_time=0.0,
                        ramp_rate=(rate or 20) * 1e6 / 60)
            r = simulate(p, n_out=120)
            ok = r.stop_reason == "target reached"
            rows.append(dict(precool_C=Tp, control=ctl, rate=rate, time_s=r.t_end_process,
                             peak_T_C=float(r.T_C.max()), soc=float(r.soc[-1]),
                             energy_kWh=float(r.y[12][-1] / 3.6e6), feasible=ok, stop=r.stop_reason))
    return rows


def pareto(rows):
    """Feasible fills that no other feasible fill beats on BOTH time and energy."""
    f = [r for r in rows if r["feasible"]]
    front = []
    for r in f:
        if not any((o["time_s"] <= r["time_s"] and o["energy_kWh"] <= r["energy_kWh"]) and
                   (o["time_s"] < r["time_s"] or o["energy_kWh"] < r["energy_kWh"]) for o in f):
            front.append(r)
    return sorted(front, key=lambda r: r["time_s"])
