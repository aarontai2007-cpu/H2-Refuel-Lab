"""Real-world missions. Each one fixes the scenario, unlocks a few controls and is
scored on engineering criteria (time, temperature margin, state of charge, energy)."""
from dataclasses import dataclass, field
from typing import Callable, Dict, List

import numpy as np

# Control-panel defaults every mission starts from (UI units)
BASE = dict(
    mode="Refuel", eos="coolprop", vehicle="mirai", control="adaptive",
    opening_pct=100, ramp_rate=25, T_setpoint_C=80, T_setpoint_low_C=-35,
    precool_C=-40, T_amb_C=25, P0_MPa=2.0, soc_target_pct=98, P_supply_MPa=90,
    T_max_C=85, T_min_C=-40, P_max_MPa=87.5, soak_min=0,
    fault="None", fault_time=60, fault_value=15.0,
    valve_type="linear", inlet="axial", prv=False, prv_set_MPa=85.0, fallback_rate=10.0,
    chill_kW=100.0, mdot_max_gps=100.0, custom_kg=5.0, custom_tanks=2,
)


@dataclass
class Score:
    passed: bool
    score: int
    lines: List[str]


@dataclass
class Mission:
    key: str
    title: str
    tag: str
    brief: str
    values: Dict
    editable: List[str]
    score: Callable
    hint: str = ""


def _fill_score(r, t_limit, soc_min=0.98, T_peak_max=85.0, energy_ref=None, leak_max=None):
    soc_end = float(np.interp(r.t_end_process, r.t, r.soc))
    reached = r.stop_reason == "target reached" and soc_end >= soc_min - 1e-3
    t = r.t_end_process
    Tpk = float(max(r.T_C.max(), (r.a["T_hot"] - 273.15).max()))     # hottest spot in the tank
    E = float(r.y[12][-1] / 3.6e6)
    lost = float(r.y[7][-1] * 1000)                                    # grams lost (leak/relief)
    passed = reached and t <= t_limit and Tpk <= T_peak_max + 1e-6 and (leak_max is None or lost <= leak_max)
    lines = [f"Fill time {t:.0f} s (limit {t_limit:.0f} s)",
             f"Hottest gas in the tank {Tpk:.1f} °C (limit {T_peak_max:.0f} °C)",
             f"State of charge {soc_end*100:.1f}% (need {soc_min*100:.0f}%)",
             f"Precooling energy {E:.2f} kWh",
             f"Outcome: {r.stop_reason}"]
    if leak_max is not None:
        lines.insert(3, f"Hydrogen lost to the leak {lost:.0f} g (limit {leak_max:.0f} g)")
    if not passed:
        return Score(False, 0, lines)
    if leak_max is not None:
        return Score(True, round(60 + 40 * min((leak_max - lost) / (0.25 * leak_max), 1)), lines)
    if energy_ref:   # energy mission: score mostly on energy saved
        s = 55 + 45 * min(max((energy_ref - E) / (energy_ref - 0.45), 0), 1)
    else:
        s = 60 + 20 * min((t_limit - t) / (0.4 * t_limit), 1) + 20 * min((T_peak_max - Tpk) / 8, 1)
    return Score(True, round(s), lines)


def _defuel_score(r, t_limit, T_low=-40.0):
    reached = r.stop_reason == "target reached"
    t, Tmn = r.t_end_process, float(r.T_C.min())
    passed = reached and t <= t_limit and Tmn >= T_low - 1e-6
    lines = [f"Defuel time {t:.0f} s (limit {t_limit:.0f} s)",
             f"Coldest gas temperature {Tmn:.1f} °C (liner limit {T_low:.0f} °C)",
             f"Final pressure {r.P_MPa[-1]:.1f} MPa", f"Outcome: {r.stop_reason}"]
    if not passed:
        return Score(False, 0, lines)
    return Score(True, round(60 + 20 * min((t_limit - t) / (0.4 * t_limit), 1) + 20 * min((Tmn - T_low) / 8, 1)), lines)


MISSIONS: List[Mission] = [
    Mission("standard", "Standard Station Fill", "SAE J2601 baseline",
            "A Toyota Mirai pulls into an H70-T40 station with an almost empty tank (2 MPa). Fill it to 98% "
            "state of charge within 5 minutes without the gas passing 85 °C.",
            dict(BASE), ["control", "ramp_rate", "T_setpoint_C"],
            lambda r: _fill_score(r, 300),
            "Any reasonable ramp works here. Try a few and watch the temperature curve flatten."),
    Mission("three_min", "The 3-Minute Fill", "Match gasoline",
            "Customers expect a gasoline-like stop. Get the Mirai to 98% in 3 minutes or less while staying "
            "under 85 °C.",
            dict(BASE, control="ramp"), ["control", "ramp_rate", "T_setpoint_C"],
            lambda r: _fill_score(r, 180),
            "You need roughly 30 MPa/min or faster. How close to 85 °C can you get?"),
    Mission("degraded", "Precooler Degraded", "Off-design operation",
            "The station's chiller is struggling: hydrogen leaves the dispenser at −20 °C instead of −40 °C. "
            "Still deliver 98% within 12 minutes without a safety trip.",
            dict(BASE, precool_C=-20, control="ramp"), ["control", "ramp_rate", "T_setpoint_C"],
            lambda r: _fill_score(r, 720),
            "The 3-minute ramp will trip. Slow down, or let the adaptive controller decide."),
    Mission("heatwave", "Heat Wave", "40 °C ambient",
            "It's 40 °C outside and the car has been parked in the sun, so the tank starts at 40 °C. "
            "Fill to 98% in 5 minutes or less without passing 85 °C.",
            dict(BASE, T_amb_C=40, control="ramp"), ["control", "ramp_rate", "T_setpoint_C"],
            lambda r: _fill_score(r, 300),
            "The usual ramp trips. Find the fastest safe ramp, or raise the adaptive setpoint carefully."),
    Mission("green", "Green Station", "Minimize energy",
            "Precooling hydrogen to −40 °C costs a lot of electricity. Choose the precooling temperature and "
            "strategy that deliver 98% within 10 minutes using the least precooling energy.",
            dict(BASE, control="adaptive"), ["control", "ramp_rate", "T_setpoint_C", "precool_C"],
            lambda r: _fill_score(r, 600, energy_ref=1.17),
            "Warmer precooling saves energy but forces a slower fill. Check the Strategy Lab's Pareto front."),
    Mission("drift", "Sensor Drift Drill", "Fault response",
            "30 s into the fill, the tank temperature sensor starts reading 15 °C LOW. Your controller trusts "
            "that sensor. Finish the fill (98%, 6 minutes) with the TRUE gas temperature at or below 82 °C.",
            dict(BASE, fault="Temperature sensor reads low", fault_time=30, fault_value=15.0),
            ["control", "ramp_rate", "T_setpoint_C"],
            lambda r: _fill_score(r, 360, T_peak_max=82.0),
            "The adaptive controller thinks the gas is 15 °C cooler than it is. Compensate, or don't trust it."),
    Mission("defuel", "Service Defuel", "Blowdown",
            "The car is in for tank service. Vent it from 70 MPa down to 5 MPa within 15 minutes without the "
            "gas dropping below −40 °C (the liner's material limit).",
            dict(BASE, mode="Defuel", P0_MPa=70.0, control="manual", opening_pct=100),
            ["control", "opening_pct", "T_setpoint_low_C"],
            lambda r: _defuel_score(r, 900),
            "Expanding gas chills fast. Open too far and it freezes the liner; too little and you run out of time."),
]
MISSIONS += [
    Mission("inlet", "Inlet Redesign", "Hardware design",
            "This tank was built with a low-velocity diffuser inlet. The gas doesn't mix well, so a hot layer forms "
            "at the far end of the tank, and the safety limit applies to that hot spot, not the average. Fill to 98% in "
            "5 minutes or less without any part of the gas passing 85 °C.",
            dict(BASE, inlet="diffuser"), ["inlet", "control", "ramp_rate", "T_setpoint_C"],
            lambda r: _fill_score(r, 300),
            "The adaptive controller watches the average temperature, so it can't see the hot layer. "
            "Can you fix this with hardware instead of software?"),
    Mission("leak", "Leaky Fitting", "Fault response",
            "A fitting on the tank has a 0.2 mm crack and leaks hydrogen the whole time the tank is pressurized. "
            "Fill to 98% within 5 minutes, lose no more than 65 g of hydrogen, and stay under 85 °C.",
            dict(BASE, control="ramp", fault="Leak at the tank fitting", fault_time=5, fault_value=0.2),
            ["control", "ramp_rate", "T_setpoint_C", "precool_C"],
            lambda r: _fill_score(r, 300, leak_max=65.0),
            "Leak rate depends on pressure, and the total lost depends on time. Faster fills lose less, but run hotter."),
    Mission("comm", "Lost Signal", "Non-communication fill",
            "20 s into the fill, the infrared data link between the car and the dispenser drops. The station can no "
            "longer see the tank temperature, so it switches to a fixed fallback ramp and caps the fill at 95%. "
            "Reach 95% within 4 minutes without a safety trip.",
            dict(BASE, fault="Vehicle communication lost", fault_time=20), ["fallback_rate", "control", "ramp_rate", "precool_C"],
            lambda r: _fill_score(r, 240, soc_min=0.95),
            "The fallback ramp is flying blind. Too slow and you run out of time; too fast and nobody's watching the temperature."),
]
MISSION_BY_KEY = {m.key: m for m in MISSIONS}
