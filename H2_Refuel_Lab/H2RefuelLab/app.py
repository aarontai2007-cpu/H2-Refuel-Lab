"""H2 Refuel Lab: a transient thermodynamics lab for hydrogen fuel-cell car refueling.

Run locally:   streamlit run app.py
"""
import json
from pathlib import Path
from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from h2lab import plots as P
from h2lab.control_room import build_hotspots, control_room_html
from h2lab.eos import EOS_CHOICES, RHO_REF_H70, get_eos
from h2lab.missions import BASE, MISSION_BY_KEY, MISSIONS
from h2lab.model import FAULT_LABELS, INLETS, VALVE_TYPES, simulate
from h2lab.optimize import pareto, sweep
from h2lab.scenario import DEFUEL_FAULTS, FAULT_BY_LABEL, FAULT_VALUE, FILL_FAULTS, params_from_ui, without_fault
from h2lab.sysid import identify_tank
from h2lab.validation import (adiabatic_blowdown_isentropic, adiabatic_fill_ideal, conservation, eos_accuracy,
                              tolerance_study)
from h2lab.vehicles import C_TO_K, VEHICLES, WARN_P_FRAC

ROOM = components.declare_component("h2_control_room", path=str(Path(__file__).parent / "h2lab" / "component"))

st.set_page_config(page_title="H2 Refuel Lab", page_icon=":material/ev_station:", layout="wide",
                   initial_sidebar_state="expanded")

# =============================================================================
# Look and feel
# =============================================================================
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{--base:#0F1722;--panel:#16212E;--line:#26364A;--ink:#E8EEF5;--mute:#8FA3B8;--frost:#7FD3FF;--ember:#FF8A3D;--trip:#FF4D5E;--ok:#5BD6A0}
html, body, .stApp, [data-testid="stSidebar"], button, input, select, textarea, .stMarkdown, label {font-family:"IBM Plex Sans",system-ui,sans-serif !important}
.stApp{background:var(--base)}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:#111A25;border-right:1px solid var(--line)}
[data-testid="stSidebar"] h4{font-size:13px;font-weight:600;color:var(--frost);margin:20px 0 4px;padding-top:14px;border-top:1px solid var(--line);letter-spacing:.2px}
[data-testid="stSidebar"] .brand{display:flex;align-items:center;gap:10px;margin:-8px 0 4px}
[data-testid="stSidebar"] .brand .mk{width:34px;height:34px;border-radius:10px;background:linear-gradient(135deg,#2B6CFF,#7FD3FF);display:grid;place-items:center;font-family:"Barlow Condensed",sans-serif;font-weight:700;color:#0F1722;font-size:17px}
[data-testid="stSidebar"] .brand b{font-size:15px}
[data-testid="stSidebar"] .brand span{display:block;font-size:11.5px;color:var(--mute)}
[data-testid="stAppDeployButton"],[data-testid="stDecoration"]{display:none}
.block-container{padding-top:1.2rem;max-width:1480px}
.stTabs [data-baseweb="tab-list"]{gap:6px;flex-wrap:wrap;background:#111A25;border:1px solid var(--line);border-radius:14px;padding:5px;margin-top:10px}
.stTabs .stTabs [data-baseweb="tab-list"]{background:transparent;border:0;padding:0;margin-top:0}
.stTabs .stTabs [aria-selected="true"]{background:#22344A;color:var(--ink)!important}
.stTabs [data-baseweb="tab"]{height:36px;padding:0 14px;border-radius:10px;color:var(--mute);transition:background .15s,color .15s}
.stTabs [data-baseweb="tab"]:hover{color:var(--ink);background:#18263A}
.stTabs [aria-selected="true"]{color:#0F1722 !important;background:var(--frost)}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none}
.hero{display:flex;justify-content:space-between;align-items:flex-end;gap:24px;margin-bottom:14px;flex-wrap:wrap}
.hero h1{font-family:"Barlow Condensed","IBM Plex Sans",sans-serif !important;font-weight:700;font-size:56px;line-height:.95;margin:0;padding:0;color:var(--ink);letter-spacing:.5px}
.hero h1 span{color:var(--frost)}
.hero p{color:var(--mute);margin:6px 0 0;font-size:15.5px;max-width:62ch}
.spec{display:grid;grid-template-columns:repeat(4,auto);gap:4px 22px;font-size:12.5px;color:var(--mute)}
.spec b{display:block;font-family:"Barlow Condensed","IBM Plex Sans",sans-serif;font-size:22px;font-weight:600;color:var(--ink);font-variant-numeric:tabular-nums}
.topbar{display:flex;justify-content:space-between;align-items:center;gap:18px;flex-wrap:wrap;margin:0 0 6px}
.topbar h1{font-family:"Barlow Condensed","IBM Plex Sans",sans-serif !important;font-weight:700;font-size:40px;line-height:1;margin:0;padding:0;color:var(--ink);letter-spacing:.4px}
.topbar h1 span{color:var(--frost)}
.topbar p{color:var(--mute);margin:4px 0 0;font-size:13.5px}
.pill{display:flex;align-items:center;gap:10px;border-radius:999px;padding:8px 16px;font-size:13.5px;border:1px solid}
.pill .dot{width:9px;height:9px;border-radius:50%;background:currentColor;box-shadow:0 0 8px currentColor;flex:none}
.pill span:last-child{color:var(--ink);opacity:.85}
.pill.ok{background:rgba(91,214,160,.10);color:var(--ok);border-color:rgba(91,214,160,.3)}
.pill.warn{background:rgba(255,138,61,.10);color:var(--ember);border-color:rgba(255,138,61,.35)}
.pill.bad{background:rgba(255,77,94,.12);color:var(--trip);border-color:rgba(255,77,94,.4)}
.mline{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;background:linear-gradient(180deg,#17283A,#16212E);border:1px solid #2F4A66;border-radius:12px;padding:10px 14px;margin:8px 0 4px}
.mline .tag{color:var(--frost);font-size:12.5px}
.mline b{font-size:15.5px}
.mline .mbrief{flex-basis:100%;color:#C9D5E2;font-size:13.5px;max-width:110ch}
.mbadge{border-radius:999px;padding:2px 10px;font-size:12.5px;font-weight:600}
.mbadge.pass{background:rgba(91,214,160,.15);color:var(--ok)} .mbadge.fail{background:rgba(255,77,94,.15);color:var(--trip)}
[data-testid="stSidebar"] [data-testid="stExpander"] details{background:#141F2C;border:1px solid var(--line);border-radius:12px}
[data-testid="stSidebar"] [data-testid="stExpander"] summary{font-weight:600;font-size:14px}
[data-testid="stSidebar"] [data-testid="stExpander"]{margin-bottom:2px}
.kpis{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;margin:4px 0 12px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:10px 14px}
.kpi .k{font-size:12.5px;color:var(--mute)}
.kpi .v{font-family:"Barlow Condensed","IBM Plex Sans",sans-serif;font-weight:600;font-size:34px;line-height:1.05;font-variant-numeric:tabular-nums}
.kpi .u{font-size:13px;color:var(--mute);margin-left:4px}
.kpi .n{font-size:12px;color:var(--mute)}
.kpi.warn .v{color:var(--ember)} .kpi.bad .v{color:var(--trip)}
.banner{border-radius:12px;padding:11px 16px;font-weight:500;display:flex;gap:12px;align-items:center;margin-bottom:4px}
.banner .dot{width:10px;height:10px;border-radius:50%;background:currentColor;box-shadow:0 0 10px currentColor;flex:none}
.banner.ok{background:rgba(91,214,160,.10);color:var(--ok);border:1px solid rgba(91,214,160,.25)}
.banner.warn{background:rgba(255,138,61,.10);color:var(--ember);border:1px solid rgba(255,138,61,.3)}
.banner.bad{background:rgba(255,77,94,.12);color:var(--trip);border:1px solid rgba(255,77,94,.35)}
.banner .why{color:var(--ink);font-weight:400}
.mission{background:linear-gradient(180deg,#17283A,#16212E);border:1px solid #2F4A66;border-radius:14px;padding:14px 18px;margin-bottom:12px}
.mission h3{margin:0 0 2px;font-size:19px;font-weight:600}
.mission .tag{color:var(--frost);font-size:12.5px}
.mission p{margin:8px 0 0;color:#C9D5E2;max-width:90ch}
.score{display:flex;gap:22px;align-items:center;margin-top:12px;flex-wrap:wrap}
.score .big{font-family:"Barlow Condensed","IBM Plex Sans",sans-serif;font-size:52px;font-weight:700;line-height:1}
.score ul{margin:0;padding-left:18px;color:#C9D5E2;font-size:14px}
.pass{color:var(--ok)} .fail{color:var(--trip)}
.note{color:var(--mute);font-size:13.5px;max-width:95ch}
.guide{background:linear-gradient(180deg,#152536,#132030);border:1px solid #2F4A66;border-radius:16px;padding:16px 20px 14px;margin:10px 0 6px}
.guide h3{margin:0 0 2px;font-size:18px;font-weight:600}
.guide .lead{color:#C9D5E2;font-size:14px;margin:0 0 12px}
.steps{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px}
.step{background:#0F1A26;border:1px solid var(--line);border-radius:12px;padding:10px 12px}
.step .n{font-family:"Barlow Condensed",sans-serif;font-weight:700;font-size:22px;color:var(--frost);line-height:1}
.step .t{display:block;font-size:14px;font-weight:600;margin:4px 0 3px}
.step span b{color:var(--ink);font-weight:600}
.step span{font-size:12.8px;color:#B9C7D6;line-height:1.45}
@media (max-width:1100px){.steps{grid-template-columns:repeat(2,minmax(0,1fr))}}
.intro{display:flex;gap:14px;align-items:flex-start;background:#121D2A;border:1px solid var(--line);border-left:3px solid var(--frost);border-radius:10px;padding:9px 14px;margin:6px 0 12px;font-size:13.8px;color:#C9D5E2}
.intro b{color:var(--ink);font-weight:600}
.intro .try{color:var(--frost);white-space:nowrap;font-weight:600}
.gloss dt{font-weight:600;color:var(--ink);margin-top:10px}
.gloss dd{margin:2px 0 0;color:#B9C7D6;font-size:14px;max-width:95ch}
.eqtitle{font-weight:600;font-size:15.5px;color:var(--frost);margin-bottom:2px}
.eqnote{color:#C9D5E2;font-size:13.5px;background:#111B26;border-radius:8px;padding:8px 10px;margin:4px 0 2px}
[data-testid="stVerticalBlockBorderWrapper"]{background:var(--panel);border-color:var(--line)!important;border-radius:14px}
.katex{font-size:1.06em}
.katex-display{overflow-x:auto;overflow-y:hidden;padding:2px 0}
.verdict{border-left:3px solid var(--frost);padding:6px 12px;margin:6px 0;background:var(--panel);border-radius:0 8px 8px 0}
@media (max-width:1100px){.kpis{grid-template-columns:repeat(3,minmax(0,1fr))}.spec{grid-template-columns:repeat(2,auto)}}
@media (max-width:640px){.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.hero h1{font-size:42px}}
</style>""", unsafe_allow_html=True)

CTRL_LABEL = {"manual": "Manual valve", "ramp": "Fixed ramp (SAE J2601-style)", "adaptive": "Adaptive predictive controller"}
TRIP_WORDS = ("safety trip",)


# =============================================================================
# Cached physics
# =============================================================================
@st.cache_data(show_spinner=False, max_entries=96)
def run(ui_json: str, n_out: int = 400):
    return simulate(params_from_ui(json.loads(ui_json)), n_out=n_out)


@st.cache_data(show_spinner=False, max_entries=8)
def run_sweep(ui_json: str):
    p = without_fault(params_from_ui(json.loads(ui_json)))
    rows = sweep(p)
    return rows, pareto(rows)


@st.cache_data(show_spinner=False, max_entries=16)
def run_sysid(ui_json: str):
    return identify_tank(run(ui_json))


@st.cache_data(show_spinner=False)
def run_validation():
    fill = adiabatic_fill_ideal()
    blow = adiabatic_blowdown_isentropic()
    blow.pop("r", None)
    return fill, blow, eos_accuracy(), tolerance_study()


def at_end(rr, arr):
    """Value at the moment the process ended (before any soak)."""
    return float(np.interp(rr.t_end_process, rr.t, arr))


def key_of(v: dict) -> str:
    return json.dumps(v, sort_keys=True)


# =============================================================================
# Control panel (sidebar)
# =============================================================================
ss = st.session_state
for k, val in BASE.items():
    ss.setdefault(k, val)
ss.setdefault("lab_mode", "Sandbox")
ss.setdefault("mission_key", MISSIONS[0].key)
ss.setdefault("predictions", {})

# Changes made by clicking the diagram arrive here on the next run, before any widget is drawn
# (Streamlit doesn't allow changing a widget's value after the widget exists in the same run).
if "_pending" in ss:
    pend = dict(ss.pop("_pending"))
    msg = pend.pop("_msg", None)
    m_ = MISSION_BY_KEY[ss.mission_key] if ss.lab_mode == "Mission" else None
    for k_, v_ in pend.items():
        if k_ in BASE and (m_ is None or k_ in m_.editable):
            ss[k_] = v_
    if msg:
        st.toast(msg)


def load_mission():
    m = MISSION_BY_KEY[ss.mission_key]
    for k, val in BASE.items():
        ss[k] = m.values.get(k, val)


def on_lab_mode():
    if ss.lab_mode == "Mission":
        load_mission()


sb = st.sidebar
sb.markdown('<div class="brand"><div class="mk">H₂</div><div><b>Refuel Lab</b><span>Control panel</span></div></div>',
            unsafe_allow_html=True)
sb.caption("Every change re-runs the simulation. You can also click parts of the station drawing.")
sb.radio("Lab mode", ["Sandbox", "Mission"], key="lab_mode", horizontal=True, on_change=on_lab_mode,
         help="Sandbox: change anything and record experiments in the Sandbox tab. Mission: a scored challenge that fixes some settings and leaves you the rest.")
mission = None
if ss.lab_mode == "Mission":
    sb.selectbox("Mission", [m.key for m in MISSIONS], key="mission_key", on_change=load_mission,
                 format_func=lambda k: f"{MISSION_BY_KEY[k].title}  ({MISSION_BY_KEY[k].tag})")
    mission = MISSION_BY_KEY[ss.mission_key]
    sb.caption("Grey controls are fixed by the mission. Pick the mission again to reset it.")


def locked(key):
    return mission is not None and key not in mission.editable


def w(c, kind, label, key, **kw):
    return getattr(c, kind)(label, key=key, disabled=locked(key), **kw)


def section(title, keys, default=False):
    """Collapsible sidebar group. In a mission, groups holding the unlocked controls open automatically."""
    open_ = default or (mission is not None and any(k in mission.editable for k in keys))
    return sb.expander(title, expanded=open_)


# keep dependent widgets valid before they are drawn
fill = ss.mode == "Refuel"
if not fill and ss.control == "ramp":
    ss.control = "manual"
if ss.fault not in (FILL_FAULTS if fill else DEFUEL_FAULTS):
    ss.fault = "None"

c = section("Scenario", ["mode", "vehicle", "custom_kg", "custom_tanks", "P0_MPa", "T_amb_C", "soc_target_pct"], default=mission is None)
w(c, "radio", "Operation", "mode", options=["Refuel", "Defuel"], horizontal=True,
  help="Refuel: the station pushes hydrogen into the car (charging). Defuel: the tank is vented for service (blowdown).")
fill = ss.mode == "Refuel"
w(c, "selectbox", "Vehicle", "vehicle", options=list(VEHICLES), format_func=lambda k: VEHICLES[k].name,
  help="Which car is being filled. Sets the tank volume and capacity. Custom lets you size your own tank system.")
if ss.vehicle == "custom":
    w(c, "slider", "Custom: hydrogen capacity (kg)", "custom_kg", min_value=1.0, max_value=10.0, step=0.1,
      help="Usable hydrogen at 100% state of charge. The tank volume follows from the density at 70 MPa and 15 °C.")
    w(c, "slider", "Custom: number of tanks", "custom_tanks", min_value=1, max_value=5, step=1,
      help="The same volume split into more, smaller tanks has more wall area per liter, so heat leaves the gas faster.")
w(c, "slider", "Starting tank pressure (MPa)", "P0_MPa", min_value=0.5, max_value=87.5, step=0.5,
  help="How full the tank is when the car pulls in. 2 MPa is nearly empty; 70 MPa is full.")
w(c, "slider", "Ambient and initial tank temperature (°C)", "T_amb_C", min_value=-20, max_value=45, step=1,
  help="Outside air temperature. The tank starts at this temperature too.")
if fill:
    w(c, "slider", "Stop the fill at state of charge (%)", "soc_target_pct", min_value=80, max_value=100, step=1,
  help="The fill ends when the tank reaches this fullness (by mass).")

if fill:
    extra = (f", {ss.chill_kW:g} kW chiller" if ss.chill_kW < 100 else "") + (f", {ss.mdot_max_gps:g} g/s max" if ss.mdot_max_gps < 100 else "")
    c = section(f"Station: precool {ss.precool_C} °C{extra}", ["precool_C", "P_supply_MPa", "chill_kW", "mdot_max_gps"])
    w(c, "slider", "Precooling temperature (°C)", "precool_C", min_value=-40, max_value=20, step=1,
      help="SAE J2601 'T40' stations chill the hydrogen to −40 to −33 °C before the nozzle.")
    w(c, "slider", "Storage bank pressure (MPa)", "P_supply_MPa", min_value=72, max_value=100, step=1,
  help="Pressure in the station's supply tanks. It has to stay above the car's tank pressure for gas to flow.")
    w(c, "slider", "Precooler cooling capacity (kW)", "chill_kW", min_value=5.0, max_value=100.0, step=5.0,
      help="The most heat the chiller can pull out of the gas. If the flow needs more, the gas leaves warmer than the setpoint.")
    w(c, "slider", "Dispenser flow limit (g/s)", "mdot_max_gps", min_value=10.0, max_value=100.0, step=5.0,
      help="Caps the hydrogen mass flow. 100 g/s is effectively no limit; real light-duty dispensers run around 60 g/s.")

c = section(f"Control: {CTRL_LABEL[ss.control].split(' (')[0].lower()}",
            ["control", "opening_pct", "ramp_rate", "T_setpoint_C", "T_setpoint_low_C", "fallback_rate"], default=mission is None)
opts = ["manual", "ramp", "adaptive"] if fill else ["manual", "adaptive"]
w(c, "radio", "Strategy", "control", options=opts, format_func=lambda k: CTRL_LABEL[k], label_visibility="collapsed")
if ss.control == "manual":
    w(c, "slider", "Valve opening (%)", "opening_pct", min_value=2, max_value=100, step=1,
  help="Manual mode: the valve stays at this opening the whole time. Bigger = faster but hotter.")
elif ss.control == "ramp":
    w(c, "slider", "Pressure ramp rate (MPa/min)", "ramp_rate", min_value=2.0, max_value=60.0, step=1.0,
      help="A J2601 table fill picks a fixed average pressure ramp rate from the ambient temperature.")
else:
    if fill:
        w(c, "slider", "Hold gas temperature at (°C)", "T_setpoint_C", min_value=50, max_value=85, step=1,
          help="The controller predicts the gas temperature 20 s ahead and speeds up or slows the fill to stay under this.")
    else:
        w(c, "slider", "Keep gas above (°C)", "T_setpoint_low_C", min_value=-40, max_value=10, step=1,
  help="Defuel: the controller throttles the vent so the expanding gas doesn't get colder than this.")
if fill:
    w(c, "slider", "Fallback ramp if the car's data link drops (MPa/min)", "fallback_rate", min_value=2.0, max_value=40.0, step=1.0,
      help="Without the car's temperature signal the station can't run the adaptive controller, so it falls back to a fixed ramp.")

c = section(f"Hardware: {INLETS[ss.inlet]['name'].split(',')[0].lower()}", ["valve_type", "inlet", "prv", "prv_set_MPa"])
w(c, "selectbox", "Control valve trim", "valve_type", options=list(VALVE_TYPES), format_func=lambda k: VALVE_TYPES[k],
  help="How the valve's flow area grows as the stem opens. Changes how the controller and a manual opening behave.")
w(c, "selectbox", "Tank inlet (injector)", "inlet", options=list(INLETS), format_func=lambda k: INLETS[k]["name"],
  help="The nozzle that sprays hydrogen into the tank. Jet speed sets how well the gas mixes and how fast heat reaches the wall.")
w(c, "toggle", "Pressure relief valve on the tank", "prv",
  help="A spring-loaded valve that vents gas if the tank pressure goes above its set pressure.")
if ss.prv:
    w(c, "slider", "Relief valve set pressure (MPa)", "prv_set_MPa", min_value=75.0, max_value=95.0, step=0.5,
  help="The pressure at which the relief valve starts to open.")

c = section(f"Gas model: {EOS_CHOICES[ss.eos].split(' (')[0].lower()}", ["eos"])
w(c, "selectbox", "Equation of state", "eos", options=list(EOS_CHOICES), format_func=lambda k: EOS_CHOICES[k],
  help="How gas properties are calculated. Real gas is accurate at 70 MPa; ideal gas (PV = mRT) is badly off there.")

c = section(f"Safety limits: {ss.T_max_C} °C, {ss.P_max_MPa:g} MPa", ["T_max_C", "T_min_C", "P_max_MPa"])
w(c, "slider", "Maximum gas temperature (°C)", "T_max_C", min_value=60, max_value=100, step=1,
  help="The station trips if any gas in the tank gets hotter than this. J2601 uses 85 °C.")
w(c, "slider", "Minimum gas temperature (°C)", "T_min_C", min_value=-60, max_value=-10, step=1,
  help="The station trips if the gas gets colder than this (matters when defueling). J2601 uses −40 °C.")
w(c, "slider", "Maximum pressure (MPa)", "P_max_MPa", min_value=70.0, max_value=100.0, step=0.5,
  help="The station trips above this pressure. J2601 uses 87.5 MPa (125% of the 70 MPa rating).")

c = section("Fault injection" + (f": {ss.fault.lower()}" if ss.fault != "None" else ""),
            ["fault", "fault_time", "fault_value"], default=ss.fault != "None")
w(c, "selectbox", "Fault", "fault", options=FILL_FAULTS if fill else DEFUEL_FAULTS,
  help="Break part of the station partway through the run. The Fault drill tab lets you predict the result first.")
fkind = FAULT_BY_LABEL.get(ss.fault)
if fkind:
    w(c, "slider", "Fault happens at (s)", "fault_time", min_value=5, max_value=400, step=5,
  help="Seconds into the run when the fault starts.")
    if fkind in FAULT_VALUE:
        lab, unit, lo, hi, dflt = FAULT_VALUE[fkind]
        if not lo <= float(ss.fault_value) <= hi:
            ss.fault_value = dflt
        w(c, "slider", f"{lab} ({unit})", "fault_value", min_value=lo, max_value=hi, step=1.0)
    c.caption("Open the Fault drill tab to predict what it does before you look.")

c = section("After the process", ["soak_min"])
w(c, "slider", "Keep watching with the valve shut (min)", "soak_min", min_value=0, max_value=30, step=1,
  help="Lets you see the gas cool (or warm) back toward ambient after the nozzle disconnects.")

UI = {k: ss[k] for k in BASE}
ss._last_ui = dict(UI)
KEY = key_of(UI)
p_now = params_from_ui(UI)
with st.spinner("Solving the mass and energy balances…"):
    r = run(KEY)
fill = p_now.mode == "fill"


# =============================================================================
# Compact header (always visible), then one tab per topic
# =============================================================================
veh = p_now.vehicle


def status(r):
    p = r.params
    Tc, Pm = r.T_C, r.P_MPa
    margin_hi = p.T_max - C_TO_K - max(Tc.max(), (r.a["T_hot"] - C_TO_K).max())
    margin_lo = Tc.min() - (p.T_min - C_TO_K)
    pm = p.P_max / 1e6 - Pm.max()
    if any(wd in r.stop_reason for wd in TRIP_WORDS):
        return "bad", "Safety trip", f"stopped at {r.t_end_process:.0f} s: {r.stop_reason.split('—')[0].strip()}"
    if r.stop_reason != "target reached":
        return "warn", "Target not reached", f"stopped at {r.t_end_process:.0f} s: {r.stop_reason}"
    if min(margin_hi, margin_lo) < 5 or pm < (1 - WARN_P_FRAC) * p.P_max / 1e6:
        return "warn", "Done, close to a limit", f"{r.t_end_process:.0f} s, {min(margin_hi, margin_lo):.1f} °C of margin"
    return "ok", "Done, inside the safe window", f"{r.t_end_process:.0f} s, {min(margin_hi, margin_lo):.1f} °C of margin"


lvl, head, why = status(r)
st.markdown(f"""
<div class="topbar">
  <div class="tb-left"><h1>H<span>2</span> Refuel Lab</h1>
  <p>{veh.name}: {veh.n_tanks} Type IV tanks, {veh.V*1000:.0f} L, {veh.capacity_kg:.1f} kg at 70 MPa. SAE J2601 H70-T40 station.</p></div>
  <div class="pill {lvl}"><span class="dot"></span><b>{head}</b><span>{why}</span></div>
</div>""", unsafe_allow_html=True)

if mission:
    sc = mission.score(r)
    badge = (f'<span class="mbadge pass">Passed, {sc.score}/100</span>' if sc.passed else '<span class="mbadge fail">Not passed yet</span>')
    st.markdown(f'<div class="mline"><span class="tag">Mission</span><b>{mission.title}</b>{badge}'
                f'<span class="mbrief">{mission.brief}</span></div>', unsafe_allow_html=True)
    with st.expander("Score breakdown and hint"):
        st.markdown("".join(f"- {x}\n" for x in sc.lines))
        st.markdown(f"**Hint:** {mission.hint}")


def intro(what, try_):
    st.markdown(f'<div class="intro"><div><b>What this shows.</b> {what}</div><div><span class="try">Try this:</span> {try_}</div></div>',
                unsafe_allow_html=True)


def kpi(label, value, unit="", note="", cls=""):
    return f'<div class="kpi {cls}"><div class="k">{label}</div><div><span class="v">{value}</span><span class="u">{unit}</span></div><div class="n">{note}</div></div>'


m = r.y[0]
E_cool = r.y[12][-1] / 3.6e6
res = conservation(r)
Tmax_lim, Tmin_lim = p_now.T_max - C_TO_K, p_now.T_min - C_TO_K
if fill:
    peak = max(r.T_C.max(), (r.a["T_hot"] - C_TO_K).max())
    cards = [
        kpi("Fill time", f"{r.t_end_process:.0f}", "s", "industry goal: 180 s", "bad" if lvl == "bad" else ""),
        kpi("Hottest gas", f"{peak:.1f}", "°C", f"limit {Tmax_lim:.0f} °C",
            "bad" if peak >= Tmax_lim - 1e-6 else ("warn" if peak > Tmax_lim - 5 else "")),
        kpi("State of charge", f"{at_end(r, r.a['soc'])*100:.1f}", "%", "at the end of the fill"),
        kpi("Hydrogen delivered", f"{at_end(r, m) - m[0]:.2f}", "kg", f"capacity {veh.capacity_kg} kg"),
        kpi("Precooling energy", f"{E_cool:.2f}", "kWh", "chiller electricity"),
    ]
else:
    low = r.T_C.min()
    cards = [
        kpi("Defuel time", f"{r.t_end_process:.0f}", "s", f"to {p_now.P_end_defuel/1e6:.0f} MPa", "bad" if lvl == "bad" else ""),
        kpi("Coldest gas", f"{low:.1f}", "°C", f"limit {Tmin_lim:.0f} °C",
            "bad" if low <= Tmin_lim + 1e-6 else ("warn" if low < Tmin_lim + 5 else "")),
        kpi("Final pressure", f"{r.P_MPa[-1]:.1f}", "MPa", f"started at {p_now.P0/1e6:.0f} MPa"),
        kpi("Hydrogen vented", f"{m[0] - m.min():.2f}", "kg", "to the vent stack"),
        kpi("Liner low point", f"{(r.a['Tw'] - C_TO_K).min():.1f}", "°C", "polymer liner"),
    ]


if ss.get("show_guide", True):
    st.markdown("""<div class="guide"><h3>New here? This is how the lab works.</h3>
<p class="lead">You're running a hydrogen station that refuels a real fuel-cell car. The goal of the industry: fill the tank in about
3 minutes without the gas inside getting hotter than 85 °C. Every change you make re-runs the physics in about a second.</p>
<div class="steps">
<div class="step"><div class="n">1</div><span class="t">Watch</span><span>The <b>Control room</b> tab replays the fill. Use Play, Pause, the slider and the speed menu under the scene.</span></div>
<div class="step"><div class="n">2</div><span class="t">Change things</span><span>Click any part of the station drawing (the precooler, the valve, the tank…) or use the <b>control panel</b> on the left.</span></div>
<div class="step"><div class="n">3</div><span class="t">Read the result</span><span>The pill at the top right says if the fill was safe. The cards show time, hottest gas, fuel and energy.</span></div>
<div class="step"><div class="n">4</div><span class="t">Dig deeper</span><span>The tabs across the top hold graphs, the safety map, every equation, a fault drill and more. Press <b>▶ Play</b> under any chart to animate it.</span></div>
<div class="step"><div class="n">5</div><span class="t">Experiment or take a challenge</span><span>The <b>Sandbox</b> tab records your runs so you can compare as many as you like and download the data. Switch <b>Lab mode</b> to <b>Mission</b> for 10 scored challenges.</span></div>
</div></div>""", unsafe_allow_html=True)
    g1, g2, _ = st.columns([1, 1.3, 5])
    if g1.button("Got it, hide this", type="primary"):
        ss.show_guide = False
        st.rerun()
    g2.markdown('<p class="note" style="margin-top:8px">Bring it back from the Help tab.</p>', unsafe_allow_html=True)

T = st.tabs(["Control room", "Sandbox", "Graphs", "Operating map", "Equations", "Fault drill", "Strategy lab",
             "Real vs. ideal gas", "Under the hood", "Help"])
with T[8]:
    intro("How we know the model is right (mass and energy balances, validation against exact solutions) and how a station "
          "could figure out an unknown tank size from its own sensors.",
          "open <b>Conservation check</b>: the bookkeeping errors are around 10⁻¹⁵, which is computer round-off.")
    ADV = st.tabs(["Tank identification", "Conservation check", "Validation and references"])

# ---- Control room -------------------------------------------------------------------
with T[0]:
    intro("A replay of the whole fill (or defuel): hydrogen flows from the storage bank, through the precooler and valve, "
          "down the hose and into the car's tanks. Tank color is gas temperature.",
          "click the <b>Precooler</b> in the drawing, pick −20 °C, and watch the controller slow the fill down to stay safe.")
    st.markdown(f'<div class="kpis">{"".join(cards)}</div>', unsafe_allow_html=True)
    hot = build_hotspots(UI, locked)
    try:
        picked = ROOM(html=control_room_html(r, hot), key="room", default=None)
    except Exception:                       # no custom-component support: show it read-only
        picked = None
        st.iframe(control_room_html(r), height="content")
    if picked and picked.get("nonce") != ss.get("_room_nonce"):
        ss._room_nonce = picked["nonce"]
        ss._pending = picked.get("changes", {})
        st.rerun()
    with st.expander("What am I looking at?"):
        st.markdown("""
- **Tank color** is the gas temperature. The far end shows the hottest spot, the outline is the liner temperature.
- **Dots inside the tank** track how much hydrogen is on board. They move faster when the gas is hotter (speed follows √T).
- **Particles in the pipes and hose** move with the mass flow. The valve stem, chiller fan, relief valve and vent stack all follow the solution.
- **PT, TT, FT and TC** are P&ID instrument tags: pressure, temperature and flow transmitters, plus the temperature controller. The dashed line is the control signal.
- **Click any part of the station** (storage bank, precooler, valve, filter, controller, dispenser, car, tank, inlet, data link) to change its settings or inject a fault. The sidebar updates to match.
- Under the scene, the **live equations** show the mass and energy balances with the numbers at the current moment. For trends over time, see the **Graphs** and **Operating map** tabs.
""")

# ---- Sandbox: free experimentation and an experiment log ------------------------------
MAX_EXPS, MAX_SHOW = 12, 6
SETTING_FMT = {   # key: (short label, unit) for the "what's different" column and the exports
    "mode": ("Operation", ""), "vehicle": ("Vehicle", ""), "custom_kg": ("Custom capacity", " kg"),
    "custom_tanks": ("Custom tanks", ""), "P0_MPa": ("Start pressure", " MPa"), "T_amb_C": ("Ambient", " °C"),
    "soc_target_pct": ("Stop at SOC", "%"), "precool_C": ("Precool", " °C"), "P_supply_MPa": ("Bank", " MPa"),
    "chill_kW": ("Cooling capacity", " kW"), "mdot_max_gps": ("Flow limit", " g/s"), "control": ("Control", ""),
    "opening_pct": ("Valve opening", "%"), "ramp_rate": ("Ramp", " MPa/min"), "T_setpoint_C": ("Setpoint", " °C"),
    "T_setpoint_low_C": ("Low setpoint", " °C"), "fallback_rate": ("Fallback ramp", " MPa/min"),
    "valve_type": ("Valve trim", ""), "inlet": ("Inlet", ""), "prv": ("Relief valve", ""), "prv_set_MPa": ("Relief set", " MPa"),
    "eos": ("Gas model", ""), "T_max_C": ("Max T", " °C"), "T_min_C": ("Min T", " °C"), "P_max_MPa": ("Max P", " MPa"),
    "fault": ("Fault", ""), "fault_time": ("Fault at", " s"), "fault_value": ("Fault size", ""), "soak_min": ("Soak", " min"),
}


def setting_text(k, v):
    lab, unit = SETTING_FMT.get(k, (k, ""))
    if k == "control":
        v = CTRL_LABEL[v].split(" (")[0]
    elif k == "vehicle":
        v = VEHICLES[v].name
    elif k == "valve_type":
        v = VALVE_TYPES[v].split(" (")[0]
    elif k == "inlet":
        v = INLETS[v]["name"].split(",")[0]
    elif k == "eos":
        v = EOS_CHOICES[v].split(" (")[0]
    elif k == "prv":
        v = "on" if v else "off"
    elif k == "mdot_max_gps" and float(v) >= 100:
        return f"{lab}: none"
    elif isinstance(v, float):
        v = f"{v:g}"
    return f"{lab}: {v}{unit}"


def relevant(k, ui):
    """Settings that only matter in some configurations (a ramp rate means nothing to the manual valve)."""
    fill_ = ui["mode"] == "Refuel"
    rules = {"opening_pct": ui["control"] == "manual", "ramp_rate": fill_ and ui["control"] == "ramp",
             "T_setpoint_C": fill_ and ui["control"] == "adaptive", "T_setpoint_low_C": not fill_ and ui["control"] == "adaptive",
             "custom_kg": ui["vehicle"] == "custom", "custom_tanks": ui["vehicle"] == "custom", "prv_set_MPa": bool(ui["prv"]),
             "fault_time": ui["fault"] != "None", "fault_value": ui["fault"] != "None",
             "fallback_rate": fill_ and ui["fault"] == FAULT_LABELS["comm_loss"]}
    for k_fill in ("precool_C", "P_supply_MPa", "chill_kW", "mdot_max_gps", "soc_target_pct"):
        rules[k_fill] = fill_
    return rules.get(k, True)


def diff_text(ui, ref):
    ks = [k for k in SETTING_FMT if ui.get(k) != ref.get(k) and (relevant(k, ui) or relevant(k, ref))]
    return "; ".join(setting_text(k, ui[k]) for k in ks) if ks else "same settings"


def exp_summary(rr):
    p_ = rr.params
    full = rr.stop_reason == "target reached"
    trip = any(wd in rr.stop_reason for wd in TRIP_WORDS)
    mm = rr.y[0]
    peak_ = max(rr.T_C.max(), (rr.a["T_hot"] - C_TO_K).max())
    if trip:
        result = "Safety trip: " + rr.stop_reason.split("—")[0].strip()
    elif full:
        result = "Full, inside the limits" if p_.mode == "fill" else "Done, inside the limits"
    else:
        result = "Stopped: " + rr.stop_reason
    return dict(time=float(rr.t_end_process), peak=float(peak_), low=float(rr.T_C.min()),
                P_end=float(at_end(rr, rr.P_MPa)), soc=float(at_end(rr, rr.a["soc"]) * 100),
                kg=float(abs(at_end(rr, mm) - mm[0])), energy=float(rr.y[12][-1] / 3.6e6),
                flow=float((rr.a["mdot_in"] + rr.a["mdot_out"]).max() * 1000), T_in=float((rr.a["T_in"] - C_TO_K).max()),
                ok=bool(full and not trip), result=result, T_max=float(p_.T_max - C_TO_K))


def _ui_now():
    # The settings of the run on screen. (Read from the last script run: a hidden widget's key, such as the
    # ramp rate while the adaptive controller is selected, is not in session state during a callback.)
    return dict(ss._last_ui)


def _pick_color():
    used = [e["color"] for e in ss.exps]
    return min(P.EXP_COLORS, key=lambda c_: (used.count(c_), P.EXP_COLORS.index(c_)))


def _unique(name):
    names = {e["name"] for e in ss.exps}
    base, i = name, 2
    while name in names:
        name, i = f"{base} ({i})", i + 1
    return name


def _add_exp(name, ui):
    if len(ss.exps) >= MAX_EXPS:
        st.toast(f"The log holds {MAX_EXPS} experiments. Delete one to record more.")
        return False
    dup = next((e for e in ss.exps if e["ui"] == ui), None)
    if dup:
        st.toast(f"Those settings are already recorded as “{dup['name']}”.")
        return False
    ss.exp_seq += 1
    e = dict(id=ss.exp_seq, name=_unique(name.strip() or f"Experiment {ss.exp_seq}"), ui=dict(ui), color=_pick_color())
    ss.exps.append(e)
    ss.exp_show = (list(ss.get("exp_show", [])) + [e["id"]])[-MAX_SHOW:]
    return True


def cb_record(name_key):
    if _add_exp(ss.get(name_key, ""), _ui_now()):
        st.toast(f"Recorded “{ss.exps[-1]['name']}”.")


def cb_delete():
    i = ss.get("exp_pick")
    ss.exps = [e for e in ss.exps if e["id"] != i]
    ss.exp_show = [x for x in ss.get("exp_show", []) if x != i]


def cb_clear():
    ss.exps, ss.exp_show = [], []


def cb_load():
    e = next((e for e in ss.exps if e["id"] == ss.get("exp_pick")), None)
    if e:
        ss._pending = dict(e["ui"], _msg=f"Loaded the settings of “{e['name']}”")


def cb_rename():
    new = ss.get("exp_rename", "").strip()
    for e in ss.exps:
        if e["id"] == ss.get("exp_pick") and new:
            e["name"] = _unique(new) if new != e["name"] else new


def cb_upload():
    f = ss.get("exp_upload")
    if f is None:
        return
    try:
        data = json.loads(f.getvalue().decode("utf-8"))
        items = data["experiments"] if isinstance(data, dict) else data
        n = 0
        for it in items:
            ui = dict(BASE)
            ui.update({k: v for k, v in it.get("settings", it.get("ui", {})).items() if k in BASE})
            if _add_exp(str(it.get("name", "")), ui):
                n += 1
        st.toast(f"Loaded {n} experiment{'s' if n != 1 else ''} from {f.name}.")
    except Exception:
        st.toast("That file isn't an H2 Refuel Lab experiment file.")


def cb_sync(k):
    ss[k] = ss["q_" + k]


def cb_add_sweep():
    sw = ss.get("sweep1")
    if not sw:
        return
    for x in sw["rows"]:
        _add_exp(f"{sw['label'].split(' (')[0]} = {x['x']:g}", x["ui"])


ss.setdefault("exps", [])
ss.setdefault("exp_seq", 0)
ss.setdefault("exp_show", [])

with T[1]:
    intro("Your engineering sandbox. There's no goal and no score: change any setting, see the whole system respond, "
          "record each run as an experiment, then compare as many as you like on the same graphs and find what works best.",
          "record this run, drop the <b>cooling capacity</b> to 20 kW and record again, then switch the controller to "
          "<b>Fixed ramp</b> and record a third. Compare all three below.")

    # -- 1. quick knobs + live result ------------------------------------------------
    st.markdown("#### 1. Change the system")
    st.markdown('<p class="note">These are the most common knobs. Every other setting is in the control panel on the left, '
                'or click a part of the station in the Control room. The run re-solves as soon as you let go.</p>',
                unsafe_allow_html=True)
    knobs = [("T_amb_C", "slider", "Outside temperature (°C)", dict(min_value=-20, max_value=45, step=1)),
             ("P0_MPa", "slider", "Starting tank pressure (MPa)", dict(min_value=0.5, max_value=87.5, step=0.5)),
             ("vehicle", "selectbox", "Vehicle", dict(options=list(VEHICLES), format_func=lambda k: VEHICLES[k].name)),
             ("control", "selectbox", "Controller", dict(options=["manual", "ramp", "adaptive"] if fill else ["manual", "adaptive"],
                                                          format_func=lambda k: CTRL_LABEL[k].split(" (")[0]))]
    if fill:
        knobs += [("precool_C", "slider", "Precooling temperature (°C)", dict(min_value=-40, max_value=20, step=1)),
                  ("chill_kW", "slider", "Precooler cooling capacity (kW)", dict(min_value=5.0, max_value=100.0, step=5.0)),
                  ("mdot_max_gps", "slider", "Dispenser flow limit (g/s, 100 = none)", dict(min_value=10.0, max_value=100.0, step=5.0)),
                  ("P_supply_MPa", "slider", "Storage bank pressure (MPa)", dict(min_value=72, max_value=100, step=1))]
    kc = st.columns(4)
    for i, (k, kind, lab, kw) in enumerate(knobs):
        ss["q_" + k] = ss[k]
        getattr(kc[i % 4], kind)(lab, key="q_" + k, on_change=cb_sync, args=(k,), disabled=locked(k), **kw)
    st.markdown(f'<div class="kpis">{"".join(cards)}</div>', unsafe_allow_html=True)

    # -- 2. record ---------------------------------------------------------------------
    st.markdown("#### 2. Record it as an experiment")
    rc1, rc2, rc3 = st.columns([3, 1.4, 3])
    name_key = f"exp_name_{ss.exp_seq}"
    rc1.text_input("Experiment name", key=name_key, placeholder=f"Experiment {ss.exp_seq + 1} (type a name, or leave blank)",
                   label_visibility="collapsed")
    rc2.button("Record this run", type="primary", width="stretch", on_click=cb_record, args=(name_key,),
               disabled=len(ss.exps) >= MAX_EXPS)
    if ss.exps:
        ref_ui = ss.exps[-1]["ui"]
        rc3.markdown(f'<p class="note" style="margin-top:8px">Changed since “{ss.exps[-1]["name"]}”: '
                     f'{diff_text(UI, ref_ui)}</p>', unsafe_allow_html=True)
    else:
        rc3.markdown('<p class="note" style="margin-top:8px">Nothing recorded yet. Your log keeps up to '
                     f'{MAX_EXPS} experiments for this visit; download it below to keep it.</p>', unsafe_allow_html=True)

    # -- 3. compare --------------------------------------------------------------------
    st.markdown("#### 3. Compare your experiments")
    if not ss.exps:
        st.info("Record at least one run to start comparing. Until then the graphs show only your current settings.")
    by_id = {e["id"]: e for e in ss.exps}
    ss.exp_show = [x for x in ss.exp_show if x in by_id]
    st.multiselect(f"Show on the graphs (up to {MAX_SHOW})", options=list(by_id), key="exp_show",
                   format_func=lambda i: by_id[i]["name"], max_selections=MAX_SHOW)
    show_now = st.toggle("Also show the current settings (white dashed line)", value=not ss.exps or UI not in [e["ui"] for e in ss.exps])
    metrics = st.multiselect("Graphs", list(P.SANDBOX_METRICS), key="exp_metrics",
                             default=["Gas temperature (°C)", "Tank pressure (MPa)", "State of charge (%)", "Mass flow (g/s)"])
    results = {e["id"]: run(key_of(e["ui"])) for e in ss.exps}
    seen = {}
    lines = []
    for i in ss.exp_show:
        e = by_id[i]
        seen[e["color"]] = seen.get(e["color"], 0) + 1
        lines.append((e["name"], results[i], e["color"], "solid" if seen[e["color"]] == 1 else "dot"))
    if show_now:
        lines.append(("Current settings", r, P.INK, "dash"))
    if lines and metrics:
        st.plotly_chart(P.animate_time(P.fig_compare(lines, metrics)), width="stretch", key="chart_17")

    if ss.exps:
        summ = {e["id"]: exp_summary(results[e["id"]]) for e in ss.exps}
        first = ss.exps[0]
        rows_t = []
        for e in ss.exps:
            s_ = summ[e["id"]]
            rows_t.append({"Experiment": e["name"],
                           "What's different (vs. the first one)": "first experiment" if e is first else diff_text(e["ui"], first["ui"]),
                           "Time (s)": round(s_["time"]), "Hottest gas (°C)": round(s_["peak"], 1),
                           "Final pressure (MPa)": round(s_["P_end"], 1), "Final SOC (%)": round(s_["soc"], 1),
                           "H₂ moved (kg)": round(s_["kg"], 2), "Chiller energy (kWh)": round(s_["energy"], 2),
                           "Peak flow (g/s)": round(s_["flow"], 1), "Result": s_["result"]})
        df = pd.DataFrame(rows_t)
        colors = [e["color"] for e in ss.exps]
        sty = df.style.format({"Hottest gas (°C)": "{:.1f}", "Final pressure (MPa)": "{:.1f}", "Final SOC (%)": "{:.1f}",
                               "H₂ moved (kg)": "{:.2f}", "Chiller energy (kWh)": "{:.2f}", "Peak flow (g/s)": "{:.1f}"})
        sty = sty.apply(lambda col: [f"color: {c_}; font-weight: 600" for c_ in colors], subset=["Experiment"])
        sty = sty.apply(lambda col: ["color: #FF4D5E" if "trip" in v_.lower() else ("color: #5BD6A0" if v_.startswith(("Full", "Done")) else "")
                                     for v_ in col], subset=["Result"])
        st.dataframe(sty, hide_index=True, width="stretch")

        # -- 4. what works best ----------------------------------------------------------
        st.markdown("#### 4. What works best?")
        goals = {"Fastest safe fill": ("time", True, "Time (s)", "{:.0f} s"),
                 "Least chiller electricity": ("energy", True, "Chiller electricity (kWh)", "{:.2f} kWh"),
                 "Coolest hottest-gas": ("peak", True, "Hottest gas (°C)", "{:.1f} °C"),
                 "Most hydrogen moved": ("kg", False, "Hydrogen moved (kg)", "{:.2f} kg")}
        g1, g2 = st.columns([1, 2])
        goal = g1.radio("Judge the experiments on", list(goals), key="exp_goal")
        gk, low_better, glabel, gfmt = goals[goal]
        rank_rows = [dict(summ[e["id"]], name=e["name"], color=e["color"]) for e in ss.exps]
        okrows = [x for x in rank_rows if x["ok"]]
        if okrows:
            best = (min if low_better else max)(okrows, key=lambda x: x[gk])
            g1.markdown(f'<div class="verdict"><b>Winner: {best["name"]}</b> with {gfmt.format(best[gk])}. '
                        f'Only runs that finished inside every limit can win; hollow bars tripped a limit or stopped early.</div>',
                        unsafe_allow_html=True)
        else:
            g1.warning("None of your experiments finished inside the limits yet, so nothing can win. "
                       "Try more precooling, a slower ramp or the adaptive controller.")
        g2.plotly_chart(P.fig_rank(rank_rows, gk, glabel, low_better), width="stretch", key="chart_18")

        # -- 5. manage ----------------------------------------------------------------
        with st.expander("Manage experiments: load one back into the controls, rename, delete"):
            m1, m2 = st.columns([2, 3])
            m1.selectbox("Experiment", list(by_id), key="exp_pick", format_func=lambda i: by_id[i]["name"])
            b1, b2, b3 = m2.columns(3)
            b1.button("Load its settings", on_click=cb_load, width="stretch",
                      help="Puts every setting of this experiment back into the control panel so you can change one thing and try again.")
            b2.button("Delete it", on_click=cb_delete, width="stretch")
            b3.button("Clear the whole log", on_click=cb_clear, width="stretch")
            n1, n2 = st.columns([3, 1])
            n1.text_input("New name", key="exp_rename", label_visibility="collapsed", placeholder="New name for this experiment")
            n2.button("Rename", on_click=cb_rename, width="stretch")

    # -- 6. one-setting experiment -------------------------------------------------------
    st.markdown("#### 5. Let the lab run a series for you")
    st.markdown('<p class="note">Pick one setting and a range. The lab runs the fill at evenly spaced values, keeping '
                'everything else at your current settings, and plots how the result changes. That is how you find a limit, '
                'like the smallest chiller that still fills safely.</p>', unsafe_allow_html=True)
    SWEEPABLE = {"T_amb_C": ("Outside temperature (°C)", -20.0, 45.0), "P0_MPa": ("Starting tank pressure (MPa)", 0.5, 60.0)}
    if fill:
        SWEEPABLE.update({"precool_C": ("Precooling temperature (°C)", -40.0, 20.0),
                          "chill_kW": ("Precooler cooling capacity (kW)", 5.0, 100.0),
                          "mdot_max_gps": ("Dispenser flow limit (g/s)", 10.0, 100.0),
                          "P_supply_MPa": ("Storage bank pressure (MPa)", 72.0, 100.0)})
        if ss.control == "ramp":
            SWEEPABLE["ramp_rate"] = ("Pressure ramp rate (MPa/min)", 2.0, 60.0)
        if ss.control == "adaptive":
            SWEEPABLE["T_setpoint_C"] = ("Adaptive setpoint (°C)", 50.0, 85.0)
    if ss.control == "manual":
        SWEEPABLE["opening_pct"] = ("Valve opening (%)", 2.0, 100.0)
    w1, w2, w3, w4 = st.columns([2, 2.4, 1, 1.2])
    sk = w1.selectbox("Setting to vary", list(SWEEPABLE), key="sweep1_key", format_func=lambda k: SWEEPABLE[k][0])
    slab, slo, shi = SWEEPABLE[sk]
    rng = w2.slider("Range", min_value=slo, max_value=shi, value=(slo, shi), key=f"sweep1_rng_{sk}")
    npts = w3.number_input("Runs", min_value=3, max_value=9, value=6, step=1, key="sweep1_n")
    go_ = w4.button("Run the series", type="primary", width="stretch")
    if go_:
        step = {"P0_MPa": 0.5, "chill_kW": 5.0, "mdot_max_gps": 5.0, "ramp_rate": 1.0}.get(sk, 1)
        vals = sorted({round(float(v_) / step) * step for v_ in np.linspace(rng[0], rng[1], int(npts))})
        if isinstance(BASE[sk], int):
            vals = [int(round(v_)) for v_ in vals]
        out = []
        with st.spinner(f"Running {len(vals)} fills…"):
            for v_ in vals:
                ui_ = dict(UI, **{sk: v_})
                s_ = exp_summary(run(key_of(ui_)))
                out.append(dict(s_, x=float(v_), ui=ui_))
        ss.sweep1 = dict(key=sk, label=slab, rows=out, base=KEY)
    sw = ss.get("sweep1")
    if sw:
        st.plotly_chart(P.fig_param_sweep(sw["rows"], sw["label"]), width="stretch", key="chart_19")
        okx = [x for x in sw["rows"] if x["ok"]]
        if okx:
            fastest = min(okx, key=lambda x: x["time"])
            txt = (f"{len(okx)} of {len(sw['rows'])} runs finished inside the limits. Fastest: "
                   f"<b>{sw['label'].split(' (')[0]} = {fastest['x']:g}</b> in {fastest['time']:.0f} s "
                   f"(hottest gas {fastest['peak']:.1f} °C).")
        else:
            txt = "None of these runs finished inside the limits. Widen the range or change another setting first."
        if sw.get("base") != KEY:
            txt += " <i>You've changed other settings since this series ran; run it again to update it.</i>"
        st.markdown(f'<div class="verdict">{txt}</div>', unsafe_allow_html=True)
        st.button(f"Add these {len(sw['rows'])} runs to my experiments", on_click=cb_add_sweep,
                  disabled=len(ss.exps) + len(sw["rows"]) > MAX_EXPS,
                  help=f"Each run becomes its own experiment (the log holds {MAX_EXPS}).")

    # -- 7. save and load ------------------------------------------------------------------
    st.markdown("#### 6. Save your data")
    st.markdown('<p class="note">The log lasts as long as this browser tab. Download it to keep it: the results table and every '
                'time step open in Excel or MATLAB, and the experiment file loads straight back into the app later.</p>',
                unsafe_allow_html=True)
    d1, d2, d3 = st.columns(3)
    if ss.exps:
        summ_rows = []
        for e in ss.exps:
            s_ = summ[e["id"]]
            row = {"experiment": e["name"], "time_s": round(s_["time"], 2), "peak_gas_C": round(s_["peak"], 2),
                   "final_pressure_MPa": round(s_["P_end"], 3), "final_soc_pct": round(s_["soc"], 2),
                   "h2_moved_kg": round(s_["kg"], 4), "chiller_energy_kWh": round(s_["energy"], 4),
                   "peak_flow_g_s": round(s_["flow"], 2), "result": s_["result"]}
            row.update({f"setting_{k}": e["ui"][k] for k in BASE})
            summ_rows.append(row)
        d1.download_button("Results table (.csv)", pd.DataFrame(summ_rows).to_csv(index=False).encode("utf-8"),
                           file_name="h2_refuel_lab_results.csv", mime="text/csv", width="stretch")
        ts = []
        for e in ss.exps:
            rr = results[e["id"]]
            ts.append(pd.DataFrame({"experiment": e["name"], "time_s": rr.t, "gas_T_C": rr.T_C,
                                    "hot_spot_C": rr.a["T_hot"] - C_TO_K, "pressure_MPa": rr.P_MPa,
                                    "soc_pct": rr.a["soc"] * 100, "mass_kg": rr.y[0],
                                    "flow_g_s": (rr.a["mdot_in"] + rr.a["mdot_out"]) * 1000,
                                    "inlet_T_C": rr.a["T_in"] - C_TO_K, "liner_T_C": rr.a["Tw"] - C_TO_K,
                                    "chiller_kW": rr.a["q_cool"] / 1000}))
        d2.download_button("Every time step (.csv)", pd.concat(ts).round(4).to_csv(index=False).encode("utf-8"),
                           file_name="h2_refuel_lab_time_series.csv", mime="text/csv", width="stretch")
        blob = {"app": "H2 Refuel Lab", "version": 1,
                "experiments": [{"name": e["name"], "settings": e["ui"]} for e in ss.exps]}
        d3.download_button("Experiment file (.json)", json.dumps(blob, indent=1).encode("utf-8"),
                           file_name="h2_refuel_lab_experiments.json", mime="application/json", width="stretch")
    else:
        d1.caption("Downloads appear here once you've recorded an experiment.")
    st.file_uploader("Load an experiment file you saved earlier (.json)", type=["json"], key="exp_upload", on_change=cb_upload)


# ---- Equations --------------------------------------------------------------------
def card(title, blurb, eqs, note=None):
    with st.container(border=True):
        st.markdown(f'<div class="eqtitle">{title}</div><p class="note">{blurb}</p>', unsafe_allow_html=True)
        for e in eqs:
            st.latex(e)
        if note:
            st.markdown(f'<p class="eqnote">{note}</p>', unsafe_allow_html=True)


with T[4]:
    intro("Every equation the simulator solves, written out from the general energy equation, then with this run's "
          "numbers plugged in at one moment.",
          "drag the time slider and watch each term change. Card 2 shows why the tank heats up even with cold gas.")
    t_end = float(r.t[-1])
    c0, c1 = st.columns([3, 2])
    with c0:
        t_sel = st.slider("Evaluate every equation at time t (s)", 0.0, t_end, float(round(min(0.6 * r.t_end_process, t_end), 1)),
                          step=max(round(t_end / 400, 1), 0.1))
    with c1:
        st.markdown('<p class="note" style="margin-top:6px">Each card shows the general form, then the same equation with this run\'s '
                    'numbers at the chosen instant. Drag the slider to watch the terms change.</p>', unsafe_allow_html=True)
    at = lambda arr: float(np.interp(t_sel, r.t, arr))
    A = r.a
    m_, T_, P_, rho_, u_, h_ = at(r.y[0]), at(A["T"]), at(A["P"]), at(A["rho"]), at(A["u"]), at(A["h"])
    hin_, mi_, mo_, Q_, Tw_, Ts_ = at(A["h_in"]), at(A["mdot_in"]), at(A["mdot_out"]), at(A["Q_gw"]), at(A["Tw"]), at(A["Ts"])
    hi_, Tin_, Ps_, op_, cda_, qc_, Thot_ = at(A["h_i"]), at(A["T_in"]), at(A["P_s"]), at(A["opening"]), at(A["cda"]), at(A["q_cool"]), at(A["T_hot"])
    Qls_, Qwa_, soc_, Tm_, Tp_, rate_ = at(A["Q_ls"]), at(A["Q_wa"]), at(A["soc"]), at(A["T_meas"]), at(A["T_pred"]), at(A["rate"])
    lk_, prv_ = at(A["mdot_leak"]), at(A["mdot_prv"])
    from h2lab.eos import R_H2
    from h2lab.model import CD_NOZZLE, D_REF, MDOT_REF, valve_area_fraction
    Z_ = P_ / (rho_ * R_H2 * T_)
    Ein, Eout = mi_ * (hin_ - u_), mo_ * (h_ - u_)
    net = Ein - Eout - Q_
    inl = INLETS[p_now.inlet]
    k = 1.41
    rcrit = (2 / (k + 1)) ** (k / (k - 1))
    ratio = (P_ / Ps_) if fill else (p_now.P_back / P_)
    y = r.y
    i_t = int(np.searchsorted(r.t, t_sel))

    left, right = st.columns(2, gap="medium")
    with left:
        card("1. Conservation of mass",
             "Control volume: the hydrogen inside the tank. Mass in minus mass out is the rate of change of what's stored "
             "(outflow includes any leak or relief-valve discharge).",
             [r"\frac{dm_{cv}}{dt} = \sum \dot m_{in} - \sum \dot m_{out}",
              rf"\frac{{dm}}{{dt}} = {mi_*1000:.2f}\ \tfrac{{g}}{{s}} - {mo_*1000:.2f}\ \tfrac{{g}}{{s}} = {(mi_-mo_)*1000:.2f}\ \tfrac{{g}}{{s}}"],
             f"At t = {t_sel:.0f} s the tank holds {m_:.3f} kg.")
        card("2. Conservation of energy, from the general form",
             "Start from the unsteady first law for an open system and cross out what doesn't apply: the tank is rigid (no "
             "boundary work), there's no shaft work, and kinetic and potential energy are negligible next to enthalpy.",
             [r"\frac{dE_{cv}}{dt} = \dot Q - \dot W + \sum \dot m_{in}\,\theta_{in} - \sum \dot m_{out}\,\theta_{out}",
              r"\theta = h+\tfrac{V^2}{2}+gz\quad\text{(energy carried per kg of flow)}",
              r"\begin{aligned}\frac{d}{dt}\big(U+\cancel{KE}+\cancel{PE}\big) &= -\dot Q_{gw} - \cancel{\dot W} + \dot m_{in}\big(h_{in}+\cancel{ke}+\cancel{pe}\big)\\ &\quad - \dot m_{out}\big(h+\cancel{ke}+\cancel{pe}\big)\end{aligned}",
              r"\frac{dU}{dt} = \dot m_{in}h_{in} - \dot m_{out}h - \dot Q_{gw}",
              r"\text{with } U = mu:\quad m\frac{du}{dt} = \dot m_{in}(h_{in}-u) - \dot m_{out}(h-u) - \dot Q_{gw}",
              rf"m\frac{{du}}{{dt}} = {Ein/1e3:.2f} - {Eout/1e3:.2f} - {Q_/1e3:.2f} = {net/1e3:.2f}\ \text{{kW}}",
              rf"\frac{{dT}}{{dt}} \approx \frac{{{net/1e3:.2f}\ \text{{kW}}}}{{{m_:.3f}\ \text{{kg}}\times 10.2\ \tfrac{{kJ}}{{kg\,K}}}} = {net/(m_*10200):+.3f}\ \tfrac{{K}}{{s}}"],
             "Why the tank heats up during a fill: h_in − u = (u_in − u) + P_in v_in. Even when the incoming gas is colder, "
             "the flow work P·v it brings in is added to the tank's internal energy.")
        card("3. The whole process at once (integrated first law)",
             "Integrating the energy balance from start to the chosen time gives a check you can do by hand.",
             [r"U_2 - U_1 = \int \dot m_{in} h_{in}\,dt - \int \dot m_{out} h\,dt - \int \dot Q_{gw}\,dt",
              rf"{(y[1][i_t]-y[1][0])/1e3:.0f} \approx {y[8][i_t]/1e3:.0f} - {y[9][i_t]/1e3:.0f} - {y[10][i_t]/1e3:.0f}\ \text{{kJ}}"],
             "Ideal-gas limit, insulated tank filled from vacuum: m₂ c_v T₂ = m₂ c_p T_in, so T₂ = k·T_in. "
             f"With T_in = {Tin_:.0f} K that is {1.405*Tin_:.0f} K ({1.405*Tin_-273.15:.0f} °C): the gas ends up hotter than "
             "it came in even with no heat transfer at all. The Validation tab checks the solver against this exactly.")
        card("4. Equation of state: why hydrogen isn't ideal at 70 MPa",
             "The ideal gas law assumes the molecules have no size and don't attract each other. At 70 MPa that breaks down, "
             "so the real-gas model corrects it with the compressibility factor Z, the same idea as the generalized "
             "compressibility chart. Here Z comes from NIST's reference equation for hydrogen.",
             [r"\text{Ideal gas: } P = \rho R T \qquad\qquad \text{Real gas: } P = Z\rho R T",
              r"Z = \frac{P}{\rho R T} = \frac{Pv}{RT}",
              rf"Z = \frac{{{P_/1e6:.2f}\times10^6}}{{{rho_:.2f}\times 4124\times {T_:.1f}}} = {Z_:.3f}"],
             f"Z = {Z_:.2f} means the gas is {100*(1-1/Z_):.0f}% less dense than the ideal gas law predicts at this state.")
        card("5. State of charge",
             "How full the tank is, defined by density so it doesn't depend on temperature (SAE J2601).",
             [r"\mathrm{SOC} = \frac{\rho(P,T)}{\rho(70\ \text{MPa},\,15\ ^\circ\text{C})} = \frac{\rho}{40.17\ \text{kg/m}^3}",
              rf"\mathrm{{SOC}} = \frac{{{rho_:.2f}}}{{40.17}} = {soc_*100:.1f}\%"])
        card("6. Precooling energy",
             "The station chills the hydrogen before the nozzle. A real chiller reaches a fraction of the Carnot COP.",
             [r"\dot Q_c = \dot m\,c_p\,(T_{amb}-T_{in}),\qquad \mathrm{COP} = \eta_C\frac{T_{in}}{T_{rej}-T_{in}},\qquad \dot W = \frac{\dot Q_c}{\mathrm{COP}}",
              rf"\dot W = {qc_/1e3:.2f}\ \text{{kW of electricity}}" if fill else r"\text{(no precooling during defuel)}"])
        card("7. Isentropic blowdown",
             "Gas left in an insulated tank during venting expands reversibly, so its entropy stays constant.",
             [r"s_2 = s_1 \;\Rightarrow\; \frac{T_2}{T_1} = \Big(\frac{P_2}{P_1}\Big)^{(k-1)/k}\ \text{(ideal gas)}",
              rf"\text{{70 → 5 MPa from 25 °C: }} T_2 = 298\Big(\tfrac{{5}}{{70}}\Big)^{{0.29}} = {298*(5/70)**(0.41/1.41):.0f}\ \text{{K}}"],
             "The real-gas solver gives a similar answer without ever using entropy. That makes it an independent check (see Validation).")
    with right:
        card("8. Valve and orifice flow",
             "Compressible flow through the control valve. Below the critical pressure ratio the flow is choked: it reaches "
             "the speed of sound in the throat and no longer depends on the downstream pressure.",
             [r"\dot m = C_dA\,\sqrt{\rho_{up}P_{up}}\;\psi(r),\qquad r=\frac{P_{down}}{P_{up}}",
              r"\text{choked } (r \le r^*):\quad \psi = \sqrt{k}\Big(\tfrac{2}{k+1}\Big)^{\frac{k+1}{2(k-1)}}",
              r"\text{subsonic } (r>r^*):\quad \psi=\sqrt{\tfrac{2k}{k-1}\big(r^{2/k}-r^{(k+1)/k}\big)}",
              rf"r^* = \Big(\tfrac{{2}}{{k+1}}\Big)^{{k/(k-1)}} = {rcrit:.3f},\qquad r = {ratio:.3f}\ \Rightarrow\ \text{{{'choked' if ratio <= rcrit else 'subsonic'}}}"],
             f"Right now the valve is {op_*100:.0f}% open and passes {(mi_+mo_ - lk_ - prv_)*1000:.1f} g/s.")
        card("9. Valve trim and the injector in series",
             "The trim decides how flow area grows with stem position x. The tank's injector nozzle is a second restriction "
             "in series with it.",
             [r"f_{lin}=x,\qquad f_{=\%}=R^{\,x-1}\ (R=30),\qquad f_{quick}=\sqrt{x}",
              r"\frac{1}{(C_dA)^2_{eff}} = \frac{1}{(C_dA)^2_{valve}} + \frac{1}{(C_dA)^2_{nozzle}}",
              rf"x={op_:.2f}:\ f = {valve_area_fraction(op_, p_now.valve_type):.3f}\ \text{{({VALVE_TYPES[p_now.valve_type].split(' (')[0].lower()})}},\quad (C_dA)_{{eff}} = {cda_*1e6:.2f}\ \text{{mm}}^2"])
        st.plotly_chart(P.fig_valve_trims(op_, p_now.valve_type), width="stretch", key="chart_1")
        card("10. Heat transfer from the gas to the wall",
             "The inlet jet stirs the gas. Jet-driven convection scales with the jet Reynolds number, so the injector "
             "geometry (diameter d, number of holes n) sets how fast heat reaches the liner.",
             [r"Re_j = \frac{4\,\dot m/n}{\pi d\,\mu},\qquad h_i = h_{nat} + h_{jet}\,C\Big(\frac{\dot m\,d_{ref}}{n\,d\,\dot m_{ref}}\Big)^{0.67}\sqrt{n}",
              r"\dot Q_{gw} = h_iA_i(T-T_l),\qquad \dot Q_{ls}=G(T_l-T_s)",
              r"\dot Q_{sa}=UA_o(T_s-T_{amb})",
              r"C_l\frac{dT_l}{dt}=\dot Q_{gw}-\dot Q_{ls},\qquad C_s\frac{dT_s}{dt}=\dot Q_{ls}-\dot Q_{sa}",
              rf"\dot Q_{{gw}} = {hi_:.0f}\times{veh.area_inner:.2f}\times({T_:.1f}-{Tw_:.1f}) = {Q_/1e3:.2f}\ \text{{kW}}",
              rf"\dot Q_{{ls}} = {Qls_/1e3:.2f}\ \text{{kW}},\qquad \dot Q_{{sa}} = {Qwa_/1e3:.3f}\ \text{{kW}}"],
             f"Injector: {inl['name'].lower()}.")
        st.plotly_chart(P.fig_inlets(), width="stretch", key="chart_2")
        card("11. Thermal stratification (hot spot)",
             "A slow, low-momentum inlet doesn't mix the tank, so hot gas collects at the far end. The safety limit applies "
             "to the hottest gas, not the average.",
             [r"T_{hot} = T + s\,(T - T_{in})",
              rf"T_{{hot}} = {T_-273.15:.1f} + {inl['strat']:.2f}\times({T_-273.15:.1f} - ({Tin_-273.15:.0f})) = {Thot_-273.15:.1f}\ ^\circ\text{{C}}"])
        card("12. Controllers",
             "The fixed ramp raises a pressure setpoint at a constant rate. The adaptive controller predicts the temperature "
             "20 s ahead from the energy balance and adjusts the ramp rate with a PI law.",
             [r"\frac{dP_{set}}{dt} = \mathrm{APRR},\qquad x = \mathrm{clip}\Big(\frac{P_{set}-P}{3\ \text{MPa}},0,1\Big)",
              r"T_{pred} = T_{meas} + \tau\,\frac{du/dt}{c_v},\qquad e = \frac{T_{set}-T_{pred}}{10\ \text{K}}",
              r"\mathrm{APRR} = r_{max}\,\mathrm{clip}(0.35e+0.05I,\,0,\,1),\qquad \frac{dI}{dt}=e-0.05I",
              rf"T_{{meas}} = {Tm_-273.15:.1f}\ ^\circ\text{{C}},\quad T_{{pred}} = {Tp_-273.15:.1f}\ ^\circ\text{{C}}",
              rf"\mathrm{{APRR}} = {rate_*60/1e6:.1f}\ \text{{MPa/min}}"])
        card("13. Leak and relief valve",
             "Both are orifices to atmosphere, so they are almost always choked.",
             [r"\dot m_{leak} = C_d\frac{\pi d^2}{4}\sqrt{\rho P}\;\psi^*",
              r"\dot m_{PRV} = C_dA_{PRV}\,\ell\,\sqrt{\rho P}\,\psi^*,\qquad \ell=\mathrm{clip}\Big(\frac{P-P_{set}}{0.04\,P_{set}},0,1\Big)",
              rf"\dot m_{{leak}} = {lk_*1000:.3f}\ \tfrac{{g}}{{s}},\qquad \dot m_{{PRV}} = {prv_*1000:.3f}\ \tfrac{{g}}{{s}}"])
        card("14. Tank identification (recursive least squares)",
             "The station estimates the tank volume V and initial mass m₀ from its own noisy sensors.",
             [r"M_{in}(t) = V\rho(t) - m_0 = \varphi^T\theta,\quad \varphi=[\rho,\,-1]^T,\ \theta=[V,\,m_0]^T",
              r"K = \frac{P\varphi}{\lambda+\varphi^TP\varphi},\qquad \theta \leftarrow \theta + K\big(y-\varphi^T\theta\big)",
              r"P \leftarrow (I-K\varphi^T)P"])

# ---- Plots --------------------------------------------------------------------
with T[2]:
    intro("The same run as plots over time, or as P–v, T–s and P–T state diagrams (the views from class).",
          "press <b>▶ Play</b> under a chart to watch it draw itself, then switch to the <b>T–s diagram</b> and play it: entropy falls as cold gas is pushed in.")
    view = st.radio("View", ["Time plots", "P–v diagram", "T–s diagram", "P–T diagram"], horizontal=True,
                    label_visibility="collapsed")
    if view == "Time plots":
        st.plotly_chart(P.animate_time(P.fig_time(r)), width="stretch", key="chart_3")
        st.markdown('<p class="note">Dotted orange lines mark a fault, the grey dotted line marks the end of the process '
                    '(anything after it is the valve-shut soak). Red dashed lines are the safety limits.</p>', unsafe_allow_html=True)
    elif view == "P–v diagram":
        st.plotly_chart(P.animate_path(P.fig_state(r, "P-v"), r.t), width="stretch", key="chart_4")
        st.markdown('<p class="note">Filling compresses the gas toward small specific volume. The path crosses the '
                    'isotherms because the gas heats up as it is compressed: flow work from the incoming hydrogen turns into internal energy.</p>',
                    unsafe_allow_html=True)
    elif view == "T–s diagram":
        st.plotly_chart(P.animate_path(P.fig_state(r, "T-s"), r.t), width="stretch", key="chart_5")
        st.markdown('<p class="note">Entropy of the gas in the tank. During a fill it falls (cold, low-entropy hydrogen is '
                    'mixed in and heat leaves through the wall); an insulated blowdown would be a vertical line, because the gas '
                    'left behind expands isentropically.</p>', unsafe_allow_html=True)
    else:
        st.plotly_chart(P.animate_path(P.fig_opmap(r), r.t, name="This run"), width="stretch", key="chart_6")

# ---- Operating map -------------------------------------------------------------
with T[3]:
    intro("Where the tank's pressure and temperature went, compared with the safe window. Green is safe, amber is a warning, "
          "touching the red box trips the station.",
          "press <b>▶ Play</b> to watch the tank's state move through the zones, then lower the maximum gas temperature to 75 °C in <b>Safety limits</b> and play it again.")
    c1, c2 = st.columns([2.3, 1])
    with c1:
        st.plotly_chart(P.animate_path(P.fig_opmap(r), r.t, name="This run"), width="stretch", key="chart_7")
    with c2:
        Tc, Pm = r.T_C, r.P_MPa
        warn_mask = (Tc > Tmax_lim - 5) | (Tc < Tmin_lim + 5) | (Pm > WARN_P_FRAC * p_now.P_max / 1e6)
        first_warn = r.t[np.argmax(warn_mask)] if warn_mask.any() else None
        dt = r.t[1] - r.t[0]
        st.markdown("##### Margins for this run")
        st.dataframe(pd.DataFrame({
            "Quantity": ["Hottest gas", "Coldest gas", "Highest pressure", "Time in warning band", "First warning"],
            "Value": [f"{Tc.max():.1f} °C", f"{Tc.min():.1f} °C", f"{Pm.max():.1f} MPa",
                      f"{warn_mask.sum()*dt:.0f} s", f"{first_warn:.0f} s" if first_warn is not None else "never"],
            "Margin to limit": [f"{Tmax_lim - Tc.max():.1f} °C", f"{Tc.min() - Tmin_lim:.1f} °C",
                                f"{p_now.P_max/1e6 - Pm.max():.1f} MPa", "", ""],
        }), hide_index=True, width="stretch")
        st.markdown(f"""<p class="note">The red box is the SAE J2601 window: gas between {Tmin_lim:.0f} °C and {Tmax_lim:.0f} °C
        (what the Type IV liner and composite are rated for) and pressure below {p_now.P_max/1e6:.1f} MPa (125% of the 70 MPa nominal working
        pressure). The amber band is the last 5 °C, or the last 2% of pressure, before a limit. Touching the box trips the station's safety system.
        Change the limits under <b>Safety limits</b> in the sidebar and the map, the warnings and the trips all follow.</p>
        <p class="note">Dotted lines are lines of constant state of charge: a tank at 100% holds the same mass whether it is at
        70 MPa and 15 °C or 80 MPa and 85 °C. That is why a hot fill must push to a higher pressure to get the same kilograms in.</p>""",
                    unsafe_allow_html=True)

# ---- Fault drill -----------------------------------------------------------------
FAULT_PHYSICS = {
    "precooler_failure": "The chiller stops, so the dispenser outlet warms toward ambient over about 20 s. The incoming "
                         "enthalpy jumps, and because the gas temperature rises with h_in (dU/dt = ṁ·h_in − …), the tank heats "
                         "faster. A fixed ramp keeps pushing and can hit the 85 °C trip; the adaptive controller sees the prediction "
                         "climb and throttles back, trading time for safety.",
    "supply_drop": "The storage bank pressure falls, so the pressure difference across the valve shrinks and the flow drops. "
                   "Less flow means less compression heating, so the gas runs cooler, but the fill slows and can stall "
                   "if the bank falls below what the tank needs.",
    "valve_stuck_open": "The control valve goes to 100% and ignores the controller. Flow jumps toward the choked limit, the "
                        "compression heating outruns the wall's ability to absorb heat, and the temperature climbs steeply. "
                        "Only the safety trip can stop it.",
    "valve_closure": "The emergency stop slams the valve shut. Flow stops instantly and the process ends with a partly filled "
                     "tank. With the soak option on you can watch the hot gas cool toward ambient and the pressure sag with it "
                     "(the mass, and so the state of charge, stays constant).",
    "leak": "A crack at the tank fitting is a tiny orifice to atmosphere. At these pressures it is choked, so the leak rate is "
            "C_dA·√(ρP)·ψ*: it grows with pressure. The leak drains mass (and the enthalpy it carries), so the fill takes longer, "
            "and every second the tank sits at high pressure costs more hydrogen.",
    "filter_clog": "The inlet filter loads up with particles, so the effective flow area in series with the valve shrinks. "
                   "Less flow means less compression heating per second, so the gas runs cooler, but the fill stretches out. "
                   "A ramp controller can't keep up with its own setpoint once the valve is already wide open.",
    "comm_loss": "The infrared data link from the car drops. The station loses the tank temperature, so the adaptive "
                 "controller can't run and the station switches to a fixed fallback ramp and caps the fill at 95% "
                 "(how SAE J2601 handles non-communication fills). Fast fallback ramps fly blind.",
    "sensor_bias": "The thermocouple drifts and reads low. Nothing about the gas changes, but the adaptive controller believes "
                   "the gas is cooler than it is and fills faster, so the TRUE temperature overshoots the setpoint by about "
                   "the bias. A fixed ramp doesn't use the sensor, so it doesn't care.",
}


def classify(rr, base):
    if "safety trip" in rr.stop_reason:
        return "Trip a safety limit"
    if rr.stop_reason != "target reached":
        return "Stop before the target"
    if rr.t_end_process > 1.1 * base.t_end_process + 2:
        return "Finish, but slower"
    return "Finish normally"


with T[5]:
    intro("Break part of the station, predict what happens, then compare your guess with the physics.",
          "click the <b>Precooler</b> in the Control room and choose <b>Precooler failure</b>, then come back here and lock in a prediction.")
    if not fkind:
        st.markdown("""<div class="verdict">Pick a fault in the sidebar under <b>Fault injection</b>, then come back here.
        You'll predict what it does before you see the result, then the lab grades your prediction against the physics.</div>""",
                    unsafe_allow_html=True)
    else:
        base_ui = dict(UI, fault="None")
        rb = run(key_of(base_ui))
        sig = key_of(UI)
        ext = "hottest" if fill else "coldest"
        st.markdown(f"#### {FAULT_LABELS[fkind]} at {UI['fault_time']:.0f} s")
        st.markdown('<p class="note">Step 1: predict. Step 2: run. Step 3: compare against the same scenario without the fault.</p>',
                    unsafe_allow_html=True)
        pred = ss.predictions.get(sig)
        with st.form("predict"):
            c1, c2, c3 = st.columns(3)
            q1 = c1.radio(f"The {ext} gas temperature will be…", ["Higher", "About the same", "Lower"])
            q2 = c2.radio("The process will…", ["Finish normally", "Finish, but slower", "Trip a safety limit",
                                                 "Stop before the target"])
            q3 = c3.number_input(f"Your guess for the {ext} gas temperature (°C)",
                                 value=float(round(rb.T_C.max() if fill else rb.T_C.min())), step=1.0)
            if st.form_submit_button("Lock in my prediction and run", type="primary"):
                ss.predictions[sig] = dict(q1=q1, q2=q2, q3=q3)
                pred = ss.predictions[sig]
        if pred:
            ext_f = r.T_C.max() if fill else r.T_C.min()
            ext_b = rb.T_C.max() if fill else rb.T_C.min()
            d = ext_f - ext_b
            a1 = "Higher" if d > 1.5 else ("Lower" if d < -1.5 else "About the same")
            a2 = classify(r, rb)
            err = abs(pred["q3"] - ext_f)
            score = (pred["q1"] == a1) * 35 + (pred["q2"] == a2) * 35 + max(0, 30 - 3 * err)
            st.markdown(f'<div class="score"><div class="big {"pass" if score >= 70 else "fail"}">{score:.0f}<span style="font-size:22px">/100</span></div>'
                        f'<div class="note">prediction score</div></div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame({
                "": [f"{ext.capitalize()} temperature trend", "Outcome", f"{ext.capitalize()} temperature (°C)"],
                "You predicted": [pred["q1"], pred["q2"], f"{pred['q3']:.0f}"],
                "What happened": [a1, a2, f"{ext_f:.1f} (no fault: {ext_b:.1f})"],
                "Correct?": ["✓" if pred["q1"] == a1 else "✗", "✓" if pred["q2"] == a2 else "✗", f"off by {err:.1f} °C"],
            }), hide_index=True, width="stretch")
            st.markdown(f'<div class="verdict"><b>Why:</b> {FAULT_PHYSICS[fkind]}</div>', unsafe_allow_html=True)
            st.plotly_chart(P.animate_time(P.fig_time(r, ref=rb, ref_label="Same run, no fault")), width="stretch", key="chart_8")
        else:
            st.info("Make your prediction above to reveal the comparison.")

# ---- Strategy lab --------------------------------------------------------------
with T[6]:
    intro("Three ways to control the same fill, side by side, plus a 63-run design sweep that shows the trade-off between "
          "fill time and chiller energy.",
          "press <b>Run the design sweep</b>, then hover over the dots on the right chart to see each design.")
    st.markdown("#### Same car, same station, different brains")
    strategies = ["manual", "ramp", "adaptive"] if fill else ["manual", "adaptive"]
    runs = []
    for c in strategies:
        rr = run(key_of(dict(UI, control=c)))
        runs.append((P.CTRL_NAME[c], rr, P.CTRL_COLOR[c]))
    st.markdown('<p class="note">Manual uses your valve opening, Fixed ramp uses your ramp rate, Adaptive uses your setpoint. '
                'To compare your own experiments (as many as you like), record them in the <b>Sandbox</b> tab.</p>',
                unsafe_allow_html=True)
    st.plotly_chart(P.animate_time(P.fig_strategies(runs)), width="stretch", key="chart_9")
    rows = []
    for lab, rr, _ in runs:
        rows.append({"Strategy": lab, "Time (s)": round(rr.t_end_process), "Peak T (°C)": round(rr.T_C.max(), 1),
                     "Lowest T (°C)": round(rr.T_C.min(), 1), "Final SOC (%)": round(at_end(rr, rr.a["soc"]) * 100, 1),
                     "Precool energy (kWh)": round(rr.y[12][-1] / 3.6e6, 2), "Outcome": rr.stop_reason})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    if fill:
        st.markdown("#### Design sweep: how cold, how fast?")
        st.markdown('<p class="note">Runs 63 complete fills: every combination of precooling temperature (7 levels) and '
                    'ramp rate (8 levels), plus the adaptive controller at each precooling level. Uses your car, ambient, '
                    'starting pressure, limits and gas model.</p>', unsafe_allow_html=True)
        sweep_key = key_of(dict(UI, control="ramp", fault="None", soak_min=0))
        if st.button("Run the design sweep (about 10 s)", type="primary") or ss.get("sweep_key") == sweep_key:
            with st.spinner("Running 63 fills…"):
                rows_s, front = run_sweep(sweep_key)
            ss.sweep_key = sweep_key
            c1, c2 = st.columns(2)
            c1.plotly_chart(P.fig_sweep(rows_s), width="stretch", key="chart_10")
            c2.plotly_chart(P.fig_pareto(rows_s, front), width="stretch", key="chart_11")
            feas = [x for x in rows_s if x["feasible"]]
            if feas:
                fastest = min(feas, key=lambda x: x["time_s"])
                cheap5 = [x for x in feas if x["time_s"] <= 300]
                txt = (f"Fastest safe fill: <b>{fastest['time_s']:.0f} s</b> at {fastest['precool_C']} °C precooling "
                       f"({'adaptive' if fastest['control']=='adaptive' else str(fastest['rate'])+' MPa/min'}), "
                       f"using {fastest['energy_kWh']:.2f} kWh.")
                if cheap5:
                    c = min(cheap5, key=lambda x: x["energy_kWh"])
                    txt += (f" Cheapest fill under 5 minutes: <b>{c['energy_kWh']:.2f} kWh</b> at {c['precool_C']} °C "
                            f"({'adaptive' if c['control']=='adaptive' else str(c['rate'])+' MPa/min'}, {c['time_s']:.0f} s).")
                adap = [x for x in rows_s if x["control"] == "adaptive"]
                n_ok = sum(x["feasible"] for x in adap)
                txt += f" The adaptive controller finished safely at {n_ok} of {len(adap)} precooling levels without retuning."
                st.markdown(f'<div class="verdict">{txt}</div>', unsafe_allow_html=True)

# ---- Real gas vs ideal ---------------------------------------------------------------
with T[7]:
    intro("What changes if you treat hydrogen as an ideal gas (PV = mRT) at 70 MPa, where it really isn't.",
          "compare the final pressures in the table. The ideal-gas model thinks the tank is full at about 52 MPa.")
    st.markdown("#### Ideal gas vs. real gas: same hydrogen, two answers")
    er = {k: run(key_of(dict(UI, eos=k))) for k in ["ideal", "coolprop"]}
    st.plotly_chart(P.animate_time(P.fig_eos(er)), width="stretch", key="chart_12")
    rows = []
    for k, rr in er.items():
        rows.append({"Model": get_eos(k).name, "Ends at (s)": round(rr.t_end_process), "Final P (MPa)": round(at_end(rr, rr.P_MPa), 1),
                     "Final T (°C)": round(at_end(rr, rr.T_C), 1), "H₂ in tank (kg)": round(at_end(rr, rr.y[0]), 2),
                     "Peak T (°C)": round(rr.T_C.max(), 1), "Outcome": rr.stop_reason})
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, width="stretch")
    ri, rc = er["ideal"], er["coolprop"]
    if fill:
        eid, ecp = get_eos("ideal"), get_eos("coolprop")
        T15 = 15 + C_TO_K
        P_full_ideal = eid.state(RHO_REF_H70, eid.u(RHO_REF_H70, T15))[1]
        soc_really = ecp.rho_PT(P_full_ideal, T15) / RHO_REF_H70
        kg_believed = eid.rho_PT(70e6, T15) * veh.V
        st.markdown(f"""<div class="verdict">Both models put the same {at_end(rc, rc.y[0]):.2f} kg in the tank, because the fill
        stops at the same density. What changes is the state they predict for it. With PV = mRT the gas reaches that density at only
        {at_end(ri, ri.P_MPa):.0f} MPa and {at_end(ri, ri.T_C):.0f} °C after {ri.t_end_process:.0f} s. Real hydrogen needs
        {at_end(rc, rc.P_MPa):.0f} MPa, gets to {rc.T_C.max():.0f} °C and takes {rc.t_end_process:.0f} s. At 70 MPa the
        compressibility factor is about 1.47: the molecules take up real space, so the gas is far less dense than the ideal law says.
        <br><br>Now flip it around. A station that measured the real tank and used the ideal gas law would think a full tank at
        70 MPa and 15 °C holds {kg_believed:.1f} kg (it really holds {veh.capacity_kg} kg), and it would stop the fill at
        {P_full_ideal/1e6:.0f} MPa believing the car was full when it was really only {soc_really*100:.0f}% full.
        The real-gas model is the NIST reference equation for hydrogen (Leachman et al.), evaluated with CoolProp.</div>""",
                    unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(P.fig_Z(), width="stretch", key="chart_13")
    acc = eos_accuracy()
    with c2:
        st.markdown("##### Density at 70 MPa, 15 °C (the 100% SOC point)")
        st.dataframe(pd.DataFrame([{"Model": get_eos(k).name, "Density (kg/m³)": round(v["rho"], 2),
                                    "Error vs. reference": f"{v['err_pct']:+.1f}%"} for k, v in acc.items()]),
                     hide_index=True, width="stretch")
        st.markdown('<p class="note">Ideal gas: P = ρRT. Real gas: P = ZρRT, with Z from the NIST reference '
                    'equation for hydrogen (Leachman et al., 2009) via CoolProp. Same idea as the generalized '
                    'compressibility chart, but exact for hydrogen.</p>', unsafe_allow_html=True)

# ---- System identification ------------------------------------------------------------
with ADV[0]:
    st.markdown("#### Can the station figure out the tank size on its own?")
    if not fill or r.y[6][-1] < 0.3:
        st.info("Tank identification uses the dispensed mass, so switch to Refuel (and let at least a little hydrogen flow).")
    else:
        sid = run_sysid(KEY)
        V_end, s_end = sid.V_est[-1] * 1000, sid.V_sigma[-1] * 1000
        ok = np.abs(sid.V_est - sid.V_true) / sid.V_true < 0.02
        stay = np.where(~ok)[0]
        t2 = sid.t[stay[-1] + 1] if len(stay) and stay[-1] + 1 < len(sid.t) else (sid.t[0] if not len(stay) else None)
        c = st.columns(4)
        c[0].metric("Estimated volume", f"{V_end:.1f} L", f"true {sid.V_true*1000:.1f} L", delta_color="off")
        c[1].metric("Uncertainty (1σ)", f"± {s_end:.2f} L")
        c[2].metric("Estimated capacity", f"{sid.cap_est[-1]:.2f} kg", f"true {sid.cap_true:.2f} kg", delta_color="off")
        c[3].metric("Locked within 2% after", f"{t2:.0f} s" if t2 is not None else "not yet")
        st.plotly_chart(P.animate_time(P.fig_sysid(sid)), width="stretch", key="chart_14")
        st.markdown(r"""<p class="note">Real stations often can't talk to the car, so they don't know how big the tank is. This lab
        lets the station work it out during the fill from its own noisy sensors (pressure ±0.1 MPa, temperature ±0.5 °C, mass meter ±0.5%).
        Mass conservation says the hydrogen dispensed so far equals what's in the tank now minus what was there at the start:</p>""",
                    unsafe_allow_html=True)
        st.latex(r"M_{in}(t) = V\,\rho\big(P(t),T(t)\big) - m_0")
        st.markdown('<p class="note">That is linear in the two unknowns (V and m₀), so recursive least squares updates both '
                    'every sample, along with a covariance that says how sure it is. Watch the band shrink as the '
                    'density changes and the data become informative.</p>', unsafe_allow_html=True)

# ---- Conservation ----------------------------------------------------------------
with ADV[1]:
    st.markdown("#### Is mass and energy actually conserved?")
    c = st.columns(3)
    c[0].metric("Worst mass residual", f"{res['mass']:.1e}")
    c[1].metric("Worst gas energy residual", f"{res['gas_energy']:.1e}")
    c[2].metric("Worst total energy residual", f"{res['total_energy']:.1e}")
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(P.animate_time(P.fig_residuals(r)), width="stretch", key="chart_15")
    y = r.y
    with c2:
        st.markdown("##### Accounting at the end of the run")
        st.dataframe(pd.DataFrame({
            "Term": ["Initial mass m₁", "Mass in, ∫ṁ_in dt", "Mass out, ∫ṁ_out dt", "Final mass m₂", "m₂ − m₁ − (in − out)",
                     "Internal energy change U₂ − U₁", "Enthalpy in, ∫ṁ_in h_in dt", "Enthalpy out, ∫ṁ_out h dt",
                     "Heat to the liner, ∫Q̇ dt", "ΔU − (H_in − H_out − Q)"],
            "Value": [f"{y[0][0]:.4f} kg", f"{y[6][-1]:.4f} kg", f"{y[7][-1]:.4f} kg", f"{y[0][-1]:.4f} kg",
                      f"{(y[0][-1]-y[0][0])-(y[6][-1]-y[7][-1]):.1e} kg",
                      f"{(y[1][-1]-y[1][0])/1e3:,.1f} kJ", f"{y[8][-1]/1e3:,.1f} kJ", f"{y[9][-1]/1e3:,.1f} kJ",
                      f"{y[10][-1]/1e3:,.1f} kJ", f"{((y[1][-1]-y[1][0])-(y[8][-1]-y[9][-1]-y[10][-1]))/1e3:.1e} kJ"],
        }), hide_index=True, width="stretch")
    st.markdown('<p class="note">The solver integrates the mass and energy flows as extra states, so the books can be '
                'checked independently of the tank state. Residuals near 10⁻¹⁵ are round-off: the model conserves both '
                'exactly. Enthalpy values use CoolProp\'s reference state, so only differences are meaningful.</p>',
                unsafe_allow_html=True)
    sk = P.fig_heat_sankey(r)
    if sk is not None:
        st.plotly_chart(sk, width="stretch", key="chart_16")

# ---- Physics and validation ---------------------------------------------------------
with ADV[2]:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Assumptions")
        st.markdown("""
- Uniform gas state in the tank (one lumped control volume; real tanks stratify a little during slow fills).
- Rigid tank: volume does not change with pressure.
- Three tanks treated as one with the same total volume and inner area.
- Heat path: gas → polymer liner → carbon-fiber shell → still air outside.
- Station delivers gas at the precooling temperature; hose losses are folded into the valve.
- Injector mixing and stratification follow the jet Reynolds-number scaling; the stratification factor is a modeling assumption.
- Defuel vents to atmosphere through the same valve model.
- Precooling electricity = heat removed ÷ COP, with COP at 40% of the Carnot value.
""")
    with c2:
        st.markdown("#### Validation")
        with st.spinner("Running validation cases…"):
            vfill, vblow, vacc, vtol = run_validation()
        st.table(pd.DataFrame([
            {"Check": "Ideal-gas adiabatic fill vs. exact solution",
             "Result": f"{vfill['T_sim']:.3f} K vs. {vfill['T_exact']:.3f} K (error {vfill['err']:.1e} K)"},
            {"Check": "Real-gas adiabatic blowdown stays isentropic",
             "Result": f"entropy drift {vblow['s_drift']:.2f} J/kg·K over {vblow['T1']-vblow['T2']:.0f} K of cooling"},
            {"Check": "Density at 70 MPa, 15 °C (100% SOC point) vs. SAE J2601",
             "Result": f"{vacc['coolprop']['rho']:.2f} kg/m³ (J2601: 40.2); ideal gas would say {vacc['ideal']['rho']:.1f} ({vacc['ideal']['err_pct']:+.0f}%)"},
            {"Check": "Solver tolerance study (rtol 1e-4 → 1e-9)",
             "Result": f"fill time {min(x['t_end'] for x in vtol):.2f}–{max(x['t_end'] for x in vtol):.2f} s, "
                       f"peak {min(x['T_peak'] for x in vtol):.2f}–{max(x['T_peak'] for x in vtol):.2f} °C"},
            {"Check": "Mass and energy conservation (this run)", "Result": f"worst residual {max(res.values()):.1e}"},
            {"Check": "Realistic behavior vs. SAE J2601 practice",
             "Result": "−40 °C precool, 3–4 min fill ends near 80 °C; warm precool forces slower fills"},
        ]).set_index("Check"))
        st.markdown('<p class="note">The isentropic blowdown check is independent: the model never uses entropy, so if the '
                    'real-gas energy balance were wrong the entropy would drift.</p>', unsafe_allow_html=True)
        st.markdown("#### Real-world data used")
        st.markdown("""
- Toyota Mirai (2nd gen): 5.6 kg of hydrogen in three Type IV tanks at 70 MPa nominal working pressure.
- SAE J2601 limits: gas 85 °C max and −40 °C min, 87.5 MPa max, precooling −40 to −33 °C for H70-T40.
- 100% state of charge = density at 70 MPa and 15 °C (40.2 kg/m³).
""")
        st.markdown("#### References")
        st.markdown("""
1. SAE International. *J2601: Fueling Protocols for Light Duty Gaseous Hydrogen Surface Vehicles.* SAE, 2020.
2. Leachman, J. W., et al. "Fundamental Equations of State for Parahydrogen, Normal Hydrogen, and Orthohydrogen." *Journal of Physical and Chemical Reference Data*, vol. 38, no. 3, 2009, pp. 721–748.
3. Bell, I. H., et al. "Pure and Pseudo-pure Fluid Thermophysical Property Evaluation and the Open-Source Thermophysical Property Library CoolProp." *Industrial & Engineering Chemistry Research*, vol. 53, no. 6, 2014, pp. 2498–2508.
4. Dicken, C. J. B., and W. Mérida. "Measured Effects of Filling Time and Initial Mass on the Temperature Distribution within a Hydrogen Cylinder during Refuelling." *Journal of Power Sources*, vol. 165, no. 1, 2007, pp. 324–336.
5. Çengel, Y. A., and M. A. Boles. *Thermodynamics: An Engineering Approach.* McGraw-Hill.
""")


# ---- Help ------------------------------------------------------------------------------
with T[9]:
    st.markdown("#### How to use H2 Refuel Lab")
    if not ss.get("show_guide", True):
        if st.button("Show the welcome guide again"):
            ss.show_guide = True
            st.rerun()
    h1, h2 = st.columns(2, gap="large")
    with h1:
        st.markdown("""
**Moving around**
- **Tabs** across the top switch between views. The status pill at the top right is visible from every tab.
- The **control panel** on the left holds every setting, grouped into sections you can open and close.
  A closed section's title shows its current value (for example "Station: precool −40 °C").
- Every change re-runs the simulation automatically. There is no Run button.

**The Control room**
- **Play / Pause / Restart**, the **slider** and the **speed** menu control the replay. At 1× a whole fill plays in about 20 seconds.
- **Click any part of the drawing** to change it or break it: storage bank, precooler, control valve, filter (FT),
  controller (TC), dispenser, car, tank, tank inlet, and the car's data link. A dashed outline shows what's clickable.
- Under the scene, the **live equations** show the mass and energy balances with the numbers at the current moment. For trends over time, see the **Graphs** and **Operating map** tabs.

**Animated charts**
- Every chart that changes over time has **▶ Play**, **❚❚ Pause** and **▶ Resume** buttons and a time slider underneath it.
- Play always starts from the beginning; Resume continues from where you paused. Drag the slider to jump to any moment.

**Sandbox and experiments**
- **Lab mode: Sandbox** (the default) has no goal and no score. Change anything and watch the system respond.
- In the **Sandbox** tab, press **Record this run** to save the current settings and results as an experiment.
  Change something, record again, and compare as many experiments as you like: overlaid graphs, a results table
  that lists what's different, and a ranking that picks the winner for the goal you choose.
- **Let the lab run a series** varies one setting over a range for you, so you can find a limit (for example, the smallest chiller that still fills safely).
- **Save your data** downloads the results table and every time step as CSV, plus an experiment file that loads back into the app later.

**Missions**
- Set **Lab mode** to **Mission** and pick one. The mission fixes some settings (greyed out) and leaves you the ones to tune.
- The mission bar shows pass or fail live. Open **Score breakdown and hint** for the details.

**Faults**
- Pick one under **Fault injection** in the left panel, or click a part in the drawing and choose **Break it**.
- The **Fault drill** tab asks for your prediction before revealing the answer.
""")
    with h2:
        st.markdown("**Glossary**")
        st.markdown("""<dl class="gloss">
<dt>MPa (megapascal)</dt><dd>Pressure unit. 1 MPa ≈ 10 atmospheres ≈ 145 psi. The car's tanks are rated for 70 MPa, about 10,000 psi.</dd>
<dt>State of charge (SOC)</dt><dd>How full the tank is, by mass: gas density ÷ density at 70 MPa and 15 °C. 100% is about 5.6 kg in a Mirai.</dd>
<dt>SAE J2601</dt><dd>The industry standard for hydrogen car refueling. It sets the limits used here: gas 85 °C max, −40 °C min, 87.5 MPa max.</dd>
<dt>Precooling</dt><dd>Chilling the hydrogen (to −40 °C at a standard station) before it enters the car, so the tank doesn't overheat.</dd>
<dt>Cooling capacity</dt><dd>The most heat the precooler can pull out of the gas, in kW. If a high flow needs more than that, the gas leaves warmer than the setpoint.</dd>
<dt>Flow limit</dt><dd>A cap on the dispenser's mass flow in grams per second. Capping the flow can turn a dangerous wide-open fill into a safe one.</dd>
<dt>Ramp rate</dt><dd>How fast the station raises the tank pressure, in MPa per minute. Faster means a quicker fill but a hotter tank.</dd>
<dt>Adaptive controller</dt><dd>Watches the tank temperature, predicts it 20 s ahead, and speeds up or slows the fill to stay under a setpoint.</dd>
<dt>Type IV tank</dt><dd>A plastic (polymer) liner wrapped in carbon fiber. The liner touches the gas; the carbon shell carries the pressure.</dd>
<dt>Hot spot</dt><dd>With a slow, gentle inlet the gas doesn't mix well and a hotter layer forms. The safety limit applies to the hottest gas.</dd>
<dt>Compressibility factor Z</dt><dd>Z = P / (ρRT). Z = 1 is an ideal gas. Hydrogen at 70 MPa has Z ≈ 1.47, so it's much less dense than PV = mRT predicts.</dd>
<dt>Choked flow</dt><dd>When the pressure drop across the valve is large enough, the gas hits the speed of sound and the flow stops depending on downstream pressure.</dd>
<dt>Defuel (blowdown)</dt><dd>Venting the tank for service. The expanding gas gets very cold, so the limit to watch is −40 °C.</dd>
<dt>Safety trip</dt><dd>The station stops the process the moment a limit is reached.</dd>
<dt>PT, TT, FT, TC</dt><dd>Engineering-drawing tags: pressure transmitter, temperature transmitter, flow transmitter, temperature controller.</dd>
</dl>""", unsafe_allow_html=True)

st.markdown('<p class="note" style="margin-top:28px">H2 Refuel Lab, AME 310 Advanced Interactive Project. Aaron Tai, USC.</p>',
            unsafe_allow_html=True)
