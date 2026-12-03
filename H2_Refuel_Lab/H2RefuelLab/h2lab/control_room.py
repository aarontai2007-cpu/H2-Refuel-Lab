"""Animated control-room view (HTML/SVG/JS) rendered inside Streamlit.

The physics is solved in Python first; this component only plays the result back.
Everything shown is synchronized to one playback clock: the schematic, the gauges,
the trend chart and the mini operating map.
"""
import json

import numpy as np

from .vehicles import C_TO_K, WARN_P_FRAC


def _level(Pm, Tc, p):
    Tmax, Tmin, Pmax = p.T_max - C_TO_K, p.T_min - C_TO_K, p.P_max / 1e6
    if Tc >= Tmax - 1e-6 or Tc <= Tmin + 1e-6 or Pm >= Pmax - 1e-6:
        return 2
    if Tc >= Tmax - 5 or Tc <= Tmin + 5 or Pm >= WARN_P_FRAC * Pmax:
        return 1
    return 0


def build_payload(r, n=320):
    from .eos import R_H2
    from .model import INLETS, VALVE_TYPES
    p = r.params
    idx = np.linspace(0, len(r.t) - 1, min(n, len(r.t))).round().astype(int)
    A = r.a
    sel = lambda a, k=1.0, d=2: [round(float(x) * k, d) for x in np.asarray(a)[idx]]
    Tc = A["T"] - C_TO_K
    Pm = A["P"] / 1e6
    vent = A["mdot_out"] - A["mdot_leak"] - A["mdot_prv"]
    Ein = A["mdot_in"] * (A["h_in"] - A["u"]) / 1e3            # kW, reference-state independent
    Eout = A["mdot_out"] * (A["h"] - A["u"]) / 1e3
    Z = A["P"] / (A["rho"] * R_H2 * A["T"])
    ratio = np.where(A["P_s"] > 0, A["P"] / np.maximum(A["P_s"], 1), 0) if p.mode == "fill" else p.P_back / np.maximum(A["P"], 1)
    faults = [dict(t=f.time, label=f.kind) for f in p.faults if f.time <= r.t[-1]]
    return dict(
        t=sel(r.t, 1, 2), P=sel(Pm), T=sel(Tc, 1, 2), Thot=sel(A["T_hot"] - C_TO_K, 1, 2), Tw=sel(A["Tw"] - C_TO_K, 1, 2),
        Ts=sel(A["Ts"] - C_TO_K, 1, 2), Tmeas=sel(A["T_meas"] - C_TO_K, 1, 2), soc=sel(A["soc"], 100, 2),
        mi=sel(A["mdot_in"], 1000, 2), mo=sel(vent, 1000, 2), leak=sel(A["mdot_leak"], 1000, 3), prv=sel(A["prv_lift"], 1, 3),
        op=sel(A["opening"], 100, 1), Tin=sel(A["T_in"] - C_TO_K, 1, 2), Ps=sel(A["P_s"], 1e-6, 2),
        m=sel(r.y[0], 1, 4), Ein=sel(Ein, 1, 2), Eout=sel(Eout, 1, 2), Q=sel(A["Q_gw"], 1e-3, 2), hi=sel(A["h_i"], 1, 1),
        Z=sel(Z, 1, 4), rho=sel(A["rho"], 1, 2), ratio=sel(ratio, 1, 3), qc=sel(A["q_cool"], 1e-3, 2),
        lvl=[_level(Pm[i], max(Tc[i], A["T_hot"][i] - C_TO_K), p) for i in idx],
        tEnd=round(float(r.t_end_process), 1), stop=r.stop_reason, mode=p.mode,
        vehicle=p.vehicle.name, eos=r.eos_name, faults=faults, V=round(p.vehicle.V * 1000, 1), Ai=round(p.vehicle.area_inner, 2),
        Tmax=round(p.T_max - C_TO_K, 1), Tmin=round(p.T_min - C_TO_K, 1), Pmax=round(p.P_max / 1e6, 1), wp=WARN_P_FRAC,
        nwp=round(p.vehicle.nwp / 1e6, 0), Tamb=round(p.T_amb - C_TO_K, 1), cap=p.vehicle.capacity_kg,
        inlet=p.inlet, inletName=INLETS[p.inlet]["name"], valve=VALVE_TYPES[p.valve_type].split(" (")[0],
        prvOn=bool(p.prv), prvSet=round(p.prv_set / 1e6, 1), rcrit=round(((2 / 2.41) ** (1.41 / 0.41)), 3),
        control={"manual": "Manual valve", "ramp": "Fixed ramp (J2601-style)",
                 "adaptive": "Adaptive predictive"}[p.control],
    )


def build_hotspots(ui: dict, locked=lambda k: False):
    """Clickable parts of the diagram. Each option carries the exact UI changes it applies."""
    from .eos import EOS_CHOICES
    from .model import FAULT_LABELS, INLETS, VALVE_TYPES
    from .scenario import DEFUEL_FAULTS, FAULT_VALUE, FILL_FAULTS
    from .vehicles import VEHICLES
    fill = ui["mode"] == "Refuel"
    faults_ok = FILL_FAULTS if fill else DEFUEL_FAULTS

    def opt(label, changes, on):
        return dict(label=label, changes=changes, on=bool(on), locked=any(locked(k) for k in changes if not k.startswith("_")))

    def fault_group(kinds):
        out = []
        for k in kinds:
            lab = FAULT_LABELS[k]
            if lab not in faults_ok:
                continue
            ch = {"fault": lab, "fault_time": 60 if k not in ("leak",) else 5}
            if k in FAULT_VALUE:
                ch["fault_value"] = FAULT_VALUE[k][4]
            out.append(opt(lab, dict(ch, _msg=f"Fault injected: {lab.lower()}"), ui["fault"] == lab))
        if not out:
            return []
        out.append(opt("No fault", {"fault": "None", "_msg": "Fault cleared"}, ui["fault"] not in [FAULT_LABELS[k] for k in kinds]))
        return [dict(label="Break it", options=out)]

    H = []
    if fill:
        H.append(dict(id="bank", x=14, y=158, w=100, h=218, title="Storage bank",
                      blurb="High-pressure buffer tanks that push hydrogen through the dispenser.",
                      groups=[dict(label="Bank pressure", options=[opt(f"{v} MPa", {"P_supply_MPa": v, "_msg": f"Storage bank at {v} MPa"},
                                                                       ui["P_supply_MPa"] == v) for v in (80, 85, 90, 95, 100)])]
                      + fault_group(["supply_drop"])))
        H.append(dict(id="pc", x=134, y=240, w=96, h=120, title="Precooler",
                      blurb="Chills the hydrogen before the nozzle. Colder gas means a cooler tank, but the chiller burns more electricity.",
                      groups=[dict(label="Outlet temperature", options=[opt(f"{v} °C", {"precool_C": v, "_msg": f"Precooling set to {v} °C"},
                                                                            ui["precool_C"] == v) for v in (-40, -33, -30, -20, -10, 0)])]
                      + fault_group(["precooler_failure"])))
    H.append(dict(id="valve", x=242, y=236, w=52, h=96, title="Control valve",
                  blurb="Throttles the flow. The trim sets how flow area grows as the stem opens.",
                  groups=[dict(label="Trim", options=[opt(lab.split(" (")[0], {"valve_type": k, "_msg": f"Valve trim: {lab.split(' (')[0].lower()}"},
                                                          ui["valve_type"] == k) for k, lab in VALVE_TYPES.items()])]
                  + fault_group(["valve_stuck_open", "valve_closure"])))
    H.append(dict(id="ft", x=298, y=262, w=40, h=62, title="Filter and flow meter",
                  blurb="Filters particles out of the gas and measures the mass flow (FT).",
                  groups=fault_group(["filter_clog"])))
    ctrl_opts = ["manual", "ramp", "adaptive"] if fill else ["manual", "adaptive"]
    names = {"manual": "Manual valve", "ramp": "Fixed ramp", "adaptive": "Adaptive"}
    H.append(dict(id="tc", x=478, y=78, w=44, h=44, title="Controller (TC)",
                  blurb="Decides how fast to fill. The adaptive one reads the tank temperature (TT) and predicts 20 s ahead.",
                  groups=[dict(label="Strategy", options=[opt(names[k], {"control": k, "_msg": f"Controller: {names[k].lower()}"},
                                                              ui["control"] == k) for k in ctrl_opts])]
                  + fault_group(["sensor_bias"])))
    to_def = {"mode": "Defuel", "P0_MPa": 70.0, "control": "manual", "opening_pct": 40, "fault": "None", "_msg": "Switched to defueling"}
    to_fill = {"mode": "Refuel", "P0_MPa": 2.0, "control": "adaptive", "fault": "None", "_msg": "Switched to refueling"}
    H.append(dict(id="disp", x=386, y=144, w=72, h=238, title="Dispenser",
                  blurb="Refuel pushes hydrogen into the car. Defuel vents the tank through the vent stack for service.",
                  groups=[dict(label="Operation", options=[opt("Refuel", to_fill, fill), opt("Defuel", to_def, not fill)])]))
    H.append(dict(id="car", x=476, y=226, w=176, h=158, title="Vehicle",
                  blurb="Pick the car. The tank volume and capacity change with it.",
                  groups=[dict(label="Vehicle", options=[opt(v.name, {"vehicle": k, "_msg": f"Vehicle: {v.name}"}, ui["vehicle"] == k)
                                                         for k, v in VEHICLES.items()])]))
    H.append(dict(id="tank", x=518, y=292, w=208, h=48, title="Hydrogen tank",
                  blurb="Type IV tank: polymer liner inside a carbon-fiber shell. Pick the gas model and the relief valve.",
                  groups=[dict(label="Gas model", options=[opt(lab.split(" (")[0], {"eos": k, "_msg": f"Gas model: {lab.split(' (')[0].lower()}"},
                                                               ui["eos"] == k) for k, lab in EOS_CHOICES.items()]),
                          dict(label="Pressure relief valve", options=[opt("None", {"prv": False, "_msg": "Relief valve removed"}, not ui["prv"])]
                               + [opt(f"Set at {v:g} MPa", {"prv": True, "prv_set_MPa": float(v), "_msg": f"Relief valve set at {v:g} MPa"},
                                      ui["prv"] and abs(ui["prv_set_MPa"] - v) < 1e-6) for v in (80, 82.5, 85, 87.5)])]))
    H.append(dict(id="inlet", x=728, y=290, w=40, h=52, title="Tank inlet (injector)",
                  blurb="Sprays hydrogen into the tank. Jet speed sets how well the gas mixes and how fast heat reaches the wall.",
                  groups=[dict(label="Injector", options=[opt(v["name"].split(",")[0], {"inlet": k, "_msg": f"Injector: {v['name'].split(',')[0].lower()}"},
                                                              ui["inlet"] == k) for k, v in INLETS.items()])]
                  + fault_group(["leak"])))
    if fill:
        H.append(dict(id="ir", x=866, y=214, w=100, h=30, title="Vehicle data link",
                      blurb="Infrared link that sends the tank temperature and pressure from the car to the station.",
                      groups=fault_group(["comm_loss"])))
    return H


def control_room_html(r, hotspots=None) -> str:
    payload = build_payload(r)
    payload["hot"] = hotspots or []
    return TEMPLATE.replace("__DATA__", json.dumps(payload))


TEMPLATE = r"""<!doctype html><html><head><meta charset="utf-8">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&family=STIX+Two+Text:ital@0;1&display=swap" rel="stylesheet">
<style>
:root{--base:#0F1722;--panel:#16212E;--line:#26364A;--ink:#E8EEF5;--mute:#8FA3B8;--frost:#7FD3FF;--ember:#FF8A3D;--trip:#FF4D5E;--ok:#5BD6A0}
*{box-sizing:border-box}
html,body{margin:0;background:transparent;color:var(--ink);font-family:"IBM Plex Sans",system-ui,sans-serif}
.wrap{display:grid;grid-template-columns:minmax(0,1fr);gap:12px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:16px}
.scene{padding:0;overflow:hidden;position:relative}
.shead{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;padding:14px 18px 0}
.shead h3{margin:0;font-size:17px;font-weight:600}
.shead .sub{color:var(--mute);font-size:12.5px;margin-top:3px}
.fault{background:rgba(255,77,94,.14);border:1px solid rgba(255,77,94,.45);color:#FF8A94;border-radius:999px;padding:5px 12px;font-size:13px;font-weight:600;white-space:nowrap;animation:pulse 1.6s ease-in-out infinite}
@keyframes pulse{50%{box-shadow:0 0 0 6px rgba(255,77,94,.08)}}
.hint svg{width:13px;height:13px;display:inline-block;flex:none}
.hint{display:inline-flex;align-items:center;gap:6px;margin-top:6px;font-size:12px;color:var(--frost);background:rgba(127,211,255,.08);border:1px solid rgba(127,211,255,.25);border-radius:999px;padding:3px 10px}
.hs{fill:rgba(127,211,255,0);stroke:rgba(127,211,255,0);stroke-width:1.6;cursor:pointer;transition:fill .15s,stroke .15s;outline:none}
.hs:hover,.hs:focus-visible,.hs.sel{fill:rgba(127,211,255,.07);stroke:rgba(127,211,255,.85);stroke-dasharray:5 4}
.hs.intro{animation:hsin 1.2s ease-in-out 2}
@keyframes hsin{50%{stroke:rgba(127,211,255,.7);fill:rgba(127,211,255,.06)}}
.pop{position:absolute;z-index:5;width:300px;background:#0F1A26;border:1px solid #33506E;border-radius:14px;padding:12px 14px 12px;box-shadow:0 18px 40px rgba(0,0,0,.45);opacity:0;transform:translateY(4px);transition:opacity .14s,transform .14s;pointer-events:none}
.pop.open{opacity:1;transform:none;pointer-events:auto}
.pop h5{margin:0;font-size:15px;font-weight:600;display:flex;justify-content:space-between;align-items:center}
.pop h5 button{background:transparent;color:var(--mute);min-width:0;padding:0 4px;font-size:18px;line-height:1}
.pop p{margin:4px 0 8px;font-size:12.5px;color:#B9C7D6;line-height:1.4}
.pop .gl{font-size:11.5px;color:var(--mute);margin:8px 0 5px}
.pop .chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{background:#16212E;color:var(--ink);border:1px solid var(--line);border-radius:999px;padding:5px 11px;font-size:12.5px;font-weight:500;min-width:0;cursor:pointer}
.chip:hover{border-color:var(--frost)}
.chip.on{background:var(--frost);color:#0F1722;border-color:var(--frost)}
.chip.brk{border-color:rgba(255,77,94,.45);color:#FF9AA4}
.chip.brk.on{background:var(--trip);color:#fff;border-color:var(--trip)}
.chip[disabled]{opacity:.4;cursor:not-allowed}
.busy{position:absolute;inset:0;background:rgba(15,23,34,.55);display:none;align-items:center;justify-content:center;z-index:6;border-radius:16px;font-weight:600;color:var(--frost);backdrop-filter:blur(2px)}
.busy.on{display:flex}
@media (prefers-reduced-motion:reduce){.hs.intro{animation:none}.pop{transition:none}}
@media (prefers-reduced-motion:reduce){.fault{animation:none}}
svg{display:block;width:100%;height:auto}
.inst{padding:12px 14px;display:grid;grid-template-columns:minmax(170px,1.1fr) 120px 120px minmax(0,2.8fr);gap:14px;align-items:center}
.inst .col{display:flex;flex-direction:column;gap:8px}
.status{border-radius:10px;padding:10px 12px;font-weight:600;font-size:14px;display:flex;gap:10px;align-items:center;transition:background .25s,color .25s}
.status .dot{width:10px;height:10px;border-radius:50%;background:currentColor;box-shadow:0 0 10px currentColor;flex:none}
.s0{background:rgba(91,214,160,.12);color:var(--ok)} .s1{background:rgba(255,138,61,.14);color:var(--ember)} .s2{background:rgba(255,77,94,.16);color:var(--trip)}
.gauges{display:contents}
.readout{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}
.ro{background:#111B26;border:1px solid var(--line);border-radius:10px;padding:7px 10px}
.ro .k{font-size:11.5px;color:var(--mute)}
.ro .v{font-family:"Barlow Condensed","IBM Plex Sans",sans-serif;font-weight:600;font-size:27px;line-height:1.05;font-variant-numeric:tabular-nums}
.ro .u{font-size:12px;color:var(--mute);margin-left:3px;font-family:"IBM Plex Sans",sans-serif}
.wide{grid-column:1/3}
.meta{font-size:12px;color:var(--mute);line-height:1.45}
.meta b{color:var(--ink);font-weight:500}
.ctrl{display:flex;align-items:center;gap:12px;padding:10px 14px}
button{font-family:inherit;font-size:14px;font-weight:600;color:var(--base);background:var(--frost);border:0;border-radius:9px;padding:8px 16px;cursor:pointer;min-width:84px}
button.ghost{background:transparent;color:var(--ink);border:1px solid var(--line)}
button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid var(--frost);outline-offset:2px}
input[type=range]{flex:1;accent-color:var(--frost)}
select{background:#111B26;color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:6px 8px;font-family:inherit}
.clock{font-family:"Barlow Condensed","IBM Plex Sans",sans-serif;font-size:24px;font-variant-numeric:tabular-nums;min-width:110px;text-align:right}
.tag{font-size:12px;color:var(--mute)}
.trend{padding:12px 14px;display:grid;grid-template-columns:minmax(0,1fr) 270px;gap:14px}
.cap{font-size:12px;color:var(--mute);margin:0 0 6px}
canvas{width:100%;display:block}
.eqs{padding:14px 16px 16px}
.panel{min-height:268px}
.seg{display:flex;gap:6px;background:#111A25;border:1px solid var(--line);border-radius:12px;padding:4px;width:max-content}
.seg button{background:transparent;color:var(--mute);min-width:0;padding:7px 14px;font-weight:500}
.seg button.on{background:#22344A;color:var(--ink)}
.eqs h4{margin:0 0 10px;font-size:14px;font-weight:600}
.eqs h4 span{color:var(--mute);font-weight:400}
.eqgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:10px}
.eq{background:#111B26;border:1px solid var(--line);border-radius:12px;padding:10px 12px;display:flex;flex-direction:column;gap:6px;min-height:132px}
.eq .nm{font-size:12px;color:var(--frost)}
.eq .f{font-family:"STIX Two Text","Cambria Math","Times New Roman",serif;font-size:17px;line-height:1.3}
.eq .f i{font-style:italic}
.eq .n{font-family:"STIX Two Text","Cambria Math","Times New Roman",serif;font-size:15px;color:#C9D5E2;font-variant-numeric:tabular-nums;line-height:1.35}
.eq .r{font-size:12px;color:var(--mute);margin-top:auto}
.eq .r b{color:var(--ink);font-weight:600}
@media (max-width:980px){.inst{grid-template-columns:1fr 1fr}.inst .readout{grid-column:1/3}}
@media (max-width:900px){.trend{grid-template-columns:1fr}}
@media (prefers-reduced-motion:reduce){.status{transition:none}}
</style></head><body>
<div class="wrap">
<div class="card scene">
<div class="shead"><div><h3 id="title"></h3><div class="sub" id="subtitle"></div><div class="hint" id="hint" hidden>
<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 11V5a2 2 0 1 1 4 0v6"/><path d="M13 9a2 2 0 1 1 4 0v3"/><path d="M17 11a2 2 0 1 1 4 0v4a7 7 0 0 1-7 7h-1a7 7 0 0 1-6-3.4L4 15a2 2 0 0 1 3.3-2.2L9 15"/></svg>
Click any part of the station to change it, or break it</div></div><div class="fault" id="fault" hidden></div></div>
<div class="pop" id="pop" role="dialog" aria-modal="false"></div><div class="busy" id="busy">Re-solving the balances…</div>
<svg id="svg" viewBox="0 20 1000 410" role="img" aria-label="Animated process schematic: storage bank, precooler, control valve, dispenser, hose and the car's tanks">
<defs>
  <pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse"><path d="M20 0H0V20" fill="none" stroke="#1B2939" stroke-width="1"/></pattern>
  <linearGradient id="metal" x1="0" x2="1"><stop offset="0" stop-color="#233347"/><stop offset=".45" stop-color="#3E5570"/><stop offset="1" stop-color="#1C2A3A"/></linearGradient>
  <linearGradient id="kiosk" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2A3C52"/><stop offset="1" stop-color="#182433"/></linearGradient>
  <linearGradient id="body" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2A3D53"/><stop offset="1" stop-color="#16222F"/></linearGradient>
  <linearGradient id="h2fill" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="#2B6CFF" stop-opacity=".85"/><stop offset="1" stop-color="#7FD3FF" stop-opacity=".55"/></linearGradient>
  <linearGradient id="gasg" x1="0" x2="1"><stop id="g0" offset="0"/><stop id="g1" offset=".55"/><stop id="g2" offset="1"/></linearGradient>
  <linearGradient id="jetg" x1="1" x2="0"><stop id="j0" offset="0" stop-opacity=".95"/><stop id="j1" offset="1" stop-opacity="0"/></linearGradient>
  <radialGradient id="floor" cx=".5" cy=".5" r=".5"><stop offset="0" stop-color="#000" stop-opacity=".45"/><stop offset="1" stop-color="#000" stop-opacity="0"/></radialGradient>
  <filter id="glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="3.5" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
  <filter id="soft"><feGaussianBlur stdDeviation="2.2"/></filter>
  <clipPath id="tankClip"><rect x="522" y="296" width="238" height="40" rx="20"/></clipPath>
  <clipPath id="bankClip"><rect x="22" y="180" width="24" height="190" rx="12"/><rect x="52" y="180" width="24" height="190" rx="12"/><rect x="82" y="180" width="24" height="190" rx="12"/></clipPath>
</defs>
<rect width="1000" height="430" fill="#121C28"/><rect width="1000" height="430" fill="url(#grid)"/>
<line x1="0" y1="380" x2="1000" y2="380" stroke="#2A3B50" stroke-width="2"/>
<ellipse cx="740" cy="382" rx="250" ry="10" fill="url(#floor)"/>

<!-- signal lines (P&ID dashed): TT -> controller -> valve actuator -->
<path id="sig" d="M640 257 V100 H268 V228" fill="none" stroke="#5B7590" stroke-width="1.4" stroke-dasharray="5 4"/>
<path id="sig2" d="M590 257 V244" fill="none" stroke="#5B7590" stroke-width="1.4" stroke-dasharray="5 4"/>

<!-- process piping -->
<path d="M106 310 H404 V232 H444" fill="none" stroke="#2D3E52" stroke-width="8" stroke-linejoin="round"/>
<path d="M106 310 H404 V232 H444" fill="none" stroke="#3F5873" stroke-width="2" stroke-linejoin="round" transform="translate(0 -2)"/>
<path d="M357 310 V70" fill="none" stroke="#2D3E52" stroke-width="7"/>
<rect x="350" y="58" width="14" height="14" rx="3" fill="#2D3E52"/>
<text x="357" y="48" text-anchor="middle" font-size="11.5" fill="#8FA3B8">Vent stack</text>
<g id="plume"></g>

<!-- storage bank -->
<g id="bankG">
  <rect x="22" y="180" width="24" height="190" rx="12" fill="url(#metal)"/><rect x="52" y="180" width="24" height="190" rx="12" fill="url(#metal)"/><rect x="82" y="180" width="24" height="190" rx="12" fill="url(#metal)"/>
  <g clip-path="url(#bankClip)"><rect id="bankLvl" x="20" y="200" width="90" height="170" fill="url(#h2fill)"/></g>
  <rect x="22" y="180" width="24" height="190" rx="12" fill="none" stroke="#4C6580"/><rect x="52" y="180" width="24" height="190" rx="12" fill="none" stroke="#4C6580"/><rect x="82" y="180" width="24" height="190" rx="12" fill="none" stroke="#4C6580"/>
  <text x="64" y="168" text-anchor="middle" font-size="12" fill="#8FA3B8">Storage bank</text>
  <text id="pSup" x="64" y="400" text-anchor="middle" font-size="13" font-weight="600" fill="#E8EEF5"></text>
</g>

<!-- precooler with fan -->
<g id="pcG">
  <rect id="pcBox" x="140" y="258" width="84" height="96" rx="12" fill="#132233" stroke="#7FD3FF" stroke-width="1.5"/>
  <circle cx="182" cy="290" r="22" fill="#0E1A27" stroke="#2D4A66"/>
  <g id="fan" transform="translate(182 290)">
    <path d="M0 0 C6 -6 6 -16 0 -19 C-4 -12 -3 -5 0 0Z" fill="#7FD3FF" opacity=".85"/>
    <path d="M0 0 C6 -6 6 -16 0 -19 C-4 -12 -3 -5 0 0Z" fill="#7FD3FF" opacity=".85" transform="rotate(120)"/>
    <path d="M0 0 C6 -6 6 -16 0 -19 C-4 -12 -3 -5 0 0Z" fill="#7FD3FF" opacity=".85" transform="rotate(240)"/>
    <circle r="3.5" fill="#E8EEF5"/>
  </g>
  <path d="M150 326 q8 -8 16 0 t16 0 t16 0 t16 0" fill="none" stroke="#2D4A66" stroke-width="2"/>
  <text x="182" y="248" text-anchor="middle" font-size="12" fill="#8FA3B8">Precooler</text>
  <text id="tIn" x="182" y="346" text-anchor="middle" font-size="14" font-weight="600" fill="#7FD3FF"></text>
  <text id="qcTxt" x="182" y="400" text-anchor="middle" font-size="11.5" fill="#8FA3B8"></text>
</g>

<!-- control valve: bowtie body + moving stem and actuator -->
<g>
  <polygon id="vb1" points="252,298 252,322 268,310" fill="#2B6CFF" stroke="#E8EEF5" stroke-width="1.2"/>
  <polygon id="vb2" points="284,298 284,322 268,310" fill="#2B6CFF" stroke="#E8EEF5" stroke-width="1.2"/>
  <g id="act">
    <line x1="268" y1="310" x2="268" y2="262" stroke="#E8EEF5" stroke-width="2"/>
    <path d="M250 262 A18 14 0 0 1 286 262 Z" fill="#22344A" stroke="#E8EEF5" stroke-width="1.2"/>
    <rect x="262" y="270" width="12" height="4" rx="1" fill="#FF8A3D"/>
  </g>
  <text x="268" y="352" text-anchor="middle" font-size="12" fill="#8FA3B8">Control valve</text>
  <text id="vTxt" x="268" y="368" text-anchor="middle" font-size="12.5" font-weight="600" fill="#E8EEF5"></text>
  <text id="trimTxt" x="268" y="400" text-anchor="middle" font-size="11" fill="#8FA3B8"></text>
</g>

<!-- flow transmitter -->
<g>
  <rect x="304" y="301" width="26" height="18" rx="4" fill="#1C2A3A" stroke="#4C6580"/>
  <circle cx="317" cy="276" r="11" fill="#121C28" stroke="#E8EEF5" stroke-width="1.2"/><text x="317" y="280" text-anchor="middle" font-size="9.5" fill="#E8EEF5">FT</text>
  <line x1="317" y1="287" x2="317" y2="301" stroke="#E8EEF5" stroke-width="1"/>
  <text id="ftTxt" x="317" y="254" text-anchor="middle" font-size="12" font-weight="600" fill="#7FD3FF"></text>
</g>

<!-- controller bubble -->
<g><circle cx="500" cy="100" r="13" fill="#121C28" stroke="#E8EEF5" stroke-width="1.2"/><text x="500" y="104" text-anchor="middle" font-size="9.5" fill="#E8EEF5">TC</text>
<text id="ctlTxt" x="500" y="80" text-anchor="middle" font-size="11.5" fill="#8FA3B8"></text></g>

<!-- dispenser -->
<g>
  <rect x="392" y="150" width="60" height="230" rx="10" fill="url(#kiosk)" stroke="#40566F"/>
  <rect x="399" y="162" width="46" height="46" rx="5" fill="#0A131D" stroke="#26364A"/>
  <text id="dispKg" x="422" y="180" text-anchor="middle" font-size="12.5" font-weight="700" fill="#7FD3FF"></text>
  <text id="dispP" x="422" y="195" text-anchor="middle" font-size="10" fill="#8FA3B8"></text>
  <rect x="410" y="250" width="24" height="44" rx="5" fill="#0E1824" stroke="#2D3E52"/>
  <circle id="valveLed" cx="422" cy="226" r="5" fill="#5BD6A0"/>
  <text x="422" y="140" text-anchor="middle" font-size="12" fill="#8FA3B8">Dispenser</text>
</g>

<!-- hose: base, animated dash, particles -->
<path id="hoseBase" d="M444 232 C 560 160, 790 160, 860 258" stroke="#253547" stroke-width="10" fill="none" stroke-linecap="round"/>
<path id="hose" d="M444 232 C 560 160, 790 160, 860 258" stroke="#7FD3FF" stroke-width="3" fill="none" stroke-linecap="round" stroke-dasharray="2 10" opacity=".55"/>

<!-- car (local coordinates shifted) -->
<g transform="translate(170 44)">
  <path d="M338 300 C 340 262, 360 246, 410 240 L 482 206 C 520 188, 600 186, 650 206 L 712 232 C 752 240, 790 250, 800 274 L 806 300 Z" fill="url(#body)" stroke="#4A6584" stroke-width="2"/>
  <path d="M496 212 C 525 198, 590 197, 630 210 L 650 232 L 482 236 Z" fill="#0C1620" stroke="#2D3E52"/>
  <path d="M352 286 H 792" stroke="#2D3E52" stroke-width="1"/>
  <path d="M690 214 L 642 248 L 592 272" fill="none" stroke="#5B7590" stroke-width="2"/>
  <circle cx="420" cy="306" r="25" fill="#0B1218" stroke="#4A6584" stroke-width="3"/><circle cx="420" cy="306" r="10" fill="#2D3E52"/>
  <circle cx="718" cy="306" r="25" fill="#0B1218" stroke="#4A6584" stroke-width="3"/><circle cx="718" cy="306" r="10" fill="#2D3E52"/>
  <g id="spoke1" transform="translate(420 306)"><line x1="-9" y1="0" x2="9" y2="0" stroke="#4A6584" stroke-width="2"/><line x1="0" y1="-9" x2="0" y2="9" stroke="#4A6584" stroke-width="2"/></g>
  <g id="spoke2" transform="translate(718 306)"><line x1="-9" y1="0" x2="9" y2="0" stroke="#4A6584" stroke-width="2"/><line x1="0" y1="-9" x2="0" y2="9" stroke="#4A6584" stroke-width="2"/></g>
  <circle cx="690" cy="214" r="6" fill="#0B1218" stroke="#7FD3FF" stroke-width="2"/>
</g>
<text id="carName" x="740" y="414" text-anchor="middle" font-size="12" fill="#8FA3B8"></text>

<!-- tanks: gas (gradient), molecules, jet, liner -->
<g>
  <rect id="tank1" x="522" y="296" width="238" height="40" rx="20" fill="url(#gasg)"/>
  <g clip-path="url(#tankClip)"><g id="jet"></g><g id="mol"></g></g>
  <rect id="tLiner" x="520" y="294" width="242" height="44" rx="22" fill="none" stroke="#8FA3B8" stroke-width="3"/>
  <circle id="tank2" cx="798" cy="316" r="17" fill="#2B6CFF"/><circle id="tank2L" cx="798" cy="316" r="19" fill="none" stroke="#8FA3B8" stroke-width="3"/>
  <circle id="tank3" cx="842" cy="320" r="14" fill="#2B6CFF"/><circle id="tank3L" cx="842" cy="320" r="16" fill="none" stroke="#8FA3B8" stroke-width="3"/>
  <text id="tankT" x="626" y="321" text-anchor="middle" font-size="16" font-weight="700" fill="#fff" style="paint-order:stroke" stroke="rgba(0,0,0,.45)" stroke-width="3"></text>
  <g id="heat"></g>
  <!-- pressure relief valve -->
  <g id="prvG" transform="translate(548 340) rotate(180)">
    <rect x="-5" y="-12" width="10" height="12" rx="2" fill="#22344A" stroke="#E8EEF5" stroke-width="1"/>
    <path id="prvSpring" d="M0 -12 l-4 -3 l8 -3 l-8 -3 l8 -3 l-4 -2" fill="none" stroke="#E8EEF5" stroke-width="1"/>
    <rect id="prvDisc" x="-6" y="-30" width="12" height="3" rx="1" fill="#FF8A3D"/>
  </g>
  <g id="prvPlume"></g>
  <g id="leakG"></g>
</g>

<!-- P&ID instrument bubbles on the tank -->
<g><line x1="590" y1="279" x2="590" y2="294" stroke="#E8EEF5" stroke-width="1"/><circle cx="590" cy="268" r="11" fill="#121C28" stroke="#E8EEF5" stroke-width="1.2"/><text x="590" y="272" text-anchor="middle" font-size="9.5" fill="#E8EEF5">PT</text>
<text id="ptTxt" x="576" y="272" text-anchor="end" font-size="12.5" font-weight="600" fill="#7FD3FF"></text></g>
<g><line x1="640" y1="279" x2="640" y2="294" stroke="#E8EEF5" stroke-width="1"/><circle cx="640" cy="268" r="11" fill="#121C28" stroke="#E8EEF5" stroke-width="1.2"/><text x="640" y="272" text-anchor="middle" font-size="9.5" fill="#E8EEF5">TT</text>
<text id="ttTxt" x="655" y="272" font-size="12.5" font-weight="600" fill="#FF8A3D"></text></g>

<!-- vehicle data link -->
<g id="irG" transform="translate(880 236)">
  <path d="M0 0 a8 8 0 0 1 0 -12" fill="none" stroke="#5BD6A0" stroke-width="1.6" class="ir"/>
  <path d="M5 2 a14 14 0 0 1 0 -18" fill="none" stroke="#5BD6A0" stroke-width="1.6" class="ir"/>
  <text id="irTxt" x="14" y="-2" font-size="11" fill="#5BD6A0">data link</text>
</g>

<!-- flow particles on the main path -->
<path id="flowPath" d="" fill="none" stroke="none"/>
<g id="hotG"></g>
<g id="parts" filter="url(#glow)"></g>

<!-- colour scale -->
<g transform="translate(724 46)">
  <text x="0" y="-8" font-size="11.5" fill="#8FA3B8">Gas temperature</text>
  <rect id="scale" x="0" y="0" width="250" height="9" rx="4.5"/>
  <text x="0" y="24" font-size="11" fill="#8FA3B8">−40 °C</text><text x="125" y="24" text-anchor="middle" font-size="11" fill="#8FA3B8">30 °C</text><text x="250" y="24" text-anchor="end" font-size="11" fill="#8FA3B8">100 °C</text>
  <line id="limMark" y1="-3" y2="12" stroke="#FF4D5E" stroke-width="2"/>
  <polygon id="nowMark" points="0,0 -6,-9 6,-9" fill="#fff"/>
</g>
</svg>
</div>

<div class="card inst">
  <div class="col"><div id="status" class="status s0"><span class="dot"></span><span id="statusTxt">Normal operation</span></div><div class="meta" id="meta"></div></div>
  <div class="gauges">
    <svg viewBox="0 0 130 104" aria-label="Pressure gauge">
      <path id="gArc" fill="none" stroke="#26364A" stroke-width="9" stroke-linecap="round"/>
      <path id="gRed" fill="none" stroke="#FF4D5E" stroke-width="9"/>
      <path id="gVal" fill="none" stroke="#7FD3FF" stroke-width="9" stroke-linecap="round"/>
      <line id="gNeedle" stroke="#E8EEF5" stroke-width="2.4" stroke-linecap="round"/><circle cx="65" cy="58" r="4" fill="#E8EEF5"/>
      <text id="gNum" x="65" y="88" text-anchor="middle" font-family="Barlow Condensed, IBM Plex Sans, sans-serif" font-weight="700" font-size="19" fill="#E8EEF5"></text>
      <text x="65" y="12" text-anchor="middle" font-size="9.5" fill="#8FA3B8">pressure, MPa</text>
    </svg>
    <svg viewBox="0 0 130 104" aria-label="Fuel gauge">
      <path id="fArc" fill="none" stroke="#26364A" stroke-width="9" stroke-linecap="round"/>
      <path id="fVal" fill="none" stroke="#5BD6A0" stroke-width="9" stroke-linecap="round"/>
      <line id="fNeedle" stroke="#E8EEF5" stroke-width="2.4" stroke-linecap="round"/><circle cx="65" cy="58" r="4" fill="#E8EEF5"/>
      <text x="30" y="101" text-anchor="middle" font-size="11" font-weight="700" fill="#8FA3B8">E</text><text x="100" y="101" text-anchor="middle" font-size="11" font-weight="700" fill="#8FA3B8">F</text>
      <text id="fNum" x="65" y="88" text-anchor="middle" font-family="Barlow Condensed, IBM Plex Sans, sans-serif" font-weight="700" font-size="19" fill="#E8EEF5"></text>
      <text x="65" y="12" text-anchor="middle" font-size="9.5" fill="#8FA3B8">fuel gauge (SOC)</text>
    </svg>
  </div>
  <div class="readout">
    <div class="ro"><div class="k">Gas, mixed mean</div><div><span class="v" id="rT"></span><span class="u">°C</span></div></div>
    <div class="ro"><div class="k">Hottest spot</div><div><span class="v" id="rH"></span><span class="u">°C</span></div></div>
    <div class="ro"><div class="k">Flow rate</div><div><span class="v" id="rM"></span><span class="u">g/s</span></div></div>
    <div class="ro"><div class="k">H₂ on board</div><div><span class="v" id="rKg"></span><span class="u">kg</span></div></div>
    <div class="ro"><div class="k">Liner / carbon shell</div><div><span class="v" id="rW"></span><span class="u">°C</span></div></div>
    <div class="ro"><div class="k">Compressibility Z</div><div><span class="v" id="rZ"></span><span class="u">vs. 1 ideal</span></div></div>
  </div>
</div>

<div class="card ctrl">
  <button id="play">Pause</button>
  <button class="ghost" id="restart">Restart</button>
  <input id="scrub" type="range" min="0" step="0.01" value="0" aria-label="Playback position">
  <label class="tag" for="speed">Speed</label>
  <select id="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select>
  <span class="clock" id="clock"></span>
</div>

<div class="seg" role="tablist"><button class="on" data-p="eqs" role="tab">Live equations</button><button data-p="trend" role="tab">Time history and operating map</button></div>
<div class="card eqs panel" id="p-eqs">
  <h4>The solver's balances, with this instant's numbers plugged in</h4>
  <div class="eqgrid">
    <div class="eq"><div class="nm">Mass balance</div><div class="f"><i>dm</i>/<i>dt</i> = <i>ṁ</i><sub>in</sub> − <i>ṁ</i><sub>out</sub></div><div class="n" id="e1"></div><div class="r" id="e1r"></div></div>
    <div class="eq"><div class="nm">Energy balance (gas)</div><div class="f"><i>m</i> <i>du</i>/<i>dt</i> = <i>ṁ</i><sub>in</sub>(<i>h</i><sub>in</sub>−<i>u</i>) − <i>ṁ</i><sub>out</sub>(<i>h</i>−<i>u</i>) − <i>Q̇</i></div><div class="n" id="e2"></div><div class="r" id="e2r"></div></div>
    <div class="eq"><div class="nm">Real-gas state</div><div class="f"><i>P</i> = <i>Z ρ R T</i></div><div class="n" id="e3"></div><div class="r" id="e3r"></div></div>
    <div class="eq"><div class="nm">Valve flow</div><div class="f"><i>ṁ</i> = <i>C<sub>d</sub>A</i> √(<i>ρ</i><sub>up</sub><i>P</i><sub>up</sub>) <i>ψ</i>(<i>r</i>)</div><div class="n" id="e4"></div><div class="r" id="e4r"></div></div>
    <div class="eq"><div class="nm">Heat to the wall</div><div class="f"><i>Q̇</i> = <i>h<sub>i</sub> A<sub>i</sub></i> (<i>T</i> − <i>T<sub>liner</sub></i>)</div><div class="n" id="e5"></div><div class="r" id="e5r"></div></div>
  </div>
</div>

<div class="card trend panel" id="p-trend" hidden>
  <div><p class="cap">Time history (one quantity per strip, shared time axis)</p><canvas id="trend" height="200"></canvas></div>
  <div><p class="cap">Operating map: pressure vs. temperature</p><canvas id="map" height="200"></canvas></div>
</div>
</div>
<script>
const D = __DATA__;
const N = D.t.length, $ = id => document.getElementById(id), NS='http://www.w3.org/2000/svg';
const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const fill = D.mode==='fill';
const STOPS=[[-40,[43,108,255]],[-10,[127,211,255]],[25,[64,201,170]],[55,[255,196,77]],[80,[255,138,61]],[100,[255,77,94]]];
const rgb=c=>`rgb(${c.map(x=>Math.round(x)).join(',')})`;
function tc(T){ if(T<=STOPS[0][0]) return STOPS[0][1];
  for(let i=1;i<STOPS.length;i++){ if(T<=STOPS[i][0]){ const [a,ca]=STOPS[i-1],[b,cb]=STOPS[i], f=(T-a)/(b-a); return ca.map((c,j)=>c+(cb[j]-c)*f);} }
  return STOPS[STOPS.length-1][1]; }
const tcol=T=>rgb(tc(T));
const el=(tag,attrs,parent)=>{const e=document.createElementNS(NS,tag); for(const k in attrs) e.setAttribute(k,attrs[k]); if(parent) parent.appendChild(e); return e;};
const lerp=(a,b,f)=>a+(b-a)*f;
// value of a series at fractional index
function V(arr,f){const i=Math.min(Math.floor(f),N-1), j=Math.min(i+1,N-1), fr=f-i; return lerp(arr[i],arr[j],fr);}
const maxOf=a=>Math.max(...a.map(Math.abs),1e-9);
const MI=maxOf(D.mi), MO=maxOf(D.mo), QM=maxOf(D.Q), QC=maxOf(D.qc);

// ---------- static setup ----------
(function(){const g=el('linearGradient',{id:'tg'},$('svg').querySelector('defs'));
  STOPS.forEach(([T,c])=>el('stop',{offset:(T+40)/140,'stop-color':rgb(c)},g)); $('scale').setAttribute('fill','url(#tg)');
  const x=(D.Tmax+40)/140*250; $('limMark').setAttribute('x1',x); $('limMark').setAttribute('x2',x);})();
$('title').textContent = fill ? `Refueling the ${D.vehicle}` : `Defueling the ${D.vehicle}`;
$('subtitle').textContent = `${D.control}, ${D.valve.toLowerCase()} valve, ${D.inletName.toLowerCase()}, ${D.eos}`;
$('carName').textContent = `${D.vehicle}: ${D.V} L in three Type IV tanks`;
$('trimTxt').textContent = D.valve;
$('meta').innerHTML = `Outcome: <b>${D.stop}</b> at <b>${D.tEnd.toFixed(0)} s</b><br>Limits ${D.Tmin} to ${D.Tmax} °C and ${D.Pmax} MPa. Ambient ${D.Tamb} °C.`+(D.prvOn?`<br>Relief valve set at <b>${D.prvSet} MPa</b>.`:'');
if(!D.prvOn){ $('prvG').setAttribute('opacity',.25); }
if(!fill){ $('bankG').setAttribute('opacity',.3); $('pcG').setAttribute('opacity',.3);
  document.querySelectorAll('.ro .k')[1].textContent='Coldest spot'; }
const FILL_PATH='M106 310 H404 V232 H444 C 560 160, 790 160, 860 258 L 812 292 L 760 316';
const DEF_PATH='M760 316 L 812 292 L 860 258 C 790 160, 560 160, 444 232 H404 V310 H357 V72';
$('flowPath').setAttribute('d', fill?FILL_PATH:DEF_PATH);
const FP=$('flowPath'), FL=FP.getTotalLength();

// gauges
function arcPath(cx,cy,r,a0,a1){const p=a=>[cx+r*Math.cos(a),cy+r*Math.sin(a)];const [x0,y0]=p(a0),[x1,y1]=p(a1);
  return `M${x0} ${y0} A${r} ${r} 0 ${a1-a0>Math.PI?1:0} 1 ${x1} ${y1}`}
const A0=Math.PI*0.75, A1=Math.PI*2.25, GC=[65,58,40], gang=(v,max)=>A0+(A1-A0)*Math.min(Math.max(v/max,0),1);
$('gArc').setAttribute('d',arcPath(GC[0],GC[1],GC[2],A0,A1)); $('gRed').setAttribute('d',arcPath(GC[0],GC[1],GC[2],gang(D.Pmax,100),A1));
$('fArc').setAttribute('d',arcPath(GC[0],GC[1],GC[2],A0,A1));
function needle(id,a){$(id).setAttribute('x1',GC[0]);$(id).setAttribute('y1',GC[1]);$(id).setAttribute('x2',GC[0]+30*Math.cos(a));$(id).setAttribute('y2',GC[1]+30*Math.sin(a));}

// particles
const NP=34, parts=[]; for(let i=0;i<NP;i++){parts.push({s:i/NP, el:el('circle',{r:2.4,fill:'#BFE9FF'},$('parts'))});}
const MOL=60, mols=[]; for(let i=0;i<MOL;i++){mols.push({el:el('circle',{r:2.1,fill:'rgba(255,255,255,.85)'},$('mol')),x:526+Math.random()*230,y:300+Math.random()*32,vx:Math.random()-.5,vy:Math.random()-.5});}
const PL=[]; for(let i=0;i<26;i++){PL.push({el:el('circle',{r:3,fill:'#C9D5E2'},$('plume')),age:Math.random(),x:0});}
const PP=[]; for(let i=0;i<16;i++){PP.push({el:el('circle',{r:2.5,fill:'#FFB27A'},$('prvPlume')),age:Math.random()});}
const LK=[]; for(let i=0;i<10;i++){LK.push({el:el('circle',{r:1.5,fill:'none',stroke:'#FFD27A','stroke-width':1},$('leakG')),age:Math.random(),a:Math.random()*Math.PI*2});}
const HT=[]; for(let i=0;i<8;i++){const x=540+i*28; HT.push({el:el('path',{d:`M${x} 0 q4 -5 0 -10 t0 -10`,fill:'none',stroke:'#FF8A3D','stroke-width':1.5,'stroke-linecap':'round'},$('heat')),x,ph:Math.random()});}
// jet geometry by inlet type
const JET=[]; function buildJet(){ const g=$('jet'); g.innerHTML=''; const base=el('g',{transform:'translate(758 316)'},g);
  const cones={axial:[[0,1,7]],narrow:[[0,1.3,4]],tilted:[[12,1,7]],multi:[[-26,.45,4],[-9,.5,4],[9,.5,4],[26,.45,4]],diffuser:[]}[D.inlet];
  cones.forEach(([ang,ls,w])=>{const c=el('polygon',{fill:'url(#jetg)',transform:`rotate(${ang})`},base); JET.push({el:c,ls,w,ang});});
  if(D.inlet==='diffuser'){const e=el('ellipse',{cx:-12,cy:0,rx:16,ry:13,fill:'url(#jetg)'},base); JET.push({el:e,diff:true});}
  JET.jp=[]; for(let i=0;i<14;i++){const c=el('circle',{r:1.6,fill:'#E8F7FF'},base); JET.jp.push({el:c,age:Math.random(),k:i%Math.max(cones.length,1),off:(Math.random()-.5)});}
} buildJet();

// ---------- canvases ----------
function setupCanvas(cv){const dpr=window.devicePixelRatio||1, w=cv.clientWidth, h=+cv.getAttribute('height'); cv.width=w*dpr; cv.height=h*dpr; cv.style.height=h+'px';
  const g=cv.getContext('2d'); g.setTransform(dpr,0,0,dpr,0,0); return {g,w,h}}
let T1,T2;
function drawTrend(f){ if(!T1) T1=setupCanvas($('trend')); const {g,w,h}=T1; g.clearRect(0,0,w,h);
  const L=40,R=100,B=20,gap=8, tmax=D.t[N-1]||1, X=t=>L+(w-L-R)*t/tmax, rowH=(h-B-2*gap)/3, k=Math.floor(f), tnow=V(D.t,f);
  const rows=[
    {arr:D.P,col:'#7FD3FF',name:'Pressure',unit:'MPa',lo:0,hi:Math.max(D.Pmax,...D.P)*1.05,lim:[D.Pmax]},
    {arr:D.T,col:'#FF8A3D',name:'Gas temp',unit:'°C',lo:Math.min(D.Tmin,...D.T)-5,hi:Math.max(D.Tmax,...D.Thot)+5,lim:[D.Tmax,D.Tmin],extra:D.Thot},
    {arr:D.soc,col:'#5BD6A0',name:'Charge (SOC)',unit:'%',lo:0,hi:105,lim:[]}];
  g.font='11px IBM Plex Sans, sans-serif';
  rows.forEach((r,j)=>{const y0=j*(rowH+gap), Y=v=>y0+rowH*(1-(Math.min(Math.max(v,r.lo),r.hi)-r.lo)/(r.hi-r.lo));
    g.fillStyle='#111B26'; g.fillRect(L,y0,w-L-R,rowH);
    g.fillStyle='#8FA3B8'; g.textAlign='right'; g.fillText(r.hi.toFixed(0),L-6,y0+10); g.fillText(r.lo.toFixed(0),L-6,y0+rowH);
    r.lim.forEach(l=>{g.strokeStyle='#FF4D5E'; g.setLineDash([4,4]); g.lineWidth=1; g.beginPath(); g.moveTo(L,Y(l)); g.lineTo(w-R,Y(l)); g.stroke(); g.setLineDash([]);});
    D.faults.forEach(ft=>{g.strokeStyle='#FF8A3D'; g.setLineDash([2,3]); g.beginPath(); g.moveTo(X(ft.t),y0); g.lineTo(X(ft.t),y0+rowH); g.stroke(); g.setLineDash([])});
    const line=(arr,col,lw,dash)=>{g.strokeStyle=col; g.lineWidth=lw; g.setLineDash(dash||[]); g.beginPath();
      for(let i=0;i<=k;i++){const x=X(D.t[i]),y=Y(arr[i]); i?g.lineTo(x,y):g.moveTo(x,y)} g.lineTo(X(tnow),Y(V(arr,f))); g.stroke(); g.setLineDash([]);};
    if(r.extra && D.inlet!=='axial' && Math.max(...r.extra.map((v,i)=>v-r.arr[i]))>0.3) line(r.extra,'#FF4D5E',1.4,[3,3]);
    line(r.arr,r.col,2);
    g.fillStyle=r.col; g.beginPath(); g.arc(X(tnow),Y(V(r.arr,f)),3.5,0,7); g.fill();
    g.textAlign='left'; g.fillRect(w-R+8,y0+4,8,3); g.fillStyle='#8FA3B8'; g.fillText(r.name,w-R+20,y0+9);
    g.fillStyle='#E8EEF5'; g.font='600 16px "Barlow Condensed", IBM Plex Sans, sans-serif'; g.fillText(V(r.arr,f).toFixed(1)+' '+r.unit,w-R+8,y0+29); g.font='11px IBM Plex Sans, sans-serif';});
  g.fillStyle='#8FA3B8'; g.textAlign='center'; for(let i=0;i<=5;i++){g.fillText((tmax*i/5).toFixed(0)+' s',X(tmax*i/5),h-5)}
}
function drawMap(f){ if(!T2) T2=setupCanvas($('map')); const {g,w,h}=T2; g.clearRect(0,0,w,h);
  const L=34,R=8,Tp=8,B=22, tlo=Math.min(D.Tmin-10,...D.T), thi=Math.max(D.Tmax+10,...D.Thot), pmax=Math.max(D.Pmax*1.1,...D.P);
  const X=v=>L+(w-L-R)*(v-tlo)/(thi-tlo), Y=v=>Tp+(h-Tp-B)*(1-v/pmax), k=Math.floor(f);
  const box=(t0,t1,p1,col)=>{g.fillStyle='#16212E'; g.fillRect(X(t0),Y(p1),X(t1)-X(t0),Y(0)-Y(p1)); g.fillStyle=col; g.fillRect(X(t0),Y(p1),X(t1)-X(t0),Y(0)-Y(p1))};
  g.fillStyle='rgba(255,77,94,.16)'; g.fillRect(L,Tp,w-L-R,h-Tp-B);
  box(D.Tmin,D.Tmax,D.Pmax,'rgba(255,138,61,.22)'); box(D.Tmin+5,D.Tmax-5,D.Pmax*D.wp,'rgba(91,214,160,.16)');
  g.strokeStyle='#FF4D5E'; g.lineWidth=1.5; g.strokeRect(X(D.Tmin),Y(D.Pmax),X(D.Tmax)-X(D.Tmin),Y(0)-Y(D.Pmax));
  g.fillStyle='#8FA3B8'; g.font='11px IBM Plex Sans, sans-serif'; g.textAlign='center';
  [D.Tmin,0,D.Tmax].forEach(v=>g.fillText(v+'°',X(v),h-6)); g.textAlign='right'; [0,D.Pmax].forEach(v=>g.fillText(v,L-4,Y(v)+4));
  g.strokeStyle='#E8EEF5'; g.lineWidth=2; g.beginPath(); for(let i=0;i<=k;i++){const x=X(D.T[i]),y=Y(D.P[i]); i?g.lineTo(x,y):g.moveTo(x,y)} g.lineTo(X(V(D.T,f)),Y(V(D.P,f))); g.stroke();
  const c=['#5BD6A0','#FF8A3D','#FF4D5E'][D.lvl[Math.round(f)]]; g.fillStyle=c; g.beginPath(); g.arc(X(V(D.T,f)),Y(V(D.P,f)),6,0,7); g.fill(); g.strokeStyle='#0F1722'; g.lineWidth=1.5; g.stroke();
}
// ---------- per-frame state ----------
const FLAB={precooler_failure:'Precooler failure',supply_drop:'Supply pressure drop',valve_stuck_open:'Control valve failed open',valve_closure:'Emergency stop',sensor_bias:'Temperature sensor drifting',leak:'Leak at the tank fitting',filter_clog:'Inlet filter clogged',comm_loss:'Vehicle data link lost'};
let F=0, playing=!reduce, last=0, spin=0, wheel=0, dash=0;
$('scrub').max=N-1;
const fmt=(v,d=1)=>v.toFixed(d);
function render(f){ F=f; $('scrub').value=f;
  const t=V(D.t,f), T=V(D.T,f), Th=V(D.Thot,f), P=V(D.P,f), Tin=V(D.Tin,f), mi=V(D.mi,f), mo=V(D.mo,f), soc=V(D.soc,f), Tw=V(D.Tw,f), lv=D.lvl[Math.round(f)];
  const act=D.faults.filter(x=>x.t<=t).map(x=>x.label), comm=act.includes('comm_loss');
  // gas gradient: far end = hottest spot, middle = mean, inlet end pulled toward the jet temperature
  const jetS=fill?Math.min(mi/Math.max(MI,1e-6),1):0;
  $('g0').setAttribute('stop-color',tcol(Th)); $('g1').setAttribute('stop-color',tcol(T)); $('g2').setAttribute('stop-color',tcol(lerp(T,Tin,0.35*jetS)));
  ['tank2','tank3'].forEach(id=>$(id).setAttribute('fill',tcol(T)));
  const wc=tcol(Tw); ['tLiner','tank2L','tank3L'].forEach(id=>$(id).setAttribute('stroke',wc));
  $('tankT').textContent=`${fmt(T)} °C`;
  $('nowMark').setAttribute('transform',`translate(${Math.min(Math.max((T+40)/140,0),1)*250} 0)`);
  // storage + precooler + valve
  $('bankLvl').setAttribute('y',370-186*Math.min(V(D.Ps,f)/100,1)); $('pSup').textContent=`${fmt(V(D.Ps,f),0)} MPa`;
  $('tIn').textContent=`${fmt(Tin,0)} °C`; $('tIn').setAttribute('fill',tcol(Tin)); $('pcBox').setAttribute('stroke',tcol(Tin));
  $('qcTxt').textContent = fill?`chiller ${fmt(V(D.qc,f),1)} kW`:'';
  const op=V(D.op,f)/100; $('act').setAttribute('transform',`translate(0 ${-12*op})`);
  const vcol=rgb(tc(-40).map((c,j)=>lerp(30,c,0.25+0.75*op))); $('vb1').setAttribute('fill',vcol); $('vb2').setAttribute('fill',vcol);
  $('vTxt').textContent=`${fmt(op*100,0)}% open`;
  $('ftTxt').textContent=`${fmt(fill?mi:mo)} g/s`;
  $('ctlTxt').textContent = comm ? 'no tank data: fallback ramp' : D.control;
  $('ctlTxt').setAttribute('fill', comm ? '#FF4D5E' : '#8FA3B8');
  ['sig','sig2'].forEach(id=>$(id).setAttribute('stroke', comm?'#FF4D5E':'#5B7590'));
  $('irG').querySelectorAll('.ir').forEach(p=>p.setAttribute('stroke',comm?'#FF4D5E':'#5BD6A0'));
  $('irTxt').textContent = comm?'data link lost':'data link'; $('irTxt').setAttribute('fill',comm?'#FF4D5E':'#5BD6A0');
  $('dispKg').textContent=`${fmt(Math.abs(V(D.m,f)-D.m[0]),2)} kg`; $('dispP').textContent=`${fmt(P)} MPa`;
  const on=(mi+mo)>0.05; $('valveLed').setAttribute('fill',on?'#5BD6A0':'#FF4D5E');
  $('hose').setAttribute('stroke',fill?tcol(Tin):tcol(T)); $('hose').setAttribute('opacity',on?.6:.15);
  $('ptTxt').textContent=`${fmt(P)} MPa`; $('ttTxt').textContent=`${fmt(V(D.Tmeas,f))} °C`+(act.includes('sensor_bias')?' (reads low)':'');
  // instruments
  $('gVal').setAttribute('d',arcPath(GC[0],GC[1],GC[2],A0,gang(P,100)+1e-4)); needle('gNeedle',gang(P,100)); $('gNum').textContent=fmt(P);
  $('gVal').setAttribute('stroke',P>=D.Pmax?'#FF4D5E':(P>=D.wp*D.Pmax?'#FF8A3D':'#7FD3FF'));
  $('fVal').setAttribute('d',arcPath(GC[0],GC[1],GC[2],A0,gang(soc,100)+1e-4)); needle('fNeedle',gang(soc,100)); $('fNum').textContent=`${fmt(soc,0)}%`;
  $('rT').textContent=fmt(T); $('rH').textContent=fmt(Th); $('rH').style.color = Th>=D.Tmax-1e-6?'#FF4D5E':(Th>=D.Tmax-5?'#FF8A3D':'');
  $('rM').textContent=fmt(mi+mo); $('rKg').textContent=fmt(V(D.m,f),2); $('rW').textContent=`${fmt(Tw)} / ${fmt(V(D.Ts,f))}`; $('rZ').textContent=fmt(V(D.Z,f),3);
  $('status').className='status s'+lv;
  $('statusTxt').textContent = lv==2?'Limit reached: safety trip':lv==1?'Approaching a limit':(t>D.tEnd+0.5?'Valve shut: tank settling':(on?'Normal operation':'Idle'));
  const names=act.map(a=>FLAB[a]||a);
  const fb=$('fault'); if(names.length){fb.hidden=false; fb.textContent=`Fault: ${names.join(', ')}`;} else fb.hidden=true;
  // equations
  const Ein=V(D.Ein,f), Eout=V(D.Eout,f), Q=V(D.Q,f), m=V(D.m,f), net=Ein-Eout-Q, Z=V(D.Z,f), rho=V(D.rho,f), r=V(D.ratio,f), hi=V(D.hi,f);
  const lk=V(D.leak,f), outAll=mo+lk;
  $('e1').innerHTML=`= ${fmt(mi)} − ${fmt(outAll)} = <b>${fmt(mi-outAll)}</b> g/s`;
  $('e1r').innerHTML = lk>0.01?`includes a <b>${fmt(lk,2)} g/s</b> leak`:`tank holds <b>${fmt(m,3)} kg</b>`;
  $('e2').innerHTML=`= ${fmt(Ein)} − ${fmt(Eout)} − ${fmt(Q)} = <b>${fmt(net)}</b> kW`;
  $('e2r').innerHTML=`so the gas ${net>=0?'warms':'cools'} at about <b>${fmt(Math.abs(net*1000/(m*10200)),2)} K/s</b>`;
  $('e3').innerHTML=`${fmt(P)} MPa = ${fmt(Z,3)} × ${fmt(rho)} × 4124 × ${fmt(T+273.15,0)} K`;
  $('e3r').innerHTML=`ideal gas would say <b>${fmt(P/Z)}</b> MPa (Z = ${fmt(Z,2)})`;
  $('e4').innerHTML=`<i>r</i> = <i>P</i><sub>down</sub>/<i>P</i><sub>up</sub> = ${fmt(r,3)}`;
  $('e4r').innerHTML = (mi+mo)<0.01?'no flow':(r<D.rcrit?`<b>choked</b>: r below ${D.rcrit}, flow set by upstream state only`:`<b>subsonic</b>: r above ${D.rcrit}, back pressure matters`);
  $('e5').innerHTML=`= ${fmt(hi,0)} × ${D.Ai} × (${fmt(T)} − ${fmt(Tw)}) = <b>${fmt(Q)}</b> kW`;
  $('e5r').innerHTML=`jet mixing sets h<sub>i</sub>; the inlet type changes it`;
  $('clock').textContent=`${fmt(t)} s`;
  if(!$('p-trend').hidden){ drawTrend(f); drawMap(f); }
}
function animate(dt){ const f=F, mi=V(D.mi,f), mo=V(D.mo,f), T=V(D.T,f), soc=V(D.soc,f), rate=(fill?mi/MI:mo/MO)||0, mot=reduce?0:1;
  // fan speed follows chiller duty; wheels idle; hose dash
  spin+= (fill?V(D.qc,f)/QC:0)*dt*0.9*mot; $('fan').setAttribute('transform',`translate(182 290) rotate(${spin})`);
  dash-= rate*dt*0.08*mot; $('hose').setAttribute('stroke-dashoffset',dash);
  // flow particles along the process path
  parts.forEach((p,i)=>{ p.s=(p.s+rate*dt*0.00022*mot)%1; const pt=FP.getPointAtLength(p.s*FL); p.el.setAttribute('cx',pt.x); p.el.setAttribute('cy',pt.y);
    p.el.setAttribute('opacity', rate>0.01?0.9:0); p.el.setAttribute('fill', fill?(p.s<0.17?'#C9D5E2':'#BFE9FF'):'#FFD9B8'); });
  // molecules: count ~ SOC, speed ~ sqrt(T)
  const n=Math.max(4,Math.round(MOL*Math.min(soc,100)/100)), sp=Math.sqrt(Math.max(T+273.15,50))/17*mot;
  mols.forEach((m,j)=>{ m.el.style.display=j<n?'':'none'; if(j>=n) return; m.vx+=(Math.random()-.5)*.6; m.vy+=(Math.random()-.5)*.6; const s=Math.hypot(m.vx,m.vy)||1;
    m.vx=m.vx/s*sp; m.vy=m.vy/s*sp; m.x+=m.vx*dt*0.06; m.y+=m.vy*dt*0.06;
    if(m.x<526||m.x>756){m.vx*=-1;m.x=Math.min(Math.max(m.x,526),756)} if(m.y<300||m.y>332){m.vy*=-1;m.y=Math.min(Math.max(m.y,300),332)}
    m.el.setAttribute('cx',m.x); m.el.setAttribute('cy',m.y);});
  // inlet jet
  const js=fill?Math.min(mi/MI,1):0, Tin=V(D.Tin,f);
  $('j0').setAttribute('stop-color',tcol(Tin)); $('j1').setAttribute('stop-color',tcol(Tin));
  JET.forEach(c=>{ if(c.diff){c.el.setAttribute('rx',6+18*js); c.el.setAttribute('ry',4+12*js); c.el.setAttribute('cx',-4-12*js); c.el.setAttribute('opacity',js>0.01?.85:0); return;}
    const L=(30+150*js)*c.ls; c.el.setAttribute('points',`0,0 ${-L},${-c.w*(0.5+js)} ${-L},${c.w*(0.5+js)}`); c.el.setAttribute('opacity',js>0.01?.9:0);});
  (JET.jp||[]).forEach(q=>{ q.age=(q.age+dt*0.0012*(0.3+js)*mot)%1; const cone=JET[q.k]||{ang:0,ls:.3,w:8};
    const L=(30+150*js)*(cone.ls||0.3), a=(cone.ang||0)*Math.PI/180, d=q.age*L, x=-d*Math.cos(a)+0, y=-d*Math.sin(a)+q.off*(cone.w||8)*q.age*2;
    q.el.setAttribute('cx',x); q.el.setAttribute('cy',y); q.el.setAttribute('opacity',js>0.01?(1-q.age)*0.95:0);});
  // heat shimmer off the tank wall
  const qs=Math.max(V(D.Q,f),0)/QM;
  HT.forEach(h=>{h.ph=(h.ph+dt*0.0009*mot)%1; const up=h.ph*16; h.el.setAttribute('transform',`translate(0 ${292-up})`); h.el.setAttribute('opacity',qs*(1-h.ph)*0.9);});
  // vent stack plume (defuel)
  const vs=fill?0:Math.min(mo/MO,1);
  PL.forEach(p=>{p.age+=dt*0.0008*(0.4+vs)*mot; if(p.age>1){p.age=0; p.x=(Math.random()-.5)*6;} const a=p.age;
    p.el.setAttribute('cx',357+p.x+a*40*Math.sin(a*3)); p.el.setAttribute('cy',66-a*46); p.el.setAttribute('r',3+a*12); p.el.setAttribute('opacity',vs*(1-a)*0.6);});
  // relief valve lift + plume
  const pl=V(D.prv,f); $('prvDisc').setAttribute('y',-30-8*pl); $('prvDisc').setAttribute('fill',pl>0.01?'#FF4D5E':'#FF8A3D');
  PP.forEach(p=>{p.age+=dt*0.0015*mot; if(p.age>1)p.age=0; const a=p.age; p.el.setAttribute('cx',548+(Math.random()-.5)*2-a*26); p.el.setAttribute('cy',372+a*4); p.el.setAttribute('r',2+a*6); p.el.setAttribute('opacity',(pl>0.01?1:0)*(1-a)*0.7);});
  // leak puffs at the inlet fitting
  const lk=V(D.leak,f), ls=lk>0.001?Math.min(0.4+lk/2,1):0;
  LK.forEach(p=>{p.age+=dt*0.0025*mot; if(p.age>1){p.age=0;p.a=-Math.PI/2+(Math.random()-.5)*1.6;} const a=p.age;
    p.el.setAttribute('cx',764+Math.cos(p.a)*a*26); p.el.setAttribute('cy',304+Math.sin(p.a)*a*26); p.el.setAttribute('r',1+a*5); p.el.setAttribute('opacity',ls*(1-a));});
}
const DURATION=22000;
function loop(ts){ const dt=Math.min(ts-(last||ts),60); last=ts;
  if(playing){ let nf=F+dt*parseFloat($('speed').value)*(N-1)/DURATION; if(nf>=N-1){nf=N-1; playing=false; $('play').textContent='Play';} render(nf); }
  animate(dt); requestAnimationFrame(loop);}
$('play').onclick=()=>{ if(F>=N-1) render(0); playing=!playing; $('play').textContent=playing?'Pause':'Play'; };
$('restart').onclick=()=>{render(0); playing=true; $('play').textContent='Pause'};
$('scrub').oninput=e=>{render(+e.target.value)};
window.addEventListener('resize',()=>{T1=T2=null; render(F)});
if(!playing) $('play').textContent='Play';
document.querySelectorAll('.seg button').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('.seg button').forEach(x=>x.classList.toggle('on',x===b));
  $('p-eqs').hidden = b.dataset.p!=='eqs'; $('p-trend').hidden = b.dataset.p!=='trend'; T1=T2=null; render(F); });
// ---------- interactive hotspots ----------
const HOT=D.hot||[], pop=$('pop'), scene=document.querySelector('.scene'); let openId=null;
if(HOT.length){ $('hint').hidden=false; const g=$('hotG'); $('svg').appendChild(g);
  HOT.forEach(h=>{ const r=el('rect',{x:h.x,y:h.y,width:h.w,height:h.h,rx:10,class:'hs intro',tabindex:0,role:'button','aria-label':`${h.title}: change settings`},g);
    h.el=r; r.addEventListener('click',e=>{e.stopPropagation(); openPop(h);});
    r.addEventListener('keydown',e=>{ if(e.key==='Enter'||e.key===' '){e.preventDefault(); openPop(h);} }); }); }
function openPop(h){ if(openId===h.id){closePop();return;} openId=h.id; HOT.forEach(x=>x.el.classList.toggle('sel',x===h));
  pop.innerHTML=`<h5>${h.title}<button aria-label="Close" id="pclose">×</button></h5><p>${h.blurb}</p>`+
    h.groups.map((g,gi)=>`<div class="gl">${g.label}</div><div class="chips">`+g.options.map((o,oi)=>
      `<button class="chip${o.on?' on':''}${g.label==='Break it'&&o.label!=='No fault'?' brk':''}" data-g="${gi}" data-o="${oi}" ${o.locked?'disabled title="Locked by the mission"':''}>${o.label}</button>`).join('')+`</div>`).join('');
  $('pclose').onclick=closePop;
  pop.querySelectorAll('.chip').forEach(b=>b.onclick=()=>{ const o=h.groups[+b.dataset.g].options[+b.dataset.o]; if(o.locked||o.on) return;
    $('busy').classList.add('on'); closePop(); window.parent.postMessage({type:'h2lab-set',changes:o.changes},'*'); });
  // place next to the hotspot, inside the card
  const sr=$('svg').getBoundingClientRect(), cr=scene.getBoundingClientRect(), k=sr.width/1000;
  const hx=sr.left-cr.left+h.x*k, hy=sr.top-cr.top+(h.y-20)*k, hw=h.w*k, hh=h.h*k;
  let left=hx+hw+10, top=hy; if(left+300>cr.width-8) left=hx-310; if(left<8) left=Math.min(Math.max(hx,8),cr.width-308);
  pop.style.left=left+'px'; pop.style.top=Math.max(8,Math.min(top,cr.height-pop.offsetHeight-8))+'px';
  pop.classList.add('open'); requestAnimationFrame(()=>{ pop.style.top=Math.max(8,Math.min(top,cr.height-pop.offsetHeight-8))+'px'; const f=pop.querySelector('.chip:not([disabled])'); if(f) f.focus({preventScroll:true}); }); }
function closePop(){ openId=null; pop.classList.remove('open'); HOT.forEach(x=>x.el.classList.remove('sel')); }
document.addEventListener('click',e=>{ if(openId && !pop.contains(e.target)) closePop(); });
document.addEventListener('keydown',e=>{ if(e.key==='Escape') closePop(); });
// report height to the Streamlit component wrapper
const postH=()=>window.parent.postMessage({type:'h2lab-height',height:document.documentElement.scrollHeight},'*');
new ResizeObserver(postH).observe(document.body); window.addEventListener('load',postH); postH();
render(0); requestAnimationFrame(loop);
</script></body></html>"""
