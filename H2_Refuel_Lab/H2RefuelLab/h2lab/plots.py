"""Plotly figures for the H2 Refuel Lab app.

Series colors are a validated categorical palette for the dark surface
(lightness band, chroma, colorblind separation and contrast all checked).
Status colors (normal / warning / limit) are reserved for limits and zones.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots as _make_subplots

from .eos import RHO_REF_H70, get_eos
from .vehicles import C_TO_K, WARN_P_FRAC

# ---- design tokens -----------------------------------------------------------
BASE, PANEL, LINE, INK, MUTE = "#0F1722", "#16212E", "#26364A", "#E8EEF5", "#8FA3B8"
BLUE, ORANGE, VIOLET, GREEN, GOLD = "#3AA3DE", "#E86A1E", "#9D78E6", "#2FA877", "#C2901A"
OK, WARN, TRIP = "#5BD6A0", "#FF8A3D", "#FF4D5E"
FONT = "IBM Plex Sans, system-ui, sans-serif"


def make_subplots(**kw):
    fig = _make_subplots(**kw)
    fig.update_annotations(font=dict(family=FONT, color=INK, size=13))
    return fig

EOS_COLOR = {"ideal": VIOLET, "coolprop": BLUE}
CTRL_COLOR = {"manual": VIOLET, "ramp": GOLD, "adaptive": BLUE}
CTRL_NAME = {"manual": "Manual valve", "ramp": "Fixed ramp", "adaptive": "Adaptive"}


def style(fig, h=420, legend=True):
    fig.update_layout(
        template="plotly_dark", height=h, paper_bgcolor=PANEL, plot_bgcolor=PANEL,
        font=dict(family=FONT, color=INK, size=13), margin=dict(l=60, r=24, t=46, b=48),
        hovermode="x unified", showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)", font=dict(color=MUTE)),
        hoverlabel=dict(bgcolor="#0B1420", bordercolor=LINE, font=dict(family=FONT, color=INK)),
    )
    fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE, tickfont=dict(color=MUTE),
                     title_font=dict(color=MUTE, size=12))
    fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE, tickfont=dict(color=MUTE),
                     title_font=dict(color=MUTE, size=12))
    # vertical stack in pixels from the top: title, then legend, then subplot titles, then plot
    has_title = bool(fig.layout.title.text)
    has_sub = any(an.showarrow is False and an.yref == "paper" and an.y is not None and an.y >= 0.99
                  for an in fig.layout.annotations)
    y = 12
    if has_title:
        fig.update_layout(title=dict(x=0, xref="container", y=1 - y / h, yref="container", yanchor="top", pad=dict(l=12)))
        y += 30
    if legend:
        fig.update_layout(legend=dict(yref="container", y=1 - y / h, yanchor="top", x=0.0, xref="container"))
        y += 30
    if has_sub:
        y += 26
    fig.update_layout(margin=dict(t=max(y, 24)))
    return fig


def _fault_lines(fig, r, rows_cols):
    for f in r.params.faults:
        if f.time <= r.t[-1]:
            for (rr, cc) in rows_cols:
                fig.add_vline(x=f.time, line=dict(color=WARN, dash="dot", width=1.5), row=rr, col=cc)
    if r.t_end_process < r.t[-1] - 0.5:
        for (rr, cc) in rows_cols:
            fig.add_vline(x=r.t_end_process, line=dict(color=MUTE, dash="dot", width=1), row=rr, col=cc)


# ---- time response -------------------------------------------------------------
def fig_time(r, ref=None, ref_label="Without fault"):
    p = r.params
    fig = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=0.13, horizontal_spacing=0.09,
                        subplot_titles=("Pressure", "Temperatures", "State of charge", "Flow rate and valve"))
    t = r.t
    tr = lambda **k: go.Scatter(x=t, mode="lines", **k)
    # pressure
    fig.add_trace(tr(y=r.P_MPa, name="Tank pressure", line=dict(color=BLUE, width=2.5)), 1, 1)
    if p.mode == "fill":
        fig.add_trace(tr(y=r.a["P_s"] / 1e6, name="Supply pressure", line=dict(color=MUTE, width=1.5, dash="dash")), 1, 1)
    fig.add_hline(y=p.P_max / 1e6, line=dict(color=TRIP, dash="dash", width=1), row=1, col=1)
    # temperatures
    fig.add_trace(tr(y=r.T_C, name="Gas", line=dict(color=ORANGE, width=2.5)), 1, 2)
    fig.add_trace(tr(y=r.a["Tw"] - C_TO_K, name="Liner", line=dict(color=VIOLET, width=2)), 1, 2)
    fig.add_trace(tr(y=r.a["Ts"] - C_TO_K, name="Carbon shell", line=dict(color=GOLD, width=2)), 1, 2)
    if p.mode == "fill":
        fig.add_trace(tr(y=r.a["T_in"] - C_TO_K, name="Dispenser outlet", line=dict(color=BLUE, width=1.5, dash="dot")), 1, 2)
    if np.any(np.abs(r.a["T_meas"] - r.a["T"]) > 0.05):
        fig.add_trace(tr(y=r.a["T_meas"] - C_TO_K, name="Sensor reading", line=dict(color=GREEN, width=2, dash="dash")), 1, 2)
    if np.max(r.a["T_hot"] - r.a["T"]) > 0.3:
        fig.add_trace(tr(y=r.a["T_hot"] - C_TO_K, name="Hottest spot", line=dict(color=TRIP, width=1.8, dash="dash")), 1, 2)
    fig.add_hline(y=p.T_max - C_TO_K, line=dict(color=TRIP, dash="dash", width=1), row=1, col=2)
    fig.add_hline(y=p.T_min - C_TO_K, line=dict(color=TRIP, dash="dash", width=1), row=1, col=2)
    # SOC
    fig.add_trace(tr(y=r.a["soc"] * 100, name="State of charge", line=dict(color=GREEN, width=2.5)), 2, 1)
    # flow
    md = (r.a["mdot_in"] + r.a["mdot_out"]) * 1000
    fig.add_trace(tr(y=md, name="Mass flow", line=dict(color=BLUE, width=2.5)), 2, 2)
    fig.add_trace(tr(y=r.a["opening"] * 100, name="Valve opening (%)", line=dict(color=MUTE, width=1.5, dash="dash")), 2, 2)
    if np.max(r.a["mdot_leak"] + r.a["mdot_prv"]) > 1e-6:
        fig.add_trace(tr(y=(r.a["mdot_leak"] + r.a["mdot_prv"]) * 1000, name="Leak + relief (g/s)",
                         line=dict(color=TRIP, width=1.8)), 2, 2)
    if ref is not None:
        kw = dict(mode="lines", line=dict(color="rgba(232,238,245,.45)", width=1.5, dash="dot"), legendgroup="ref")
        fig.add_trace(go.Scatter(x=ref.t, y=ref.P_MPa, name=ref_label, **kw), 1, 1)
        fig.add_trace(go.Scatter(x=ref.t, y=ref.T_C, showlegend=False, **kw), 1, 2)
        fig.add_trace(go.Scatter(x=ref.t, y=ref.a["soc"] * 100, showlegend=False, **kw), 2, 1)
        fig.add_trace(go.Scatter(x=ref.t, y=(ref.a["mdot_in"] + ref.a["mdot_out"]) * 1000, showlegend=False, **kw), 2, 2)
    _fault_lines(fig, r, [(1, 1), (1, 2), (2, 1), (2, 2)])
    fig.update_yaxes(title_text="MPa", row=1, col=1)
    fig.update_yaxes(title_text="°C", row=1, col=2)
    fig.update_yaxes(title_text="%", row=2, col=1)
    fig.update_yaxes(title_text="g/s  ·  valve %", row=2, col=2)
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    fig.update_xaxes(title_text="Time (s)", row=2, col=2)
    return style(fig, 620)


# ---- state diagrams ---------------------------------------------------------
def _path_trace(x, y, t, name="Process path"):
    return go.Scatter(x=x, y=y, mode="lines+markers", name=name, line=dict(color=INK, width=2.5),
                      marker=dict(size=5, color=t, colorscale=[[0, BLUE], [0.5, GOLD], [1, ORANGE]], cmin=0, cmax=float(np.max(t)),
                                  colorbar=dict(title=dict(text="t (s)", font=dict(color=MUTE)), tickfont=dict(color=MUTE),
                                                thickness=10, len=0.7, outlinewidth=0)),
                      hovertemplate="t=%{marker.color:.0f} s<br>x=%{x:.4g}<br>y=%{y:.4g}<extra></extra>")


def _ends(fig, x, y):
    fig.add_trace(go.Scatter(x=[x[0]], y=[y[0]], mode="markers+text", text=["start"], textposition="top left",
                             marker=dict(size=11, color=PANEL, line=dict(color=INK, width=2)), showlegend=False,
                             textfont=dict(color=MUTE)))
    fig.add_trace(go.Scatter(x=[x[-1]], y=[y[-1]], mode="markers+text", text=["end"], textposition="bottom right",
                             marker=dict(size=11, color=INK), showlegend=False, textfont=dict(color=MUTE)))


def fig_state(r, kind="T-s"):
    eos = get_eos(r.params.eos)
    T, P, rho, t = r.a["T"], r.a["P"], r.a["rho"], r.t
    fig = go.Figure()
    if kind == "P-v":
        v = 1 / rho
        vv = np.geomspace(v.min() * 0.8, v.max() * 1.25, 80)
        for i, Tc in enumerate([-40, 0, 40, 85]):
            Tk = Tc + C_TO_K
            Pi = [_P_rhoT(eos, 1 / x, Tk) for x in vv]
            fig.add_trace(go.Scatter(x=vv, y=np.array(Pi) / 1e6, mode="lines", name=f"{Tc} °C isotherm",
                                     line=dict(color=[BLUE, GREEN, GOLD, ORANGE][i], width=1, dash="dot"), hoverinfo="skip"))
        fig.add_trace(_path_trace(v, P / 1e6, t))
        _ends(fig, v, P / 1e6)
        fig.update_xaxes(title_text="Specific volume v (m³/kg)", type="log")
        fig.update_yaxes(title_text="Pressure P (MPa)", type="log")
        title = "P–v diagram"
    elif kind == "T-s":
        s = np.array([eos.s(a, b) for a, b in zip(rho, T)]) / 1000
        TT = np.linspace(min(T.min(), 233) - 10, max(T.max(), 358) + 10, 60)
        for i, Pm in enumerate([5, 20, 40, 70, 87.5]):
            ss = [eos.s(eos.rho_PT(Pm * 1e6, x), x) / 1000 for x in TT]
            fig.add_trace(go.Scatter(x=ss, y=TT - C_TO_K, mode="lines", name=f"{Pm:g} MPa isobar",
                                     line=dict(color=[VIOLET, GREEN, GOLD, BLUE, ORANGE][i], width=1, dash="dot"),
                                     hoverinfo="skip"))
        fig.add_trace(_path_trace(s, T - C_TO_K, t))
        _ends(fig, s, T - C_TO_K)
        fig.update_xaxes(title_text="Specific entropy s (kJ/kg·K)")
        fig.update_yaxes(title_text="Temperature T (°C)")
        title = "T–s diagram"
    else:
        return fig_opmap(r)
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=15)))
    fig = style(fig, 520)
    fig.update_layout(hovermode="closest")
    return fig


def _P_rhoT(eos, rho, T):
    """Pressure from (rho, T) for any of the EOS classes."""
    return eos.state(rho, eos.u(rho, T))[1]


# ---- operating map -----------------------------------------------------------
def fig_opmap(r, others=()):
    """P–T operating window with J2601-style limits, warning band and SOC isochores."""
    p = r.params
    Tmin, Tmax, Pmax = p.T_min - C_TO_K, p.T_max - C_TO_K, p.P_max / 1e6
    Tc, Pm = r.T_C, r.P_MPa
    xlo = min(Tmin - 15, Tc.min() - 5)
    xhi = max(Tmax + 15, Tc.max() + 5)
    yhi = max(Pmax * 1.12, Pm.max() * 1.05)
    fig = go.Figure()
    # zones (status colors only)
    fig.add_shape(type="rect", x0=xlo, x1=xhi, y0=0, y1=yhi, fillcolor="rgba(255,77,94,.10)", line_width=0, layer="below")
    fig.add_shape(type="rect", x0=Tmin, x1=Tmax, y0=0, y1=Pmax, fillcolor=PANEL, line_width=0, layer="below")
    fig.add_shape(type="rect", x0=Tmin, x1=Tmax, y0=0, y1=Pmax, fillcolor="rgba(255,138,61,.16)", line_width=0, layer="below")
    fig.add_shape(type="rect", x0=Tmin + 5, x1=Tmax - 5, y0=0, y1=WARN_P_FRAC * Pmax, fillcolor=PANEL, line_width=0, layer="below")
    fig.add_shape(type="rect", x0=Tmin + 5, x1=Tmax - 5, y0=0, y1=WARN_P_FRAC * Pmax, fillcolor="rgba(91,214,160,.09)", line_width=0, layer="below")
    fig.add_shape(type="rect", x0=Tmin, x1=Tmax, y0=0, y1=Pmax, line=dict(color=TRIP, width=1.5), fillcolor="rgba(0,0,0,0)")
    fig.add_annotation(x=(Tmin + Tmax) / 2, y=0.5 * Pmax, text="Normal", showarrow=False, font=dict(color=OK, size=13))
    fig.add_annotation(x=Tmin, y=Pmax, text="Limit box", showarrow=False, xanchor="left", yanchor="bottom", font=dict(color=TRIP))
    fig.add_annotation(x=Tmin + 2.5, y=0.5 * Pmax, text="Warning band", showarrow=False, textangle=-90, font=dict(color=WARN, size=11))
    # SOC isochores (constant density): what the tank pressure must be at each temperature
    cp = get_eos("coolprop")
    TT = np.linspace(xlo, xhi, 40) + C_TO_K
    for soc in (0.25, 0.5, 0.75, 1.0):
        rho = soc * RHO_REF_H70
        PP = np.array([_P_rhoT(cp, rho, x) for x in TT]) / 1e6
        fig.add_trace(go.Scatter(x=TT - C_TO_K, y=PP, mode="lines", line=dict(color=MUTE, width=1, dash="dot"),
                                 name="State-of-charge lines", legendgroup="soc", showlegend=soc == 0.25, hoverinfo="skip"))
        k = len(TT) - 6
        fig.add_annotation(x=TT[k] - C_TO_K, y=PP[k], text=f"{soc*100:.0f}%", showarrow=False,
                           font=dict(color=MUTE, size=11), bgcolor=PANEL, yshift=8)
    for o, name, col in others:
        fig.add_trace(go.Scatter(x=o.T_C, y=o.P_MPa, mode="lines", name=name, line=dict(color=col, width=2)))
    fig.add_trace(_path_trace(Tc, Pm, r.t, name="This run"))
    _ends(fig, Tc, Pm)
    fig.update_xaxes(title_text="Gas temperature (°C)", range=[xlo, xhi])
    fig.update_yaxes(title_text="Tank pressure (MPa)", range=[0, yhi])
    fig.update_layout(title=dict(text="Operating map: pressure vs. temperature", x=0, font=dict(size=15)))
    fig = style(fig, 540)
    fig.update_layout(hovermode="closest")
    return fig


# ---- equations of state ------------------------------------------------------
def fig_eos(results):
    """results: dict key -> Result for ideal and coolprop."""
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                        subplot_titles=("Tank pressure (MPa)", "Gas temperature (°C)", "Hydrogen in tank (kg)"))
    for k, r in results.items():
        c = EOS_COLOR[k]
        name = get_eos(k).name
        fig.add_trace(go.Scatter(x=r.t, y=r.P_MPa, name=name, line=dict(color=c, width=2.5), legendgroup=k), 1, 1)
        fig.add_trace(go.Scatter(x=r.t, y=r.T_C, showlegend=False, line=dict(color=c, width=2.5), legendgroup=k), 1, 2)
        fig.add_trace(go.Scatter(x=r.t, y=r.y[0], showlegend=False, line=dict(color=c, width=2.5), legendgroup=k), 1, 3)
    for c in (1, 2, 3):
        fig.update_xaxes(title_text="Time (s)", row=1, col=c)
    return style(fig, 400)


def fig_Z():
    cp = get_eos("coolprop")
    P = np.linspace(1, 90, 60)
    fig = go.Figure()
    for Tc, c in ((-40, BLUE), (15, GREEN), (85, ORANGE)):
        Z = [cp.Z(x * 1e6, Tc + C_TO_K) for x in P]
        fig.add_trace(go.Scatter(x=P, y=Z, name=f"{Tc} °C", line=dict(color=c, width=2.5)))
    fig.add_hline(y=1, line=dict(color=VIOLET, dash="dash", width=1.5),
                  annotation=dict(text="Ideal gas (Z = 1)", font=dict(color=MUTE)), annotation_position="top left")
    fig.add_vline(x=70, line=dict(color=MUTE, dash="dot", width=1),
                  annotation=dict(text="70 MPa", font=dict(color=MUTE)), annotation_position="top right")
    fig.update_xaxes(title_text="Pressure (MPa)")
    fig.update_yaxes(title_text="Compressibility factor Z = P / ρRT")
    fig.update_layout(title=dict(text="How far hydrogen is from ideal", x=0, font=dict(size=15)))
    return style(fig, 380)


# ---- strategies ----------------------------------------------------------------
def fig_strategies(results):
    """results: list of (label, Result, color)."""
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                        subplot_titles=("Gas temperature (°C)", "Tank pressure (MPa)", "State of charge (%)"))
    for i, (lab, r, c) in enumerate(results):
        dash = "dash" if lab.startswith("Saved") else "solid"
        kw = dict(line=dict(color=c, width=2.5, dash=dash), legendgroup=lab)
        fig.add_trace(go.Scatter(x=r.t, y=r.T_C, name=lab, **kw), 1, 1)
        fig.add_trace(go.Scatter(x=r.t, y=r.P_MPa, showlegend=False, **kw), 1, 2)
        fig.add_trace(go.Scatter(x=r.t, y=r.a["soc"] * 100, showlegend=False, **kw), 1, 3)
    p = results[0][1].params
    fig.add_hline(y=p.T_max - C_TO_K, line=dict(color=TRIP, dash="dash", width=1), row=1, col=1)
    for c in (1, 2, 3):
        fig.update_xaxes(title_text="Time (s)", row=1, col=c)
    return style(fig, 400)


def fig_sweep(rows):
    """Heatmap of fill time over precool temperature x ramp rate (fixed-ramp runs)."""
    ramp = [r for r in rows if r["control"] == "ramp"]
    pcs = sorted({r["precool_C"] for r in ramp})
    rates = sorted({r["rate"] for r in ramp})
    Z = np.full((len(pcs), len(rates)), np.nan)
    txt = [["" for _ in rates] for _ in pcs]
    for r in ramp:
        i, j = pcs.index(r["precool_C"]), rates.index(r["rate"])
        if r["feasible"]:
            Z[i, j] = r["time_s"]
            txt[i][j] = f"{r['time_s']:.0f} s"
        else:
            txt[i][j] = "trip"
    fig = go.Figure(go.Heatmap(
        x=[f"{x:g}" for x in rates], y=[f"{y:g} °C" for y in pcs], z=Z, text=txt, texttemplate="%{text}",
        textfont=dict(family=FONT, size=12), xgap=2, ygap=2,
        colorscale=[[0, "#1B4F73"], [0.5, "#2F7FB5"], [1, "#9ED3F2"]], reversescale=True,
        colorbar=dict(title=dict(text="Fill time (s)", font=dict(color=MUTE)), tickfont=dict(color=MUTE), thickness=10, outlinewidth=0),
        hovertemplate="Precool %{y}, ramp %{x} MPa/min<br>%{text}<extra></extra>"))
    fig.update_xaxes(title_text="Pressure ramp rate (MPa/min)", showgrid=False)
    fig.update_yaxes(title_text="Dispenser precooling temperature", showgrid=False)
    fig.update_layout(title=dict(text="Fixed-ramp fills: time to 98% (dark-red cells tripped a limit)", x=0, font=dict(size=15)))
    fig = style(fig, 440, legend=False)
    fig.update_layout(plot_bgcolor="#3A1A22", hovermode="closest")   # empty (tripped) cells read red
    return fig


def fig_pareto(rows, front):
    feas = [r for r in rows if r["feasible"]]
    fig = go.Figure()
    for ctl, sym in (("ramp", "circle"), ("adaptive", "diamond")):
        rr = [r for r in feas if r["control"] == ctl]
        fig.add_trace(go.Scatter(
            x=[r["time_s"] for r in rr], y=[r["energy_kWh"] for r in rr], mode="markers", name=CTRL_NAME[ctl],
            marker=dict(size=11 if ctl == "adaptive" else 9, symbol=sym, color=CTRL_COLOR[ctl], line=dict(color=PANEL, width=2)),
            customdata=[[r["precool_C"], r["rate"] or 0, r["peak_T_C"]] for r in rr],
            hovertemplate="%{x:.0f} s, %{y:.2f} kWh<br>precool %{customdata[0]} °C · ramp %{customdata[1]} MPa/min"
                          "<br>peak %{customdata[2]:.1f} °C<extra></extra>"))
    fig.add_trace(go.Scatter(x=[r["time_s"] for r in front], y=[r["energy_kWh"] for r in front], mode="lines",
                             name="Pareto front", line=dict(color=INK, width=1.5, dash="dash")))
    fig.update_xaxes(title_text="Fill time (s)")
    fig.update_yaxes(title_text="Precooling electricity (kWh per fill)")
    fig.update_layout(title=dict(text="Speed vs. energy: no point below the front can be beaten on both", x=0, font=dict(size=15)))
    fig = style(fig, 440)
    fig.update_layout(hovermode="closest")
    return fig


# ---- system identification ----------------------------------------------------
def fig_sysid(sid):
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.09,
                        subplot_titles=("Estimated tank volume (L)", "Estimated capacity (kg H₂ at 100%)"))
    t = sid.t
    for col, est, sig, true in ((1, sid.V_est * 1000, sid.V_sigma * 1000, sid.V_true * 1000),
                                (2, sid.cap_est, sid.V_sigma * RHO_REF_H70, sid.cap_true)):
        lo, hi = est - 2 * sig, est + 2 * sig
        fig.add_trace(go.Scatter(x=np.r_[t, t[::-1]], y=np.r_[hi, lo[::-1]], fill="toself", fillcolor="rgba(58,163,222,.18)",
                                 line=dict(width=0), name="95% confidence", showlegend=col == 1, hoverinfo="skip"), 1, col)
        fig.add_trace(go.Scatter(x=t, y=est, name="Estimate", line=dict(color=BLUE, width=2.5), showlegend=col == 1), 1, col)
        fig.add_hline(y=true, line=dict(color=INK, dash="dash", width=1.5), row=1, col=col,
                      annotation=dict(text=f"true {true:.1f}", font=dict(color=MUTE)), annotation_position="bottom right")
        rng = [true * 0.8, true * 1.2]
        fig.update_yaxes(range=rng, row=1, col=col)
        fig.update_xaxes(title_text="Time into fill (s)", row=1, col=col)
    return style(fig, 380)


# ---- conservation ---------------------------------------------------------------
def fig_residuals(r):
    rm, rg, rt = r.residuals()
    fl = lambda x: np.maximum(np.abs(x), 1e-17)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r.t, y=fl(rm), name="Mass", line=dict(color=BLUE, width=2)))
    fig.add_trace(go.Scatter(x=r.t, y=fl(rg), name="Energy (gas)", line=dict(color=ORANGE, width=2)))
    fig.add_trace(go.Scatter(x=r.t, y=fl(rt), name="Energy (gas + tank wall)", line=dict(color=VIOLET, width=2)))
    fig.add_hline(y=1e-6, line=dict(color=MUTE, dash="dot", width=1),
                  annotation=dict(text="1 ppm", font=dict(color=MUTE)), annotation_position="top left")
    fig.update_yaxes(type="log", title_text="|residual| / scale", exponentformat="power", range=[-17, -2])
    fig.update_xaxes(title_text="Time (s)")
    fig.update_layout(title=dict(text="Conservation residuals (0 = perfectly conserved)", x=0, font=dict(size=15)))
    return style(fig, 380)


def heat_budget(r):
    """Where the heat the gas gave up ended up (kJ), from the integrated states."""
    y, v = r.y, r.params.vehicle
    Qgw = y[10][-1] / 1000
    liner = v.C_liner * (y[2][-1] - y[2][0]) / 1000
    shell = v.C_shell * (y[3][-1] - y[3][0]) / 1000
    amb = y[11][-1] / 1000
    return dict(Qgw=Qgw, liner=liner, shell=shell, amb=amb)


def fig_heat_sankey(r):
    b = heat_budget(r)
    if b["Qgw"] <= 0:
        return None
    nodes = ["Heat from gas to liner", "Stored in liner", "Into carbon shell", "Stored in shell", "Lost to ambient air"]
    to_shell = max(b["Qgw"] - b["liner"], 0)
    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(label=[f"{n}" for n in nodes], pad=22, thickness=16, color=[ORANGE, VIOLET, GOLD, GOLD, BLUE],
                  line=dict(color=PANEL, width=2)),
        link=dict(source=[0, 0, 2, 2], target=[1, 2, 3, 4],
                  value=[max(b["liner"], 0), to_shell, max(b["shell"], 0), max(b["amb"], 0)],
                  color=["rgba(157,120,230,.35)", "rgba(194,144,26,.35)", "rgba(194,144,26,.35)", "rgba(58,163,222,.35)"],
                  hovertemplate="%{value:.1f} kJ<extra></extra>"),
        textfont=dict(family=FONT, color=INK, size=12)))
    fig.update_layout(title=dict(text=f"Where the {b['Qgw']:.0f} kJ of heat went", x=0, font=dict(size=15)))
    return style(fig, 340, legend=False)


# ---- hardware -------------------------------------------------------------------
def fig_valve_trims(x_now=None, kind_now="linear"):
    from .model import VALVE_TYPES, valve_area_fraction
    xs = np.linspace(0, 1, 101)
    fig = go.Figure()
    for (k, lab), c in zip(VALVE_TYPES.items(), (BLUE, ORANGE, VIOLET)):
        fig.add_trace(go.Scatter(x=xs * 100, y=[valve_area_fraction(x, k) * 100 for x in xs], name=lab.split(" (")[0],
                                 line=dict(color=c, width=2.5 if k == kind_now else 1.5, dash="solid" if k == kind_now else "dot")))
    if x_now is not None:
        fig.add_trace(go.Scatter(x=[x_now * 100], y=[valve_area_fraction(x_now, kind_now) * 100], mode="markers",
                                 marker=dict(size=12, color=INK, line=dict(color=PANEL, width=2)), name="Right now"))
    fig.update_xaxes(title_text="Stem position x (% open)")
    fig.update_yaxes(title_text="Flow area (% of full)")
    fig.update_layout(title=dict(text="Valve trim characteristics", font=dict(size=14)))
    return style(fig, 330)


def fig_inlets():
    from .model import D_REF, INLETS, MDOT_REF
    md = np.linspace(0, 0.06, 61)
    fig = go.Figure()
    for (k, inl), c in zip(INLETS.items(), (BLUE, ORANGE, VIOLET, GREEN, GOLD)):
        h = 80 + 600 * inl["C"] * ((md / inl["n"]) / MDOT_REF * (D_REF / inl["d"])) ** 0.67 * inl["n"] ** 0.5
        fig.add_trace(go.Scatter(x=md * 1000, y=h, name=inl["name"].split(",")[0], line=dict(color=c, width=2)))
    fig.update_xaxes(title_text="Mass flow (g/s)")
    fig.update_yaxes(title_text="Inner heat-transfer coefficient (W/m²·K)")
    fig.update_layout(title=dict(text="How each injector stirs the tank", font=dict(size=14)))
    fig = style(fig, 420)
    fig.update_layout(margin=dict(t=150), legend=dict(orientation="v"))
    return fig


# ---- animation ------------------------------------------------------------------------
def _axis_key(ref, letter):
    """'x' -> 'xaxis', 'x2' -> 'xaxis2' (layout key for a trace's axis reference)."""
    ref = ref or letter
    return f"{letter}axis{ref[1:]}"


def _freeze_ranges(fig, pad=0.04):
    """Animation frames must not rescale the axes, so pin every axis to the full-data range."""
    spans = {}

    def add(key, vals, log):
        v = np.asarray([x for x in np.ravel(np.asarray(vals, dtype=float)) if np.isfinite(x) and (not log or x > 0)])
        if v.size == 0:
            return
        if log:
            v = np.log10(v)
        lo, hi = spans.get(key, (np.inf, -np.inf))
        spans[key] = (min(lo, v.min()), max(hi, v.max()))

    for tr in fig.data:
        if tr.type not in ("scatter", "scattergl") or tr.x is None:
            continue
        kx, ky = _axis_key(tr.xaxis, "x"), _axis_key(tr.yaxis, "y")
        add(kx, tr.x, fig.layout[kx].type == "log")
        add(ky, tr.y, fig.layout[ky].type == "log")
    for sh in fig.layout.shapes or []:          # limit lines drawn with add_hline / add_vline
        if sh.type == "line" and sh.y0 is not None and sh.y0 == sh.y1 and str(sh.yref).startswith("y") and "domain" not in str(sh.yref):
            ky = _axis_key(str(sh.yref), "y")
            add(ky, [sh.y0], fig.layout[ky].type == "log")
    for key, (lo, hi) in spans.items():
        ax = fig.layout[key]
        if ax.range is not None:               # an explicit range already set: keep it
            continue
        d = (hi - lo) or abs(hi) or 1.0
        ax.update(range=[lo - pad * d, hi + pad * d], autorange=False)


def _thin(n, cap):
    return np.arange(n) if n <= cap else np.unique(np.linspace(0, n - 1, cap).round().astype(int))


def animate(fig, tracks, n_frames=50, frame_ms=120, cap=120, label="t"):
    """Add Play / Pause / Resume buttons and a time slider to a Plotly figure.

    tracks: {trace_index: time_array} for the traces that should draw themselves over time.
    A trace whose x has twice the length of its time array is treated as a filled band
    (x = [t, reversed t]) and is grown from both ends. Every other trace stays static.
    """
    fig = go.Figure(fig)
    if not tracks:
        return fig
    _freeze_ranges(fig)
    tracks = {i: np.asarray(t, float) for i, t in tracks.items()}
    # thin long series so the animation stays light in the browser
    for i, t in list(tracks.items()):
        tr = fig.data[i]
        n = len(t)
        if len(tr.x) == 2 * n:                     # band
            k = _thin(n, cap)
            x, y = np.asarray(tr.x), np.asarray(tr.y)
            tr.x = np.r_[x[:n][k], x[n:][::-1][k][::-1]]
            tr.y = np.r_[y[:n][k], y[n:][::-1][k][::-1]]
        else:
            k = _thin(n, cap)
            tr.x, tr.y = np.asarray(tr.x)[k], np.asarray(tr.y)[k]
            mc = tr.marker.color
            if mc is not None and not isinstance(mc, str) and len(mc) == n:
                tr.marker.color = np.asarray(mc)[k]
        tracks[i] = t[k]
    # a glowing dot at the tip of every animated line
    heads = {}
    for i, t in tracks.items():
        tr = fig.data[i]
        if len(tr.x) == 2 * len(t):
            continue
        col = tr.line.color if tr.line and tr.line.color else INK
        fig.add_trace(go.Scatter(x=[tr.x[-1]], y=[tr.y[-1]], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=10, color=col, line=dict(color=PANEL, width=2)),
                                 xaxis=tr.xaxis, yaxis=tr.yaxis))
        heads[i] = len(fig.data) - 1
    t_end = max(t[-1] for t in tracks.values())
    times = np.linspace(0, t_end, n_frames)
    frames = []
    for tk in times:
        data, idx = [], []
        for i, t in tracks.items():
            tr = fig.data[i]
            m = max(int(np.searchsorted(t, tk, side="right")), 1)
            x, y = np.asarray(tr.x), np.asarray(tr.y)
            if len(x) == 2 * len(t):                  # band: first m of the top edge, matching bottom edge
                n = len(t)
                data.append(go.Scatter(x=np.r_[x[:m], x[2 * n - m:]], y=np.r_[y[:m], y[2 * n - m:]]))
                idx.append(i)
                continue
            upd = dict(x=x[:m], y=y[:m])
            mc = tr.marker.color
            if mc is not None and not isinstance(mc, str) and len(mc) == len(t):
                upd["marker"] = dict(color=np.asarray(mc)[:m])
            data.append(go.Scatter(**upd)); idx.append(i)
            data.append(go.Scatter(x=[x[m - 1]], y=[y[m - 1]])); idx.append(heads[i])
        frames.append(go.Frame(data=data, traces=idx, name=f"{tk:.0f}"))
    fig.frames = frames
    btn = lambda lab, args: dict(label=lab, method="animate", args=args)
    play = {"frame": {"duration": frame_ms, "redraw": False}, "transition": {"duration": 0}, "mode": "immediate"}
    fig.update_layout(
        updatemenus=[dict(type="buttons", direction="left", x=0, xanchor="left", y=0, yanchor="top",
                          pad=dict(t=0, b=0, l=4), showactive=False, bgcolor="#22344A", bordercolor=LINE,
                          font=dict(color=INK, size=12),
                          buttons=[btn("▶  Play", [None, dict(play, fromcurrent=False)]),
                                   btn("❚❚  Pause", [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate",
                                                              "transition": {"duration": 0}}]),
                                   btn("▶  Resume", [None, dict(play, fromcurrent=True)])])],
        sliders=[dict(active=len(frames) - 1, x=0, len=1.0, xanchor="left", y=0, yanchor="top",
                      pad=dict(t=0, b=0), bgcolor="#22344A", bordercolor=LINE, activebgcolor=BLUE, tickcolor="rgba(0,0,0,0)", ticklen=0,
                      font=dict(color="rgba(0,0,0,0)", size=1),
                      currentvalue=dict(prefix=f"{label} = ", suffix=" s", font=dict(color=INK, size=12), xanchor="right"),
                      steps=[dict(label=f.name, method="animate",
                                  args=[[f.name], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate",
                                                   "transition": {"duration": 0}}]) for f in frames])],
    )
    # room under the plot for the controls (positions are fractions of the plot area, negative = below it)
    b0 = fig.layout.margin.b if fig.layout.margin.b is not None else 48
    t0 = fig.layout.margin.t if fig.layout.margin.t is not None else 46
    extra = 104
    H = (fig.layout.height or 450) + extra
    fig.update_layout(height=H, margin=dict(b=b0 + extra))
    plot_h = H - t0 - (b0 + extra)
    fig.layout.updatemenus[0].y = -(b0 + 8) / plot_h
    fig.layout.sliders[0].y = -(b0 + 34) / plot_h
    return fig


def animate_time(fig, **kw):
    """Animate every scatter trace whose x axis is time (x values are the time samples)."""
    tracks = {i: np.asarray(tr.x, float) for i, tr in enumerate(fig.data)
              if tr.type == "scatter" and tr.x is not None and len(tr.x) > 2 and tr.fill != "toself"}
    # filled bands: time is the first half of x
    for i, tr in enumerate(fig.data):
        if tr.type == "scatter" and tr.fill == "toself" and tr.x is not None and len(tr.x) % 2 == 0:
            tracks[i] = np.asarray(tr.x[: len(tr.x) // 2], float)
    return animate(fig, tracks, **kw)


def animate_path(fig, t, name="Process path", **kw):
    """Animate one named trace (a state-diagram path) along the run's time array."""
    i = next(j for j, tr in enumerate(fig.data) if tr.name == name)
    return animate(fig, {i: t}, **kw)


# ---- Sandbox: compare many experiments ---------------------------------------------
# Six categorical colors, validated together on the dark panel (lightness, chroma,
# colorblind separation, contrast). Each experiment keeps its color for life.
EXP_COLORS = [BLUE, ORANGE, GREEN, VIOLET, GOLD, "#E0609B"]

SANDBOX_METRICS = {
    "Gas temperature (°C)": lambda r: r.T_C,
    "Hottest spot (°C)": lambda r: r.a["T_hot"] - C_TO_K,
    "Tank pressure (MPa)": lambda r: r.P_MPa,
    "State of charge (%)": lambda r: r.a["soc"] * 100,
    "Mass flow (g/s)": lambda r: (r.a["mdot_in"] + r.a["mdot_out"]) * 1000,
    "Gas entering the tank (°C)": lambda r: r.a["T_in"] - C_TO_K,
    "Chiller electricity (kW)": lambda r: r.a["q_cool"] / 1000,
    "Liner temperature (°C)": lambda r: r.a["Tw"] - C_TO_K,
}


def fig_compare(runs, metrics):
    """runs: list of (label, Result, color, dash). One panel per metric, every run overlaid."""
    n = len(metrics)
    cols = 2 if n > 1 else 1
    rows = (n + cols - 1) // cols
    fig = make_subplots(rows=rows, cols=cols, shared_xaxes=False, vertical_spacing=0.16 if rows > 1 else 0.1,
                        horizontal_spacing=0.09, subplot_titles=tuple(metrics))
    for k, met in enumerate(metrics):
        rr, cc = k // cols + 1, k % cols + 1
        for lab, r, color, dash in runs:
            fig.add_trace(go.Scatter(x=r.t, y=SANDBOX_METRICS[met](r), name=lab, legendgroup=lab, showlegend=(k == 0),
                                     line=dict(color=color, width=2.5 if dash == "solid" else 2, dash=dash),
                                     hovertemplate=f"{lab}<br>%{{y:.2f}}<extra></extra>"), rr, cc)
        p = runs[0][1].params
        if met in ("Gas temperature (°C)", "Hottest spot (°C)"):
            fig.add_hline(y=p.T_max - C_TO_K, line=dict(color=TRIP, dash="dash", width=1), row=rr, col=cc)
        if met == "Tank pressure (MPa)":
            fig.add_hline(y=p.P_max / 1e6, line=dict(color=TRIP, dash="dash", width=1), row=rr, col=cc)
        fig.update_xaxes(title_text="Time (s)", row=rr, col=cc)
    return style(fig, 300 + 260 * rows)


def fig_rank(rows, key, label, lower_is_better=True):
    """Horizontal bars ranking the experiments on one result. Tripped runs are drawn hollow."""
    # finished runs first, best at the top; runs that tripped or stopped early go to the bottom
    order = sorted(rows, key=lambda x: (not x["ok"], x[key] if lower_is_better else -x[key]))
    fig = go.Figure()
    for x in order:
        ok = x["ok"]
        fig.add_trace(go.Bar(y=[x["name"]], x=[x[key]], orientation="h", showlegend=False,
                             marker=dict(color=x["color"] if ok else "rgba(0,0,0,0)", line=dict(color=x["color"], width=2)),
                             text=[f"{x[key]:.1f}" + ("" if ok else "  (tripped or not full)")], textposition="outside",
                             textfont=dict(color=INK), cliponaxis=False,
                             hovertemplate=f"{x['name']}: %{{x:.2f}}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title_text=label, rangemode="tozero")
    fig.update_layout(bargap=0.35)
    return style(fig, 120 + 46 * len(order), legend=False)


def fig_param_sweep(rows, xlabel):
    """One-setting experiment: fill time and hottest gas vs the setting; trips marked with an x."""
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=("Time until full or stopped (s)", "Hottest gas (°C)"))
    xs = [x["x"] for x in rows]
    ok = [x["ok"] for x in rows]
    for c, key, color in ((1, "time", BLUE), (2, "peak", ORANGE)):
        ys = [x[key] for x in rows]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=2), showlegend=False,
                                 hoverinfo="skip"), 1, c)
        fig.add_trace(go.Scatter(x=[a for a, o in zip(xs, ok) if o], y=[b for b, o in zip(ys, ok) if o], mode="markers",
                                 marker=dict(size=10, color=color, line=dict(color=PANEL, width=2)),
                                 name="Finished safely", legendgroup="ok", showlegend=(c == 1),
                                 hovertemplate=f"{xlabel}: %{{x}}<br>%{{y:.1f}}<extra></extra>"), 1, c)
        fig.add_trace(go.Scatter(x=[a for a, o in zip(xs, ok) if not o], y=[b for b, o in zip(ys, ok) if not o],
                                 mode="markers", marker=dict(size=12, color=TRIP, symbol="x"),
                                 name="Tripped or not full", legendgroup="bad", showlegend=(c == 1),
                                 hovertemplate=f"{xlabel}: %{{x}}<br>%{{y:.1f}}<extra></extra>"), 1, c)
        fig.update_xaxes(title_text=xlabel, row=1, col=c)
    fig.add_hline(y=rows[0]["T_max"], line=dict(color=TRIP, dash="dash", width=1), row=1, col=2)
    return style(fig, 380)
