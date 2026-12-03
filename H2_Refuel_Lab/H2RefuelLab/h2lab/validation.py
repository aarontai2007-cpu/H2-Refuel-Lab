"""Validation checks for the hydrogen tank model."""
from dataclasses import replace

import numpy as np

from .eos import get_eos
from .model import Params, simulate
from .vehicles import C_TO_K, Station


def conservation(r):
    rm, rg, rt = r.residuals()
    return dict(mass=float(np.abs(rm).max()), gas_energy=float(np.abs(rg).max()),
                total_energy=float(np.abs(rt).max()))


def adiabatic_fill_ideal():
    """Ideal gas, insulated, from near vacuum: T_final -> k * T_in exactly (k = cp/cv)."""
    from .eos import CP_H2, CV_H2
    st = Station(T_precool=-40 + C_TO_K)
    p = Params(eos="ideal", P0=0.02e6, T0=233.15, heat_transfer=False, trip_on_limit=False,
               control="manual", opening=1.0, station=st, soc_target=0.6)
    r = simulate(p)
    m0, m2 = r.y[0][0], r.y[0][-1]
    # exact: m2 cv T2 = m0 cv T0 + (m2 - m0) cp T_in
    T_exact = (m0 * CV_H2 * p.T0 + (m2 - m0) * CP_H2 * st.T_precool) / (m2 * CV_H2)
    return dict(T_sim=float(r.a["T"][-1]), T_exact=float(T_exact),
                k_Tin=float(CP_H2 / CV_H2 * st.T_precool), err=float(abs(r.a["T"][-1] - T_exact)))


def adiabatic_blowdown_isentropic(eos_key="coolprop"):
    """Real gas, insulated blowdown: the gas left in the tank expands isentropically,
    so its entropy must stay constant. The model never uses entropy, so this is an
    independent check of the real-gas energy balance."""
    p = Params(mode="defuel", eos=eos_key, P0=70e6, heat_transfer=False, trip_on_limit=False,
               control="manual", opening=1.0, P_end_defuel=5e6)
    r = simulate(p)
    eos = get_eos(eos_key)
    s = np.array([eos.s(rho, T) for rho, T in zip(r.a["rho"], r.a["T"])])
    return dict(T1=float(r.a["T"][0]), T2=float(r.a["T"][-1]), P2=float(r.a["P"][-1]),
                s_drift=float(np.abs(s - s[0]).max()), s_scale=float(abs(s[0])), r=r)


def eos_accuracy(P=70e6, T=288.15):
    ref = get_eos("coolprop").rho_PT(P, T)
    out = {}
    for k in ["ideal", "coolprop"]:
        rho = get_eos(k).rho_PT(P, T)
        out[k] = dict(rho=rho, err_pct=100 * (rho - ref) / ref)
    return out


def tolerance_study(base: Params = None, tols=(1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9)):
    base = base or Params(control="ramp", ramp_rate=25e6 / 60)
    rows = []
    for tol in tols:
        r = simulate(replace(base, rtol=tol, atol=tol * 1e-2))
        rows.append(dict(rtol=tol, t_end=r.t_end_process, T_peak=float(r.T_C.max()),
                         m_end=float(r.y[0][-1]), res=conservation(r)["total_energy"]))
    return rows
