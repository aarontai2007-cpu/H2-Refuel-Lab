"""Online tank identification from noisy station sensors (recursive least squares).

A station that cannot talk to the car still needs to know how big the tank is.
During the fill it measures the gas pressure P, gas temperature T and the
cumulative dispensed mass M_in(t) (Coriolis meter). Mass conservation gives

    m0 + M_in(t) = V * rho(P(t), T(t))        ->     M_in(t) = V * rho(t) - m0

which is LINEAR in the two unknowns (tank volume V, initial mass m0). Recursive
least squares updates both estimates every sample, with a covariance that shows
how confident the estimate is. The capacity estimate is V * rho_ref (100% SOC).
"""
from dataclasses import dataclass

import numpy as np

from .eos import RHO_REF_H70, get_eos


@dataclass
class SysIdResult:
    t: np.ndarray
    V_est: np.ndarray        # [m^3]
    V_sigma: np.ndarray      # 1-sigma uncertainty [m^3]
    m0_est: np.ndarray       # [kg]
    cap_est: np.ndarray      # estimated 100%-SOC capacity [kg]
    soc_est: np.ndarray      # estimated SOC from the identified model
    P_meas: np.ndarray
    T_meas: np.ndarray
    Min_meas: np.ndarray
    V_true: float
    m0_true: float
    cap_true: float


def identify_tank(res, sigma_P=0.1e6, sigma_T=0.5, sigma_mdot=0.005, seed=7) -> SysIdResult:
    rng = np.random.default_rng(seed)
    eos = get_eos("coolprop")
    t = res.t
    P_meas = res.a["P"] + rng.normal(0, sigma_P, t.size)
    T_meas = res.a["T_meas"] + rng.normal(0, sigma_T, t.size)
    Min_true = res.y[6]           # IX["Min"]
    Min_meas = Min_true * (1 + rng.normal(0, sigma_mdot, t.size))
    rho_meas = np.array([eos.rho_PT(max(P, 1e5), T) for P, T in zip(P_meas, T_meas)])

    theta = np.array([0.1, 0.5])              # initial guess: 100 L, 0.5 kg
    Pc = np.diag([1.0, 100.0])                # large initial covariance (we know little)
    noise_var = (0.01) ** 2                   # measurement-noise variance of M_in [kg^2]
    V_est, V_sig, m0_est = [], [], []
    for k in range(t.size):
        phi = np.array([rho_meas[k], -1.0])
        y = Min_meas[k]
        K = Pc @ phi / (noise_var + phi @ Pc @ phi)
        theta = theta + K * (y - phi @ theta)
        Pc = Pc - np.outer(K, phi) @ Pc
        V_est.append(theta[0]); V_sig.append(np.sqrt(max(Pc[0, 0], 0)) * 1.0); m0_est.append(theta[1])
    V_est, V_sig, m0_est = map(np.array, (V_est, V_sig, m0_est))
    soc_est = (m0_est + Min_meas) / (np.maximum(V_est, 1e-6) * RHO_REF_H70)
    V_true = res.params.vehicle.V
    return SysIdResult(t=t, V_est=V_est, V_sigma=V_sig, m0_est=m0_est, cap_est=V_est * RHO_REF_H70,
                       soc_est=soc_est, P_meas=P_meas, T_meas=T_meas, Min_meas=Min_meas,
                       V_true=V_true, m0_true=float(res.y[0][0]), cap_true=V_true * RHO_REF_H70)
