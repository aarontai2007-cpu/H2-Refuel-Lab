"""Equations of state for hydrogen.

Every model answers the same questions, so the solver can swap them freely:
    state(rho, u) -> (T, P)       recover temperature and pressure from the
                                   conserved variables (density, specific internal energy)
    u(rho, T), h(rho, T)           specific internal energy and enthalpy [J/kg]
    rho_PT(P, T)                   density from pressure and temperature [kg/m^3]
    s(rho, T)                      specific entropy [J/kg-K]

Each model is internally consistent (h = u + P/rho), so energy is conserved
exactly no matter which one is used. Reference states differ between models,
which is fine because only differences in u, h and s are used.
"""
from __future__ import annotations

import math

R_H2 = 4124.2      # specific gas constant of hydrogen [J/kg-K]
CV_H2 = 10180.0    # cv of normal hydrogen near 300 K [J/kg-K]
CP_H2 = CV_H2 + R_H2
B_AN = 7.691e-3    # Abel-Noble covolume for hydrogen [m^3/kg]

try:
    from CoolProp import CoolProp as _CP
    HAVE_COOLPROP = True
except Exception:          # pragma: no cover - CoolProp missing
    HAVE_COOLPROP = False


class IdealGas:
    """P = rho R T, u = cv T. Fine at low pressure; badly wrong at 70 MPa."""
    key, name = "ideal", "Ideal gas"
    short = "Ideal"

    def state(self, rho, u):
        T = u / CV_H2
        return T, rho * R_H2 * T

    def u(self, rho, T):
        return CV_H2 * T

    def h(self, rho, T):
        return CP_H2 * T

    def rho_PT(self, P, T):
        return P / (R_H2 * T)

    def s(self, rho, T):
        return CV_H2 * math.log(T) - R_H2 * math.log(rho)


class AbelNoble:
    """P = rho R T / (1 - b rho), u = cv T.

    The covolume b accounts for the finite size of the molecules. It is the
    standard simplified real-gas model in hydrogen safety and refueling studies.
    """
    key, name = "abel_noble", "Abel–Noble"
    short = "Abel–Noble"

    def state(self, rho, u):
        T = u / CV_H2
        return T, rho * R_H2 * T / (1 - B_AN * rho)

    def u(self, rho, T):
        return CV_H2 * T

    def h(self, rho, T):
        return CV_H2 * T + R_H2 * T / (1 - B_AN * rho)     # h = u + P/rho

    def rho_PT(self, P, T):
        return P / (R_H2 * T + B_AN * P)

    def s(self, rho, T):
        return CV_H2 * math.log(T) + R_H2 * math.log(1 / rho - B_AN)


class CoolPropH2:
    """Helmholtz-energy reference equation of state for normal hydrogen
    (Leachman et al. 2009), evaluated through CoolProp. Treated as the 'truth'."""
    key, name = "coolprop", "Real gas (CoolProp)"
    short = "CoolProp"

    def __init__(self):
        if not HAVE_COOLPROP:
            raise RuntimeError("CoolProp is not installed")
        self._as = _CP.AbstractState("HEOS", "Hydrogen")

    def state(self, rho, u):
        self._as.update(_CP.DmassUmass_INPUTS, rho, u)
        return self._as.T(), self._as.p()

    def _rhoT(self, rho, T):
        self._as.update(_CP.DmassT_INPUTS, rho, T)
        return self._as

    def u(self, rho, T):
        return self._rhoT(rho, T).umass()

    def h(self, rho, T):
        return self._rhoT(rho, T).hmass()

    def rho_PT(self, P, T):
        self._as.update(_CP.PT_INPUTS, P, T)
        return self._as.rhomass()

    def s(self, rho, T):
        return self._rhoT(rho, T).smass()

    def Z(self, P, T):
        self._as.update(_CP.PT_INPUTS, P, T)
        return self._as.compressibility_factor()


def get_eos(key: str):
    if key == "ideal":
        return IdealGas()
    if key == "abel_noble":
        return AbelNoble()
    if key == "coolprop":
        return CoolPropH2() if HAVE_COOLPROP else AbelNoble()
    raise ValueError(key)


# Models offered in the app. (Abel-Noble stays in this file only as an internal fallback
# for machines without CoolProp.)
EOS_CHOICES = {"coolprop": "Real gas (CoolProp, NIST-grade)",
               "ideal": "Ideal gas"}

# SOC reference density: hydrogen at 70 MPa and 15 °C (SAE J2601 definition)
RHO_REF_H70 = CoolPropH2().rho_PT(70e6, 288.15) if HAVE_COOLPROP else 40.17
