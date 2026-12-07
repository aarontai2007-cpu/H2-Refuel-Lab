"""Real-world presets: vehicles, station, and SAE J2601 limits.

Vehicle data:
  Toyota Mirai (2nd gen, 2021+): three Type IV tanks holding 5.6 kg of hydrogen at
  70 MPa nominal working pressure (Toyota press release, 30 Nov 2020). The internal
  volume follows from 5.6 kg divided by the reference density at 70 MPa and 15 °C.

SAE J2601 fueling limits (light-duty, H70):
  max gas temperature 85 °C, max pressure 87.5 MPa (125% of NWP), precooled hydrogen
  at -40 °C to -33 °C, fueling time target about 3 minutes, and 100% state of charge
  defined as the density at NWP and 15 °C.

Wall: two lumped layers for a Type IV tank, a thin polymer liner that exchanges heat with
the gas quickly, and the thick carbon-fiber shell behind it that soaks heat up more slowly.
Their heat capacities and conductances are engineering estimates (HDPE liner ~5 mm,
composite ~25 mm), chosen so a standard -40 °C, 3-minute fill ends in the 70-80 °C range
reported for J2601 fills.
"""
from dataclasses import dataclass
import math

from .eos import RHO_REF_H70

C_TO_K = 273.15
T_MAX_J2601 = 85 + C_TO_K       # [K]
T_MIN_J2601 = -40 + C_TO_K      # [K] (also the liner's lower material limit)
P_MAX_J2601 = 87.5e6            # [Pa]
WARN_P_FRAC = 0.98     # warning band starts at 98% of the pressure limit
NWP_H70 = 70e6                  # [Pa]


@dataclass(frozen=True)
class Vehicle:
    name: str
    capacity_kg: float          # usable H2 at 100% SOC
    n_tanks: int
    nwp: float = NWP_H70        # nominal working pressure [Pa]
    liner_c_per_area: float = 8_000.0   # polymer liner heat capacity per inner area [J/m^2-K]
    shell_c_per_area: float = 35_000.0  # carbon-fiber shell heat capacity per area [J/m^2-K]
    g_liner_shell: float = 60.0         # liner-to-shell conductance per area [W/m^2-K]
    ua_outside_per_area: float = 4.0    # shell-to-ambient conductance per area [W/m^2-K]

    @property
    def V(self) -> float:
        """Total internal volume [m^3] = capacity / reference density."""
        return self.capacity_kg / RHO_REF_H70

    @property
    def area_inner(self) -> float:
        """Inner surface area [m^2], tanks approximated as cylinders with L = 3D."""
        v = self.V / self.n_tanks
        d = (4 * v / (3 * math.pi)) ** (1 / 3)
        return self.n_tanks * (math.pi * d * 3 * d + 2 * math.pi * d ** 2 / 4)

    @property
    def C_liner(self) -> float:
        return self.liner_c_per_area * self.area_inner

    @property
    def C_shell(self) -> float:
        return self.shell_c_per_area * self.area_inner

    @property
    def G_ls(self) -> float:
        return self.g_liner_shell * self.area_inner

    @property
    def UA_out(self) -> float:
        return self.ua_outside_per_area * self.area_inner


VEHICLES = {
    "mirai": Vehicle("Toyota Mirai (2nd gen)", capacity_kg=5.6, n_tanks=3),
    "mirai1": Vehicle("Toyota Mirai (1st gen)", capacity_kg=4.6, n_tanks=2),
    "nexo": Vehicle("Hyundai Nexo (1st gen)", capacity_kg=6.33, n_tanks=3),     # Hyundai: 6.33 kg, 156.6 L, 3 tanks
    "custom": Vehicle("Custom tank system", capacity_kg=5.0, n_tanks=2),
}


def vehicle_from_ui(key: str, custom_kg: float = 5.0, custom_tanks: int = 2) -> Vehicle:
    """A preset, or a custom tank system sized from its hydrogen capacity and number of tanks."""
    if key == "custom":
        return Vehicle(f"Custom ({custom_kg:g} kg in {int(custom_tanks)} tanks)", capacity_kg=float(custom_kg),
                       n_tanks=int(custom_tanks))
    return VEHICLES[key]


@dataclass(frozen=True)
class Station:
    name: str = "H70-T40 station (SAE J2601 type)"
    P_supply: float = 90e6              # storage bank / compressor discharge pressure [Pa]
    T_precool: float = -40 + C_TO_K     # dispenser outlet temperature [K]
    CdA: float = 1.4e-6                 # effective flow area of dispenser valve + hose + nozzle [m^2]
    carnot_fraction: float = 0.40       # precooler efficiency relative to Carnot
