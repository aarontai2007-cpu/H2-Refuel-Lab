"""Turns the app's control-panel values (UI units) into model Params."""
from dataclasses import replace

from .model import FAULT_LABELS, Fault, Params
from .vehicles import C_TO_K, VEHICLES, Station, vehicle_from_ui

FAULT_BY_LABEL = {v: k for k, v in FAULT_LABELS.items()}
FILL_FAULTS = ["None"] + list(FAULT_LABELS.values())
DEFUEL_FAULTS = ["None", FAULT_LABELS["valve_stuck_open"], FAULT_LABELS["valve_closure"], FAULT_LABELS["sensor_bias"],
                 FAULT_LABELS["leak"], FAULT_LABELS["filter_clog"]]

# what the fault's number means, per fault kind: (label, unit, min, max, default)
FAULT_VALUE = {
    "supply_drop": ("New supply pressure", "MPa", 30.0, 85.0, 60.0),
    "sensor_bias": ("Sensor reads low by", "°C", 2.0, 30.0, 15.0),
    "leak": ("Crack diameter", "mm", 0.05, 0.6, 0.2),
    "filter_clog": ("Filter flow area left", "%", 10.0, 90.0, 35.0),
}


def params_from_ui(v: dict) -> Params:
    fill = v["mode"] == "Refuel"
    st = Station(P_supply=v["P_supply_MPa"] * 1e6, T_precool=v["precool_C"] + C_TO_K)
    faults = []
    kind = FAULT_BY_LABEL.get(v.get("fault", "None"))
    if kind:
        val = v.get("fault_value", 0.0)
        if kind == "supply_drop":
            val = val * 1e6
        elif kind == "leak":
            val = val * 1e-3
        elif kind == "filter_clog":
            val = val / 100
        faults.append(Fault(kind, float(v["fault_time"]), float(val)))
    control = v["control"]
    if not fill and control == "ramp":
        control = "manual"
    return Params(
        mode="fill" if fill else "defuel", eos=v["eos"], vehicle=vehicle_from_ui(v["vehicle"], v.get("custom_kg", 5.0), v.get("custom_tanks", 2)), station=st,
        T_amb=v["T_amb_C"] + C_TO_K, P0=v["P0_MPa"] * 1e6, control=control,
        opening=v["opening_pct"] / 100, ramp_rate=v["ramp_rate"] * 1e6 / 60,
        T_setpoint=v["T_setpoint_C"] + C_TO_K, T_setpoint_low=v["T_setpoint_low_C"] + C_TO_K,
        soc_target=v["soc_target_pct"] / 100, T_max=v["T_max_C"] + C_TO_K, T_min=v["T_min_C"] + C_TO_K,
        P_max=v["P_max_MPa"] * 1e6, soak_time=v["soak_min"] * 60.0, faults=faults,
        valve_type=v.get("valve_type", "linear"), inlet=v.get("inlet", "axial"), prv=bool(v.get("prv", False)),
        prv_set=v.get("prv_set_MPa", 85.0) * 1e6, fallback_rate=v.get("fallback_rate", 10.0) * 1e6 / 60,
        chill_cap=v.get("chill_kW", 100.0) * 1e3, mdot_max=v.get("mdot_max_gps", 100.0) / 1e3,
    )


def without_fault(p: Params) -> Params:
    return replace(p, faults=[])
