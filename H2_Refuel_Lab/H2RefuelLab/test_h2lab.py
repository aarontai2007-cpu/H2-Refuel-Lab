"""Regression tests for H2 Refuel Lab. Run:  python -m pytest -q test_h2lab.py"""
from h2lab.missions import MISSION_BY_KEY, MISSIONS
from h2lab.model import INLETS, Fault, default_params, simulate
from h2lab.scenario import params_from_ui
from h2lab.validation import adiabatic_fill_ideal, conservation, eos_accuracy


def test_adiabatic_fill_matches_exact_solution():
    assert adiabatic_fill_ideal()["err"] < 1e-6


def test_real_gas_density_matches_j2601_and_ideal_gas_is_far_off():
    acc = eos_accuracy()
    assert abs(acc["coolprop"]["rho"] - 40.2) < 0.1
    assert acc["ideal"]["err_pct"] > 40


def test_conservation_every_inlet_and_fault():
    cases = [dict(inlet=k) for k in INLETS] + [
        dict(faults=[Fault("leak", 5, 0.2e-3)]), dict(faults=[Fault("filter_clog", 30, 0.35)]),
        dict(faults=[Fault("comm_loss", 20)], control="adaptive"), dict(prv=True, prv_set=80e6),
        dict(mode="defuel", P0=70e6, control="manual", opening=0.4)]
    for kw in cases:
        res = conservation(simulate(default_params(**kw), n_out=120))
        assert max(res.values()) < 1e-9, (kw, res)


def test_every_mission_is_winnable():
    winning = {"standard": {}, "three_min": dict(ramp_rate=35), "degraded": dict(control="adaptive"),
               "heatwave": dict(control="adaptive", T_setpoint_C=83), "green": dict(precool_C=-25),
               "drift": dict(T_setpoint_C=65), "defuel": dict(opening_pct=40), "inlet": dict(inlet="tilted"),
               "leak": dict(ramp_rate=40), "comm": dict(fallback_rate=25)}
    assert set(winning) == {m.key for m in MISSIONS}
    for k, tweak in winning.items():
        m = MISSION_BY_KEY[k]
        r = simulate(params_from_ui(dict(m.values, **tweak)), n_out=150)
        assert m.score(r).passed, k
