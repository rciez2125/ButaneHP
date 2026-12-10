import numpy as np
import pytest

from butane_hp import (C2K, CompressorModel, HPInputs, SteamCO2Source, condensation_path,
                       dew_point, run_heat_pump, solve_cycle)
from butane_hp.pinch import T_cond_for_sensible_sink


@pytest.mark.parametrize("y,T", [(1.0, 100.0), (0.9, 97.0), (0.8, 93.8), (0.7, 90.3), (0.5, 81.6)])
def test_dew_points_1atm(y, T):
    assert dew_point(101325, y) - C2K == pytest.approx(T, abs=0.1)


@pytest.mark.parametrize("f,T", [(0.5, 94.4), (0.8, 88.0), (0.95, 70.2)])
def test_condensation_path(f, T):
    path = condensation_path(SteamCO2Source(y_H2O=0.9), f)
    assert path["T"][-1] - C2K == pytest.approx(T, abs=0.1)
    assert (path["Q"][1:] >= path["Q"][:-1]).all()


def test_energy_balance_and_no_flags():
    r = run_heat_pump(HPInputs())
    c = r["cycle"]
    assert abs(c.energy_balance_error) < 1e-6 * c.q_cond
    # electric input covers compression enthalpy rise + motor/inverter losses
    assert c.w_el >= c.states[2]["h"] - c.states[1]["h"]
    assert r["Q_cond_W"] == pytest.approx(r["Q_evap_W"] + r["m_ref_kg_s"] * (c.states[2]["h"] - c.states[1]["h"]))
    assert r["flags"] == ""


def test_saturated_compression_is_wet():
    """Butane needs suction superheat: compressing saturated vapor goes wet."""
    c = solve_cycle(78 + C2K, 120 + C2K, superheat=0)
    assert any("wet" in f for f in c.flags)


def test_trends():
    base = run_heat_pump(HPInputs())["COP"]
    # hotter source (more steam) -> higher COP
    assert run_heat_pump(HPInputs(source=SteamCO2Source(y_H2O=0.95)))["COP"] > base
    # more condensation (colder source outlet) -> lower COP
    assert run_heat_pump(HPInputs(f_cond=0.9))["COP"] < base
    # hotter sink -> lower COP
    assert run_heat_pump(HPInputs(T_sink=120 + C2K))["COP"] < base
    # larger pinch -> lower COP
    assert run_heat_pump(HPInputs(dT_pinch_evap=15))["COP"] < base


def test_verdnik_benchmark():
    """Verdnik & Rieberer (2021): source water 60->55 C, sink 80->110 C, 20 K SH -> COP 4.42.
    With 3 K pinches and full use of condenser subcooling the model gives ~4.2."""
    pinch = 3.0
    Te = 55 + C2K - pinch
    Tc, sc = T_cond_for_sensible_sink(Te, 80 + C2K, 110 + C2K, pinch,
                                      dict(superheat=20), subcool_auto=True)
    cop = solve_cycle(Te, Tc, superheat=20, subcool=sc).COP
    assert cop == pytest.approx(4.42, rel=0.10)


# ---------------- feedwater preheating ----------------
from butane_hp import Feedwater  # noqa: E402

FW_CASES = {
    "none": Feedwater(gas_cooler=False, subcooler=False),
    "sub_after_ihx": Feedwater(gas_cooler=False, subcooler_before_ihx=False),
    "sub_before_ihx": Feedwater(gas_cooler=False),
    "both": Feedwater(),
}


@pytest.mark.parametrize("name", FW_CASES)
@pytest.mark.parametrize("y", [0.7, 0.9])
def test_feedwater_balances(name, y):
    r = run_heat_pump(HPInputs(source=SteamCO2Source(y_H2O=y), feedwater=FW_CASES[name]))
    assert abs(r["water_balance_error_W"]) < 1e-5 * r["Q_cond_W"]
    assert r["feedwater_m_ref_mismatch"] < 1e-4
    assert abs(r["energy_balance_error_W"]) < 1e-6 * r["Q_cond_W"]
    assert r["T_fw_to_condenser_C"] <= 110 + 1e-6
    assert r["flags"] == ""


def test_feedwater_ordering():
    def kwh(fw):
        return run_heat_pump(HPInputs(feedwater=fw))["kWh_per_t_steam"]
    sat = kwh(None)                       # idealized: feed already saturated at 110 C
    none, after, before = (kwh(FW_CASES[k]) for k in ("none", "sub_after_ihx", "sub_before_ihx"))
    assert none > after > before
    # Subcooling the 120 C liquid can heat the feed all the way to 110 C, which makes the
    # specific electricity equal to the saturated-feed case.
    assert before == pytest.approx(sat, rel=1e-4)


def test_subcooler_raises_cop():
    base = run_heat_pump(HPInputs(feedwater=FW_CASES["none"]))
    sub = run_heat_pump(HPInputs(feedwater=FW_CASES["sub_before_ihx"]))
    assert sub["COP"] > base["COP"]
    assert sub["P_el_W"] < base["P_el_W"]  # same source heat, less butane flashing


# ---------------- Lorenz COP ----------------
from butane_hp.lorenz import entropic_mean_T, lorenz_cops  # noqa: E402


def test_entropic_mean_isothermal_and_linear():
    assert entropic_mean_T([0, 1], [350, 350]) == pytest.approx(350)
    # linear T-Q (constant cp): log-mean temperature
    T1, T2 = 300.0, 400.0
    Q = np.linspace(0, 1, 2001)
    assert entropic_mean_T(Q, T1 + (T2 - T1) * Q) == pytest.approx((T2 - T1) / np.log(T2 / T1), rel=1e-6)


@pytest.mark.parametrize("fw", [None, Feedwater()])
def test_lorenz_bounds(fw):
    inp = HPInputs(feedwater=fw)
    r = run_heat_pump(inp)
    L = lorenz_cops(r, inp.T_sink, inp.dT_pinch_evap, inp.dT_pinch_cond)
    # streams >= pinch-shifted >= Carnot at the refrigerant temperatures > real cycle
    assert L["COP_lorenz_streams"] > L["COP_lorenz_pinched"] > r["COP_carnot"] > r["COP"]
    assert r["T_source_out_C"] < L["T_source_mean_streams_C"] < r["T_source_in_C"]
