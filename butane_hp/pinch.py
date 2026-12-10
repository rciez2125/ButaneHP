"""Pinch-point placement of evaporating and condensing temperatures."""
import numpy as np
from scipy.optimize import brentq
from CoolProp.CoolProp import PropsSI

from . import properties as pr
from .cycle import solve_cycle, T_COND_MAX


def T_evap_from_source_curve(T_src, dT_pinch):
    """Butane evaporates isothermally, so T_evap = min source T - pinch (the cold end)."""
    return float(np.min(T_src)) - dT_pinch


def condenser_min_dT(cyc, T_w_in, T_w_out, P_w=5e5, n=40):
    """Min hot-cold dT in a counterflow condenser with a sensible water sink."""
    h2, h3, p_c = cyc.states[2]["h"], cyc.states[3]["h"], cyc.p_cond
    hw_in = PropsSI("H", "T", T_w_in, "P", P_w, "Water")
    hw_out = PropsSI("H", "T", T_w_out, "P", P_w, "Water")
    # Include the butane dew point explicitly; it is usually the pinch.
    h_dew = pr.bu("H", "P", p_c, "Q", 1)
    fr = np.unique(np.concatenate([np.linspace(0, 1, n), [(h_dew - h3) / (h2 - h3)]]))
    fr = fr[(fr >= 0) & (fr <= 1)]
    T_b = np.array([pr.bu("T", "P", p_c, "H", h3 + x * (h2 - h3)) for x in fr])
    T_w = np.array([PropsSI("T", "P", P_w, "H", hw_in + x * (hw_out - hw_in), "Water") for x in fr])
    return float(np.min(T_b - T_w))


def auto_subcool(T_cond, T_w_in, dT_pinch):
    """Subcool the liquid down to T_w_in + pinch (uses the cold water inlet fully)."""
    return max(0.0, T_cond - (T_w_in + dT_pinch) - 0.01)


def T_cond_for_sensible_sink(T_evap, T_w_in, T_w_out, dT_pinch, cycle_kw, subcool_auto=False):
    """Lowest T_cond whose condenser profile respects the pinch. Returns (T_cond, subcool)."""
    def kw(Tc):
        if subcool_auto:
            return dict(cycle_kw, subcool=auto_subcool(Tc, T_w_in, dT_pinch))
        return cycle_kw

    def g(Tc):
        return condenser_min_dT(solve_cycle(T_evap, Tc, **kw(Tc)), T_w_in, T_w_out) - dT_pinch
    # Desuperheating can heat the water above T_cond, so search from the water inlet.
    lo = max(T_w_in, T_evap) + 0.5
    Tc = brentq(g, lo, T_COND_MAX - 0.1, xtol=0.01)
    return Tc, kw(Tc).get("subcool", 0.0)
