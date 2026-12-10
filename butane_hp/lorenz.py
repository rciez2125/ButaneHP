"""Lorenz COP for the gliding source and sink streams.

COP_Lorenz = T_hm / (T_hm - T_cm), where each mean is the entropic (thermodynamic)
mean temperature of the external stream over the heat it exchanges with the heat pump:
    T_m = Q / integral(dQ / T)

Source: the steam/CO2 condensation path from inlet to evaporator outlet (Q_evap).
Sink:   the feedwater heated by the heat pump (condenser + butane subcooler): from the
        temperature it leaves the gas cooler/mixer to saturation at T_sink, then boiling.
        Gas-cooler heat is excluded: it is not delivered by the heat pump.

Two variants:
  "streams": the external stream temperatures (reversible limit, no approach)
  "pinched": source shifted down by dT_pinch_evap, sink up by dT_pinch_cond, which is the
             reversible cycle that respects the same pinches as the model.
"""
import numpy as np
from CoolProp.CoolProp import PropsSI

C2K = 273.15


def _trapz(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def entropic_mean_T(Q, T, shift=0.0):
    """Mean temperature Q_total / integral(dQ/(T+shift)) for a T-Q curve (Q monotonic)."""
    Q, T = np.asarray(Q, float), np.asarray(T, float) + shift
    o = np.argsort(Q)
    Q, T = Q[o], T[o]
    Qtot = Q[-1] - Q[0]
    if Qtot <= 0:
        return float(T[0])
    return Qtot / _trapz(1.0 / T, Q)


def water_sink_curve(T_feed, T_sink, P_fw=2e5, n=80):
    """T-Q curve per kg of water: liquid from T_feed to saturation at T_sink, then boiling."""
    h_sat_l = PropsSI("H", "T", T_sink, "Q", 0, "Water")
    h_sat_v = PropsSI("H", "T", T_sink, "Q", 1, "Water")
    T_sens = np.linspace(T_feed, T_sink, n) if T_feed < T_sink - 1e-6 else np.array([T_sink])
    P_liq = max(P_fw, PropsSI("P", "T", T_sink, "Q", 0, "Water") * 1.01)
    h_sens = np.array([PropsSI("H", "T", T, "P", P_liq, "Water") for T in T_sens[:-1]] + [h_sat_l])
    Q = np.concatenate([h_sens - h_sens[0], [h_sat_v - h_sens[0]]])
    T = np.concatenate([T_sens, [T_sink]])
    return Q, T


def lorenz_cops(result, T_sink, dT_pinch_evap, dT_pinch_cond):
    """Lorenz COPs for a run_heat_pump() result (isothermal/steam sink)."""
    path = result["source_path"]
    T_feed = result.get("T_fw_mix_C", T_sink - C2K) + C2K   # None feedwater -> saturated feed
    Qw, Tw = water_sink_curve(T_feed, T_sink)

    out = {}
    for tag, s_src, s_snk in (("streams", 0.0, 0.0),
                              ("pinched", -dT_pinch_evap, +dT_pinch_cond)):
        Tcm = entropic_mean_T(path["Q"], path["T"], s_src)
        Thm = entropic_mean_T(Qw, Tw, s_snk)
        out["T_source_mean_%s_C" % tag] = Tcm - C2K
        out["T_sink_mean_%s_C" % tag] = Thm - C2K
        out["COP_lorenz_%s" % tag] = Thm / (Thm - Tcm)
    out["T_feed_C"] = T_feed - C2K
    out["eff_vs_lorenz_streams"] = result["COP"] / out["COP_lorenz_streams"]
    out["eff_vs_lorenz_pinched"] = result["COP"] / out["COP_lorenz_pinched"]
    return out
