"""Steam/CO2 heat source (DAC desorption off-gas).

Ideal-gas mixture, CO2 treated as non-condensable and insoluble. As water
condenses, its partial pressure (and so the dew point) falls, so the source
temperature glides down. Condensate is assumed to travel with the gas and is
cooled to the outlet temperature (its sensible heat is small).

All extensive quantities are per mol of *inlet* gas unless stated otherwise.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import properties as pr


@dataclass
class SteamCO2Source:
    P: float = 101325.0             # total pressure [Pa]
    y_H2O: float = 0.9              # inlet water mole fraction
    T_in: Optional[float] = None    # inlet temperature [K]; None -> saturated (dew point)

    @property
    def T_dew(self):
        return dew_point(self.P, self.y_H2O)

    @property
    def T_inlet(self):
        T = self.T_dew if self.T_in is None else self.T_in
        if T < self.T_dew - 1e-6:
            raise ValueError("Source inlet is below its dew point (already partly condensed).")
        return T

    @property
    def kg_CO2_per_mol(self):
        return (1 - self.y_H2O) * pr.M_CO2

    @property
    def steam_to_CO2_mass_ratio(self):
        return self.y_H2O * pr.M_H2O / ((1 - self.y_H2O) * pr.M_CO2)


def dew_point(P, y_H2O):
    return pr.tsat_water(y_H2O * P)


def y_from_mass_ratio(r):
    """Water mole fraction from a steam:CO2 mass ratio (kg H2O / kg CO2)."""
    nw, nc = r / pr.M_H2O, 1 / pr.M_CO2
    return nw / (nw + nc)


def _enthalpy(src, f, T=None, f_drained=0.0):
    """Stream enthalpy [J/mol inlet] at condensed fraction f (on the saturation path),
    or at the inlet state if f == 0 and T is given above the dew point.
    Condensate formed before f_drained has been drained off and is not counted."""
    y = src.y_H2O
    n_c = 1 - y
    n_w_tot = y
    n_w_vap = y * (1 - f)
    if T is None:  # on saturation path
        y_v = n_w_vap / (n_w_vap + n_c)
        T = pr.tsat_water(y_v * src.P)
        h_v = pr.h_water_vap_molar(T)
    else:          # superheated vapor at inlet composition
        h_v = pr.h_water_vap_molar(T, y * src.P)
    n_w_liq = n_w_tot * (1 - f_drained) - n_w_vap
    H = n_c * pr.h_co2_molar(T) + n_w_vap * h_v
    if n_w_liq > 0:
        H += n_w_liq * pr.h_water_liq_molar(T)
    return T, H


def f_cond_from_T_out(src, T_out):
    """Fraction of inlet water condensed when the stream is cooled (saturated) to T_out."""
    if T_out >= src.T_dew:
        return 0.0
    y_v = pr.psat_water(T_out) / src.P
    n_c = 1 - src.y_H2O
    n_w_vap = y_v / (1 - y_v) * n_c
    return 1 - n_w_vap / src.y_H2O


def condensation_path(src, f_cond, n=40):
    """T-Q curve of the source as it cools from T_in and condenses to f_cond.

    Returns dict of arrays (hot end first): f, T [K], Q [J/mol inlet, cumulative heat released].
    """
    if not 0 <= f_cond < 1:
        raise ValueError("f_cond must be in [0, 1)")
    T_in = src.T_inlet
    _, H_in = (_enthalpy(src, 0.0, T_in) if T_in > src.T_dew + 1e-9 else _enthalpy(src, 0.0))
    fs, Ts, Hs = [0.0], [T_in], [H_in]
    if T_in > src.T_dew + 1e-9:  # desuperheating section
        for T in np.linspace(T_in, src.T_dew, 6)[1:-1]:
            fs.append(0.0); Ts.append(T); Hs.append(_enthalpy(src, 0.0, T)[1])
    # Spacing denser toward high f, where T drops fastest.
    for f in f_cond * (1 - (1 - np.linspace(0, 1, n)) ** 2):
        T, H = _enthalpy(src, f)
        fs.append(f); Ts.append(T); Hs.append(H)
    Hs = np.array(Hs)
    return dict(f=np.array(fs), T=np.array(Ts), Q=H_in - Hs)


def cooling_curve(src, f_start, f_end, n=60):
    """T-Q curve for further cooling of the (saturated) source gas from f_start to f_end,
    e.g. in a gas cooler after the evaporator. Condensate from upstream (f < f_start)
    is assumed drained. Returns arrays f, T [K], Q [J/mol inlet] (Q = 0 at f_start)."""
    fs = f_start + (f_end - f_start) * (1 - (1 - np.linspace(0, 1, n)) ** 2)
    TH = [_enthalpy(src, f, f_drained=f_start) for f in fs]
    T = np.array([t for t, _ in TH])
    H = np.array([h for _, h in TH])
    return dict(f=fs, T=T, Q=H[0] - H)
