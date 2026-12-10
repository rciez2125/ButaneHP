"""Feedwater preheating for the steam-generating condenser.

Feedwater = recovered condensate (from the source) + makeup water. Steam produced
equals feedwater flow; makeup covers whatever condensate cannot.

Feedwater train (cold to hot):
  makeup water --[gas cooler]--> mix with condensate --[butane subcooler]--> condenser
  (condenser: sensible economizer up to T_sink, then boiling)

- Gas cooler: the source gas leaving the evaporator (CO2 + remaining water vapor, still at
  T_source_out) is cooled further against cold makeup water, condensing more water.
  No compressor work is needed.
- Butane subcooler: the butane liquid leaving the IHX is cooled against feedwater before
  the expansion valve. This also raises the cycle COP, because each kg of butane then picks
  up more heat in the evaporator.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
from CoolProp.CoolProp import PropsSI

from . import properties as pr
from .source import _enthalpy, cooling_curve, f_cond_from_T_out

C2K = 273.15


@dataclass
class Feedwater:
    T_makeup: float = 20 + C2K
    T_condensate: Optional[float] = None   # None -> condensate leaves at the gas temperature
    gas_cooler: bool = True
    subcooler: bool = True
    subcooler_before_ihx: bool = True      # True: 120 C liquid (feed can reach T_sink); False: after IHX
    dT_pinch: float = 10.0                 # pinch for both preheaters
    P_fw: float = 2e5                      # feedwater pressure (liquid) [Pa]


def max_counterflow_duty(Qh, Th, Qc, Tc, dT_pinch, n=80):
    """Largest duty of a counterflow exchanger respecting the pinch.

    Hot stream:  T_h(Q) on (Qh, Th), Qh measured from the hot inlet (Th decreasing).
    Cold stream: T_c(Q) on (Qc, Tc), Qc measured from the cold inlet (Tc increasing).
    """
    Qmax = min(Qh[-1], Qc[-1])
    if Qmax <= 0:
        return 0.0

    def min_dT(Q):
        q = np.linspace(0, Q, n)
        return np.min(np.interp(q, Qh, Th) - np.interp(Q - q, Qc, Tc))

    if min_dT(1e-9 * Qmax) < dT_pinch:
        return 0.0
    if min_dT(Qmax) >= dT_pinch:
        return Qmax
    lo, hi = 0.0, Qmax
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if min_dT(mid) >= dT_pinch else (lo, mid)
    return lo


class _WaterTable:
    """Liquid-water h(T) at P_fw, tabulated once for fast interpolation."""

    def __init__(self, P, T_lo, T_hi):
        self.T = np.linspace(T_lo, T_hi, 200)
        self.h = np.array([PropsSI("H", "T", T, "P", P, "Water") for T in self.T])

    def h_of_T(self, T):
        return np.interp(T, self.T, self.h)

    def T_of_h(self, h):
        return np.interp(h, self.h, self.T)

    def heating_curve(self, m, h_in):
        """Cold-stream curve (Qc, Tc) for m kg/s heated from h_in."""
        keep = self.h > h_in
        Qc = np.concatenate([[0.0], m * (self.h[keep] - h_in)])
        Tc = np.concatenate([[self.T_of_h(h_in)], self.T[keep]])
        return Qc, Tc


def solve_with_feedwater(fw, src, f_cond, mol_per_s, T_sink, cyc, Q_evap,
                         tol=1e-7, max_iter=200):
    """Size the heat pump and feedwater train for a fixed source heat Q_evap.

    `cyc` is the cycle solved *without* the subcooler (dh_sub = 0). Returns a dict of
    flows and duties, including dh_sub (J/kg butane) for re-solving the cycle.
    """
    st = cyc.states
    h2, h3, h4, h6 = st[2]["h"], st[3]["h"], st[4]["h"], st[6]["h"]
    p_c = cyc.p_cond
    # Liquid entering the subcooler: condenser outlet (before IHX) or IHX outlet.
    h_sub_in = h3 if fw.subcooler_before_ihx else h4
    T_sub_in = st[3]["T"] if fw.subcooler_before_ihx else st[4]["T"]

    wt = _WaterTable(fw.P_fw, fw.T_makeup - 1, T_sink)
    h_g = PropsSI("H", "T", T_sink, "Q", 1, "Water")

    # Source condensate from the evaporator.
    m_cond_evap = f_cond * src.y_H2O * mol_per_s * pr.M_H2O
    src_T_out, _ = _enthalpy(src, f_cond)
    T_c_evap = fw.T_condensate if fw.T_condensate is not None else src_T_out

    # Gas-cooler hot curve: further cooling down to T_makeup + pinch.
    gc = None
    if fw.gas_cooler and src_T_out > fw.T_makeup + fw.dT_pinch:
        f_end = f_cond_from_T_out(src, fw.T_makeup + fw.dT_pinch)
        if f_end > f_cond:
            gc = cooling_curve(src, f_cond, f_end)
            gc["Q"] = gc["Q"] * mol_per_s

    # Butane-liquid subcooler hot curve per kg butane (from T4 down).
    if fw.subcooler:
        Tb = np.linspace(T_sub_in - 0.01, fw.T_makeup, 60)
        hb = np.array([pr.bu("H", "P", p_c, "T", T) for T in Tb])
        Tb = np.concatenate([[T_sub_in], Tb])
        hb = np.concatenate([[h_sub_in], hb])

    # Fixed-point iteration on steam flow, butane flow and gas-cooler condensate.
    m_ref = Q_evap / (h6 - h4)
    Q_sub = Q_gc = m_cond_gc = 0.0
    T_gc_gas_out = src_T_out
    m_steam = m_ref * (h2 - h3) / (h_g - wt.h_of_T(fw.T_makeup))
    for it in range(max_iter):
        # Condensate pool (evaporator + gas cooler), mixed enthalpy.
        m_c = m_cond_evap + m_cond_gc
        T_c_gc = fw.T_condensate if fw.T_condensate is not None else T_gc_gas_out
        h_c = ((m_cond_evap * wt.h_of_T(T_c_evap) + m_cond_gc * wt.h_of_T(T_c_gc)) / m_c
               if m_c > 0 else 0.0)
        m_mu = max(0.0, m_steam - m_c)
        m_c_used = m_steam - m_mu

        # Gas cooler heats the makeup water.
        h_mu_in = wt.h_of_T(fw.T_makeup)
        Q_gc_new, m_cond_gc_new, T_gc_gas_out_new = 0.0, 0.0, src_T_out
        if gc is not None and m_mu > 0:
            Qc, Tc = wt.heating_curve(m_mu, h_mu_in)
            Q_gc_new = max_counterflow_duty(gc["Q"], gc["T"], Qc, Tc, fw.dT_pinch)
            f_gc = np.interp(Q_gc_new, gc["Q"], gc["f"])
            T_gc_gas_out_new = np.interp(Q_gc_new, gc["Q"], gc["T"])
            m_cond_gc_new = (f_gc - f_cond) * src.y_H2O * mol_per_s * pr.M_H2O
        h_mu_out = h_mu_in + (Q_gc_new / m_mu if m_mu > 0 else 0.0)
        h_mix = (m_mu * h_mu_out + m_c_used * h_c) / m_steam

        # Butane subcooler heats the mixed feedwater.
        Q_sub_new = 0.0
        if fw.subcooler:
            Qc, Tc = wt.heating_curve(m_steam, h_mix)
            Q_sub_new = max_counterflow_duty(m_ref * (h_sub_in - hb), Tb, Qc, Tc, fw.dT_pinch)

        # Either position: h5 = h4(no subcooler) - dh_sub, so
        # Q_evap = m_ref*(h6 - h4 + dh_sub) and Q_sub = m_ref*dh_sub
        m_ref_new = (Q_evap - Q_sub_new) / (h6 - h4)
        Q_cond = m_ref_new * (h2 - h3)
        m_steam_new = (Q_cond + Q_sub_new) / (h_g - h_mix)

        err = abs(m_steam_new - m_steam) / m_steam + abs(m_ref_new - m_ref) / m_ref
        a = 0.5
        m_steam += a * (m_steam_new - m_steam)
        m_ref += a * (m_ref_new - m_ref)
        Q_sub, Q_gc = Q_sub_new, Q_gc_new
        m_cond_gc += a * (m_cond_gc_new - m_cond_gc)
        T_gc_gas_out = T_gc_gas_out_new
        if err < tol:
            break
    else:
        raise RuntimeError("feedwater iteration did not converge")

    h_fw_cond_in = h_mix + Q_sub / m_steam
    # Water-side balance: steam enthalpy = feed streams + all heat added.
    Q_cond = m_ref * (h2 - h3)
    water_balance_error = (m_steam * h_g - (m_mu * h_mu_in + m_c_used * h_c)
                           - Q_gc - Q_sub - Q_cond)
    return dict(
        m_steam=m_steam, m_ref=m_ref, Q_sub=Q_sub, Q_gc=Q_gc,
        Q_cond=Q_cond, dh_sub=Q_sub / m_ref, water_balance_error=water_balance_error,
        m_makeup=m_mu, m_condensate_used=m_c_used,
        m_condensate_excess=m_c - m_c_used,
        m_condensate_gas_cooler=m_cond_gc,
        T_makeup_after_gc=wt.T_of_h(h_mu_out),
        T_gas_out_after_gc=T_gc_gas_out,
        T_fw_mix=wt.T_of_h(h_mix),
        T_fw_to_condenser=wt.T_of_h(h_fw_cond_in),
        iterations=it + 1,
    )
