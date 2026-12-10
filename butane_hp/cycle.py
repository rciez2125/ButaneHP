"""Single-stage subcritical butane cycle with an internal heat exchanger (IHX).

State points
  1 compressor inlet (superheated, T_evap + superheat)
  2 compressor outlet
  3 condenser outlet (saturated liquid, or subcooled)
  4 IHX liquid outlet
  5 expansion valve outlet (h5 = h4)
Optional feedwater subcooler (removes dh_sub per kg of liquid), either
  before the IHX: 3 -> 3b -> IHX -> 4   (sub_before_ihx=True), or
  after the IHX:  IHX -> 4 -> 4b -> valve (h5 = h4b)
  6 evaporator outlet (quality x6, default saturated vapor)
Flow: 1 -> 2 -> 3 -> (3b) -> 4 -> (4b) -> 5 -> 6 -> 1. No pressure drops.
"""
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from . import properties as pr
from .compressor import CompressorModel, compress

T_COND_MAX = 145 + 273.15        # stay well subcritical (Tc = 152 C)
T_DISCHARGE_WARN = 140 + 273.15


@dataclass
class CycleResult:
    T_evap: float
    T_cond: float
    p_evap: float
    p_cond: float
    pi: float
    states: Dict[object, dict]
    q_evap: float     # J/kg refrigerant, from source (5 -> 6)
    q_cond: float     # J/kg refrigerant, to sink (2 -> 3)
    q_sub: float      # J/kg refrigerant, to feedwater in the liquid subcooler
    w_el: float       # J/kg refrigerant, electric
    COP: float
    comp: dict
    flags: List[str] = field(default_factory=list)

    @property
    def T2(self):
        return self.states[2]["T"]

    @property
    def energy_balance_error(self):
        """q_cond + q_sub - q_evap - (h2 - h1); should be ~0. (w_el - (h2-h1) is lost to ambient.)"""
        return self.q_cond + self.q_sub - self.q_evap - (self.states[2]["h"] - self.states[1]["h"])


def _state(p, h):
    return dict(p=p, h=h, T=pr.bu("T", "P", p, "H", h), s=pr.bu("S", "P", p, "H", h))


def solve_cycle(T_evap, T_cond, superheat=20.0, subcool=0.0, x_evap_out=1.0,
                comp=None, ihx_min_dT=3.0, dh_sub=0.0, sub_before_ihx=False):
    comp = comp or CompressorModel()
    flags = []
    if T_cond >= T_COND_MAX:
        raise ValueError("T_cond = %.1f C is too close to the butane critical point"
                         % (T_cond - 273.15))
    if T_evap >= T_cond:
        raise ValueError("T_evap must be below T_cond")

    p_e, p_c = pr.bu_psat(T_evap), pr.bu_psat(T_cond)

    h6 = pr.bu("H", "P", p_e, "Q", x_evap_out)
    T1 = T_evap + superheat
    h1 = pr.bu("H", "P", p_e, "T", T1) if superheat > 0 else pr.bu("H", "P", p_e, "Q", 1)
    if subcool > 0:
        h3 = pr.bu("H", "P", p_c, "T", T_cond - subcool)
    else:
        h3 = pr.bu("H", "P", p_c, "Q", 0)
    h3b = h3 - dh_sub if sub_before_ihx else h3      # IHX hot-side inlet
    h4 = h3b - (h1 - h6)                              # IHX balance
    h4b = h4 if sub_before_ihx else h4 - dh_sub
    h5 = h4b

    c = compress(comp, p_e, h1, p_c)
    h2 = c["h2"]

    st = {1: _state(p_e, h1), 2: _state(p_c, h2), 3: _state(p_c, h3),
          "3b": _state(p_c, h3b), 4: _state(p_c, h4), "4b": _state(p_c, h4b),
          5: _state(p_e, h5), 6: _state(p_e, h6)}
    st[5]["x"] = pr.bu("Q", "P", p_e, "H", h5)

    # IHX feasibility (counterflow), checked along the exchanger.
    if h1 > h6:
        dQ = np.linspace(0, h1 - h6, 12)
        T_hot = [pr.bu("T", "P", p_c, "H", h3b - q) for q in dQ]         # 3b -> 4
        T_cold = [pr.bu("T", "P", p_e, "H", h1 - q) for q in dQ]         # 1 <- 6
        ihx_dT = min(np.array(T_hot) - np.array(T_cold))
        if ihx_dT < ihx_min_dT:
            flags.append("IHX infeasible: min dT = %.1f K < %.1f K" % (ihx_dT, ihx_min_dT))
    if c["min_superheat_isentropic_path"] < 0:
        flags.append("wet compression: isentropic path enters two-phase region")
    if st[2]["T"] > T_DISCHARGE_WARN:
        flags.append("high discharge temperature %.0f C" % (st[2]["T"] - 273.15))

    q_evap = h6 - h5
    q_cond = h2 - h3
    return CycleResult(T_evap=T_evap, T_cond=T_cond, p_evap=p_e, p_cond=p_c, pi=p_c / p_e,
                       states=st, q_evap=q_evap, q_cond=q_cond, q_sub=dh_sub, w_el=c["w_el"],
                       COP=(q_cond + dh_sub) / c["w_el"], comp=c, flags=flags)
