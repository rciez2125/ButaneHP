"""Compressor model.

Default: Verdnik & Rieberer (2021) correlations for a Bitzer semi-hermetic
reciprocating compressor (suction-gas-cooled motor). These are fitted around
pi ~ 3.3 and are extrapolated here (pi ~ 2). A constant-efficiency mode is
provided for comparison.
"""
from dataclasses import dataclass

import numpy as np

from . import properties as pr


@dataclass
class CompressorModel:
    mode: str = "verdnik"          # "verdnik" or "constant"
    eta_is_const: float = 0.70     # used for both overall and internal in "constant" mode
    eta_FI: float = 0.95           # inverter efficiency (P_el = P_comp / eta_FI)
    V_swept: float = 34.7 / 3600.  # m3/s, only used for sizing

    def eta_is_ov(self, pi):
        if self.mode == "constant":
            return self.eta_is_const
        return 0.684 - 0.002 * pi - 0.0004 * pi ** 2

    def eta_is_i(self, pi):
        if self.mode == "constant":
            return self.eta_is_const
        return 0.76 - 0.002 * pi - 0.0004 * pi ** 2

    def lambda_vol(self, pi):
        return 0.945 - 0.056 * pi


def compress(comp, p1, h1, p2, n_check=15):
    """Return dict with h2s, h2, T2, specific electric work and a wet-compression check."""
    pi = p2 / p1
    s1 = pr.bu("S", "P", p1, "H", h1)
    h2s = pr.bu("H", "P", p2, "S", s1)
    h2 = h1 + (h2s - h1) / comp.eta_is_i(pi)
    T2 = pr.bu("T", "P", p2, "H", h2)
    w_el = (h2s - h1) / (comp.eta_is_ov(pi) * comp.eta_FI)  # J per kg refrigerant

    # Check that the isentropic path never enters the two-phase dome
    # (butane is a "dry"/overhanging fluid).
    # Inside the dome T(p,s) = Tsat, so use quality (CoolProp gives -1 outside the dome).
    min_sh = np.inf
    for p in np.linspace(p1, p2, n_check)[1:]:
        if 0 <= pr.bu("Q", "P", p, "S", s1) < 1:
            min_sh = -1.0
            break
        min_sh = min(min_sh, pr.bu("T", "P", p, "S", s1) - pr.bu_tsat(p))
    return dict(pi=pi, s1=s1, h2s=h2s, h2=h2, T2=T2, w_el=w_el,
                min_superheat_isentropic_path=min_sh,
                eta_is_ov=comp.eta_is_ov(pi), eta_is_i=comp.eta_is_i(pi),
                lambda_vol=comp.lambda_vol(pi))
