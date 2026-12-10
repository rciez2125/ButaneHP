"""Thin CoolProp wrappers. All units SI (K, Pa, J/kg, J/mol)."""
from CoolProp.CoolProp import PropsSI

BUTANE = "n-Butane"
WATER = "Water"
CO2 = "CO2"

M_H2O = PropsSI("M", WATER)  # kg/mol
M_CO2 = PropsSI("M", CO2)

T_CRIT_BUTANE = PropsSI("Tcrit", BUTANE)

# Low pressure used to evaluate CO2 as an ideal gas (enthalpy differences only).
_P_IDEAL = 1000.0


def psat_water(T):
    return PropsSI("P", "T", T, "Q", 0, WATER)


def tsat_water(p):
    return PropsSI("T", "P", p, "Q", 1, WATER)


def h_co2_molar(T):
    """Ideal-gas molar enthalpy of CO2 [J/mol]."""
    return PropsSI("Hmolar", "T", T, "P", _P_IDEAL, CO2)


def h_water_vap_molar(T, p_partial=None):
    """Molar enthalpy of water vapor [J/mol]. Saturated vapor at T if p_partial is None."""
    if p_partial is None:
        return PropsSI("Hmolar", "T", T, "Q", 1, WATER)
    return PropsSI("Hmolar", "T", T, "P", p_partial, WATER)


def h_water_liq_molar(T):
    return PropsSI("Hmolar", "T", T, "Q", 0, WATER)


def bu(out, n1, v1, n2, v2):
    """Butane property call."""
    return PropsSI(out, n1, v1, n2, v2, BUTANE)


def bu_psat(T):
    return PropsSI("P", "T", T, "Q", 0, BUTANE)


def bu_tsat(p):
    return PropsSI("T", "P", p, "Q", 0, BUTANE)
