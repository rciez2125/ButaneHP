"""Top-level model: steam/CO2 source -> butane heat pump -> steam (or hot water) sink.

Basis: the source flow is set by the CO2 flow (default 1 kg/s CO2), so every
extensive output is also "per kg CO2"; multiply MJ/kg by 1 to get GJ/t CO2.
"""
from dataclasses import dataclass, field
from typing import Optional, Union

from CoolProp.CoolProp import PropsSI

from .compressor import CompressorModel
from .feedwater import Feedwater, solve_with_feedwater
from .cycle import solve_cycle
from .pinch import T_evap_from_source_curve, T_cond_for_sensible_sink
from .source import SteamCO2Source, condensation_path, f_cond_from_T_out

C2K = 273.15


@dataclass
class HPInputs:
    source: SteamCO2Source = field(default_factory=SteamCO2Source)
    # Choose how far to cool the source: give f_cond OR T_source_out [K].
    f_cond: Optional[float] = 0.8
    T_source_out: Optional[float] = None
    m_dot_CO2: float = 1.0                   # kg/s CO2 in the source stream

    sink_type: str = "isothermal"            # "isothermal" (steam) or "sensible" (water)
    T_sink: float = 110 + C2K                # isothermal sink (steam saturation T)
    T_w_in: float = 80 + C2K                 # sensible sink
    T_w_out: float = 110 + C2K

    dT_pinch_evap: float = 10.0
    dT_pinch_cond: float = 10.0
    superheat: float = 20.0                  # IHX suction superheat [K]
    subcool: Union[float, str] = 0.0         # K, or "auto" for sensible sinks
    x_evap_out: float = 1.0
    compressor: CompressorModel = field(default_factory=CompressorModel)
    # None: feedwater arrives as saturated liquid at T_sink (no preheat needed).
    # Feedwater(...): condensate + makeup water, with optional gas cooler / butane subcooler.
    feedwater: Optional[Feedwater] = None


def run_heat_pump(inp: HPInputs) -> dict:
    src = inp.source
    if inp.T_source_out is not None:
        f_cond = f_cond_from_T_out(src, inp.T_source_out)
    else:
        f_cond = inp.f_cond
    path = condensation_path(src, f_cond)

    T_evap = T_evap_from_source_curve(path["T"], inp.dT_pinch_evap)
    cyc_kw = dict(superheat=inp.superheat, subcool=inp.subcool,
                  x_evap_out=inp.x_evap_out, comp=inp.compressor)

    if inp.sink_type == "isothermal":
        if inp.subcool != 0:
            raise ValueError("Subcooling against an isothermal sink would violate the pinch.")
        T_cond = inp.T_sink + inp.dT_pinch_cond
    elif inp.sink_type == "sensible":
        T_cond, sc = T_cond_for_sensible_sink(T_evap, inp.T_w_in, inp.T_w_out,
                                              inp.dT_pinch_cond, cyc_kw,
                                              subcool_auto=(inp.subcool == "auto"))
        cyc_kw["subcool"] = sc
    else:
        raise ValueError(inp.sink_type)

    cyc = solve_cycle(T_evap, T_cond, **cyc_kw)

    # Scale to the source: Q_evap = heat released by the source stream.
    mol_per_s = inp.m_dot_CO2 / src.kg_CO2_per_mol
    Q_evap = path["Q"][-1] * mol_per_s                     # W

    fwr = None
    if inp.feedwater is not None:
        if inp.sink_type != "isothermal":
            raise ValueError("feedwater preheating is only modeled for the steam (isothermal) sink")
        fwr = solve_with_feedwater(inp.feedwater, src, f_cond, mol_per_s, inp.T_sink, cyc, Q_evap)
        cyc = solve_cycle(T_evap, T_cond, dh_sub=fwr["dh_sub"],
                          sub_before_ihx=inp.feedwater.subcooler_before_ihx, **cyc_kw)

    m_ref = Q_evap / cyc.q_evap
    Q_cond = m_ref * cyc.q_cond
    Q_sub = m_ref * cyc.q_sub
    Q_gc = fwr["Q_gc"] if fwr else 0.0
    P_el = m_ref * cyc.w_el

    out = dict(
        y_H2O=src.y_H2O,
        steam_to_CO2=src.steam_to_CO2_mass_ratio,
        P_source=src.P,
        T_source_in_C=path["T"][0] - C2K,
        T_source_out_C=path["T"][-1] - C2K,
        f_cond=f_cond,
        T_evap_C=T_evap - C2K,
        T_cond_C=T_cond - C2K,
        p_evap_bar=cyc.p_evap / 1e5,
        p_cond_bar=cyc.p_cond / 1e5,
        pi=cyc.pi,
        T_discharge_C=cyc.T2 - C2K,
        COP=cyc.COP,                           # heat pump: (condenser + subcooler) / P_el
        COP_system=(Q_cond + Q_sub + Q_gc) / P_el,   # adds gas-cooler heat (no compressor work)
        COP_carnot=T_cond / (T_cond - T_evap),
        Q_evap_W=Q_evap,
        Q_cond_W=Q_cond,
        Q_sub_W=Q_sub,
        Q_gc_W=Q_gc,
        P_el_W=P_el,
        m_ref_kg_s=m_ref,
        energy_balance_error_W=m_ref * cyc.energy_balance_error,
        flags="; ".join(cyc.flags),
        cycle=cyc,
        source_path=path,
    )
    out["exergy_eff"] = out["COP"] / out["COP_carnot"]
    if inp.sink_type == "isothermal":
        if fwr is None:
            # Steam raised from saturated feedwater at T_sink.
            hfg = (PropsSI("H", "T", inp.T_sink, "Q", 1, "Water")
                   - PropsSI("H", "T", inp.T_sink, "Q", 0, "Water"))
            out["m_steam_kg_s"] = Q_cond / hfg
        else:
            out["m_steam_kg_s"] = fwr["m_steam"]
            for k in ("m_makeup", "m_condensate_used", "m_condensate_excess",
                      "m_condensate_gas_cooler"):
                out[k + "_kg_s"] = fwr[k]
            for k in ("T_makeup_after_gc", "T_gas_out_after_gc", "T_fw_mix", "T_fw_to_condenser"):
                out[k + "_C"] = fwr[k] - C2K
            out["water_balance_error_W"] = fwr["water_balance_error"]
            out["feedwater_m_ref_mismatch"] = abs(fwr["m_ref"] - m_ref) / m_ref
        out["kWh_per_t_steam"] = P_el / out["m_steam_kg_s"] / 3600.0
        out["steam_out_per_steam_in"] = out["m_steam_kg_s"] / (inp.m_dot_CO2 * src.steam_to_CO2_mass_ratio)
    return out
