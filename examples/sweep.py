"""Sweep steam/CO2 ratio of the DAC desorption off-gas and the fraction of water condensed.

Run from the project root:
    python examples/sweep.py                       # defaults: 1 atm source, 110 C steam, 10 K pinches
    python examples/sweep.py --P 0.5 --pinch-evap 5
Writes examples/out/sweep.{csv,png} (default feedwater train) and
examples/out/feedwater_compare.{csv,png} (feedwater arrangements at f_cond = 0.8).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from butane_hp import C2K, Feedwater, HPInputs, SteamCO2Source, run_heat_pump  # noqa: E402
from butane_hp.properties import M_CO2, M_H2O  # noqa: E402

# Sequential blue ramp (ordinal: more condensation = darker).
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical, fixed order
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

FW_CONFIGS = {
    "No preheat recovery": Feedwater(gas_cooler=False, subcooler=False),
    "Subcooler after IHX": Feedwater(gas_cooler=False, subcooler_before_ihx=False),
    "Subcooler before IHX": Feedwater(gas_cooler=False),
    "Subcooler before IHX + gas cooler": Feedwater(),
}


def sweep(P_bar, T_sink_C, pinch_e, pinch_c, y_values, f_values, fw_configs):
    rows = []
    for name, fw in fw_configs.items():
        for f in f_values:
            for y in y_values:
                inp = HPInputs(source=SteamCO2Source(P=P_bar * 1e5, y_H2O=y), f_cond=f,
                               T_sink=T_sink_C + C2K, dT_pinch_evap=pinch_e,
                               dT_pinch_cond=pinch_c, feedwater=fw)
                try:
                    r = run_heat_pump(inp)
                except ValueError as e:
                    print("skip y=%.2f f=%.2f: %s" % (y, f, e))
                    continue
                row = {k: v for k, v in r.items() if k not in ("cycle", "source_path")}
                row["config"] = name
                rows.append(row)
    df = pd.DataFrame(rows)
    # Basis is 1 kg/s CO2, so W -> MJ/kg CO2 = GJ/t CO2
    for k in ("Q_evap", "Q_cond", "Q_sub", "Q_gc", "P_el"):
        df[k + "_GJ_per_tCO2"] = df[k + "_W"] / 1e6
    df["steam_t_per_tCO2"] = df["m_steam_kg_s"]
    if "m_makeup_kg_s" in df:
        df["makeup_t_per_tCO2"] = df["m_makeup_kg_s"]
    return df


def _style():
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})


def _axes_common(ax, label):
    ax.set_xlabel("Water mole fraction in source gas, $y_{H_2O}$")
    ax.set_title(label, loc="left", fontsize=11, color=INK)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    # Unit conversion (same data), not a second measure.
    sec = ax.secondary_xaxis("top", functions=(
        lambda y: np.clip(y, 1e-3, 0.999) * M_H2O / ((1 - np.clip(y, 1e-3, 0.999)) * M_CO2),
        lambda r: (r / M_H2O) / (r / M_H2O + 1 / M_CO2)))
    sec.set_xticks([0.5, 1, 2, 4, 8])
    sec.set_xlabel("Steam:CO$_2$ mass ratio [kg/kg]", color=INK2, fontsize=9)
    sec.tick_params(colors=INK2)


def _figure(df, series_col, series_vals, colors, labels, panels, title, path):
    _style()
    fig, axes = plt.subplots(1, len(panels), figsize=(4.7 * len(panels), 4.8))
    for ax, (col, label) in zip(axes, panels):
        for v, c, lab in zip(series_vals, colors, labels):
            d = df[df[series_col] == v].sort_values("y_H2O")
            ls = "--" if "gas cooler" in str(lab) else "-"   # keeps coinciding lines visible
            ax.plot(d.y_H2O, d[col], color=c, lw=2, ls=ls, label=lab)
        _axes_common(ax, label)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P", type=float, default=1.01325, help="source total pressure [bar]")
    ap.add_argument("--T-sink", type=float, default=110.0, help="steam temperature [C]")
    ap.add_argument("--T-makeup", type=float, default=20.0, help="makeup water temperature [C]")
    ap.add_argument("--pinch-evap", type=float, default=10.0)
    ap.add_argument("--pinch-cond", type=float, default=10.0)
    a = ap.parse_args()

    for fw in FW_CONFIGS.values():
        fw.T_makeup = a.T_makeup + C2K
    y_values = np.round(np.arange(0.50, 0.985, 0.02), 3)
    out = os.path.join(os.path.dirname(__file__), "out")
    os.makedirs(out, exist_ok=True)
    cond = "%.2f bar source -> %.0f C steam, %g/%g K pinch, makeup %.0f C" % (
        a.P, a.T_sink, a.pinch_evap, a.pinch_cond, a.T_makeup)

    # 1) Default feedwater train, sweep fraction of water condensed.
    best = "Subcooler before IHX + gas cooler"
    f_values = [0.5, 0.7, 0.8, 0.9, 0.95]
    df = sweep(a.P, a.T_sink, a.pinch_evap, a.pinch_cond, y_values, f_values,
               {best: FW_CONFIGS[best]})
    df.to_csv(os.path.join(out, "sweep.csv"), index=False)
    _figure(df, "f_cond", f_values, RAMP, ["%d%% of water condensed" % round(100 * f) for f in f_values],
            [("COP", "Heat pump COP"),
             ("steam_t_per_tCO2", "Steam produced [t/t CO$_2$]"),
             ("P_el_GJ_per_tCO2", "Electricity [GJ/t CO$_2$]")],
            "Butane heat pump with feedwater preheat: " + cond, os.path.join(out, "sweep.png"))

    # 2) Feedwater arrangements at f_cond = 0.8.
    dfc = sweep(a.P, a.T_sink, a.pinch_evap, a.pinch_cond, y_values, [0.8], FW_CONFIGS)
    dfc.to_csv(os.path.join(out, "feedwater_compare.csv"), index=False)
    names = list(FW_CONFIGS)
    _figure(dfc, "config", names, CAT, names,
            [("COP", "Heat pump COP"),
             ("kWh_per_t_steam", "Electricity per steam [kWh/t]"),
             ("T_fw_to_condenser_C", "Feedwater into condenser [$^\\circ$C]")],
            "Feedwater arrangements, 80% of water condensed: " + cond,
            os.path.join(out, "feedwater_compare.png"))

    cols = ["y_H2O", "steam_to_CO2", "f_cond", "T_source_out_C", "T_evap_C", "pi", "COP",
            "COP_system", "steam_t_per_tCO2", "makeup_t_per_tCO2", "kWh_per_t_steam",
            "P_el_GJ_per_tCO2", "Q_sub_GJ_per_tCO2", "Q_gc_GJ_per_tCO2", "flags"]
    with pd.option_context("display.width", 250, "display.precision", 2):
        print(df[df.y_H2O.isin([0.5, 0.7, 0.8, 0.9, 0.98])][cols].to_string(index=False))
        print()
        print(dfc[dfc.y_H2O.isin([0.7, 0.9])][["config"] + cols].to_string(index=False))
    print("\nWrote sweep.{csv,png} and feedwater_compare.{csv,png} in", out)


if __name__ == "__main__":
    main()
