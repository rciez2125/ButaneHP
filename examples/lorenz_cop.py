"""Lorenz COPs for the same source/sink temperature glides as examples/sweep.py.

Run from the project root:
    python examples/lorenz_cop.py                    # feedwater train (condensate + 20 C makeup)
    python examples/lorenz_cop.py --feedwater saturated   # feed already saturated at T_sink
Writes examples/out/lorenz_<feedwater>.{csv,png}.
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
from butane_hp.lorenz import lorenz_cops  # noqa: E402
from sweep import RAMP, CAT, INK, INK2, _style, _axes_common  # noqa: E402


def run(P_bar, T_sink_C, T_makeup_C, pinch_e, pinch_c, feedwater, y_values, f_values):
    rows = []
    for f in f_values:
        for y in y_values:
            fw = Feedwater(T_makeup=T_makeup_C + C2K) if feedwater == "train" else None
            inp = HPInputs(source=SteamCO2Source(P=P_bar * 1e5, y_H2O=y), f_cond=f,
                           T_sink=T_sink_C + C2K, dT_pinch_evap=pinch_e,
                           dT_pinch_cond=pinch_c, feedwater=fw)
            r = run_heat_pump(inp)
            row = {k: r[k] for k in ("y_H2O", "steam_to_CO2", "f_cond", "T_source_in_C",
                                     "T_source_out_C", "T_evap_C", "T_cond_C", "COP",
                                     "COP_carnot")}
            row.update(lorenz_cops(r, inp.T_sink, pinch_e, pinch_c))
            rows.append(row)
    return pd.DataFrame(rows)


def plot(df, f_focus, path, title):
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9))

    d = df[df.f_cond == f_focus].sort_values("y_H2O")
    series = [("COP_lorenz_streams", "Lorenz, stream temperatures"),
              ("COP_lorenz_pinched", "Lorenz, pinch-shifted streams"),
              ("COP_carnot", "Carnot at T$_{evap}$ / T$_{cond}$"),
              ("COP", "Butane cycle model")]
    for (col, lab), c in zip(series, CAT):
        axes[0].plot(d.y_H2O, d[col], color=c, lw=2, label=lab)
    _axes_common(axes[0], "COP, %d%% of water condensed" % round(100 * f_focus))
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK2)

    fvals = sorted(df.f_cond.unique())
    for ax, col, label in ((axes[1], "COP_lorenz_pinched", "Lorenz COP, pinch-shifted"),
                           (axes[2], "eff_vs_lorenz_pinched", "Model COP / Lorenz COP (pinch-shifted)")):
        for f, c in zip(fvals, RAMP):
            dd = df[df.f_cond == f].sort_values("y_H2O")
            ax.plot(dd.y_H2O, dd[col], color=c, lw=2,
                    label="%d%% of water condensed" % round(100 * f))
        _axes_common(ax, label)
    axes[1].legend(frameon=False, fontsize=9, labelcolor=INK2)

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
    ap.add_argument("--feedwater", choices=("train", "saturated"), default="train")
    a = ap.parse_args()

    y_values = np.round(np.arange(0.50, 0.985, 0.02), 3)
    f_values = [0.5, 0.7, 0.8, 0.9, 0.95]
    df = run(a.P, a.T_sink, a.T_makeup, a.pinch_evap, a.pinch_cond, a.feedwater,
             y_values, f_values)

    out = os.path.join(os.path.dirname(__file__), "out")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "lorenz_%s.csv" % a.feedwater), index=False)
    fw = "feedwater train, makeup %.0f C" % a.T_makeup if a.feedwater == "train" else "saturated feed"
    title = ("Lorenz COP: %.2f bar steam/CO$_2$ source -> %.0f C steam (%s), %g/%g K pinch"
             % (a.P, a.T_sink, fw, a.pinch_evap, a.pinch_cond))
    plot(df, 0.8, os.path.join(out, "lorenz_%s.png" % a.feedwater), title)

    cols = ["y_H2O", "f_cond", "T_source_in_C", "T_source_out_C", "T_source_mean_streams_C",
            "T_feed_C", "T_sink_mean_streams_C", "COP_lorenz_streams", "COP_lorenz_pinched",
            "COP_carnot", "COP", "eff_vs_lorenz_pinched"]
    with pd.option_context("display.width", 250, "display.precision", 2):
        print(df[df.y_H2O.isin([0.5, 0.7, 0.8, 0.9, 0.98])][cols].to_string(index=False))
    print("\nWrote lorenz_%s.{csv,png} in" % a.feedwater, out)


if __name__ == "__main__":
    main()
