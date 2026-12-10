# Butane (R600) heat pump: DAC steam/CO₂ source → 110 °C steam

Implements `butane_heat_pump_model_spec.md`. Requires CoolProp, numpy, scipy (pandas and matplotlib only for the sweep).

```python
from butane_hp import Feedwater, HPInputs, SteamCO2Source, run_heat_pump, C2K, y_from_mass_ratio

r = run_heat_pump(HPInputs(
    source=SteamCO2Source(P=101325, y_H2O=y_from_mass_ratio(3.0)),  # or y_H2O=0.9
    f_cond=0.8,                 # fraction of the water condensed (or T_source_out=...)
    T_sink=110 + C2K,           # saturated steam produced
    dT_pinch_evap=10, dT_pinch_cond=10,
    feedwater=Feedwater(T_makeup=20 + C2K),   # None = feed already saturated at T_sink
))
r["COP"], r["T_evap_C"], r["Q_cond_W"], r["P_el_W"]   # basis: 1 kg/s CO2 -> W == MJ/kg == GJ/t CO2
```

- `python examples/sweep.py [--P 1.013 --T-sink 110 --T-makeup 20 --pinch-evap 10 --pinch-cond 10]`: sweeps y_H2O × f_cond and writes `examples/out/sweep.{csv,png}`. It also compares the feedwater arrangements in `examples/out/feedwater_compare.{csv,png}`.
- `python examples/lorenz_cop.py [--feedwater train|saturated]`: Lorenz COPs for the same source/sink glides (entropic-mean temperatures, with and without the pinch shift) compared with the cycle model. Writes `examples/out/lorenz_<feedwater>.{csv,png}`.
- `python -m pytest butane_hp/tests`: runs the dew-point, energy-balance, trend and Verdnik & Rieberer benchmark tests

## Key assumptions
- Single-stage subcritical cycle with an IHX (20 K suction superheat by default). The wet-compression check shows butane needs about 10 K or more of superheat.
- Compressor: Verdnik & Rieberer (2021) fits, extrapolated. Pressure ratios above about 4 are well outside the fitted range. `CompressorModel(mode="constant", eta_is_const=0.7)` gives a constant-efficiency comparison.
- Source: an ideal-gas steam/CO₂ mixture, saturated at the inlet unless `T_in` is set. CO₂ is non-condensable and insoluble. The condensate stays with the stream.
- Evaporator pinch is at the cold end of the source: `T_evap = T_source_out − pinch`. The condenser feeds an isothermal steam sink, so `T_cond = T_sink + pinch`. With `feedwater=None`, feedwater is assumed to enter as saturated liquid at T_sink. With a `Feedwater(...)`, the model uses the realistic train described below.
- No pressure drops or heat losses.

## Feedwater preheating (`Feedwater`)
Feedwater = recovered condensate (from the source) + makeup water. Steam produced = feedwater, and makeup water covers the shortfall.
Train: makeup → **gas cooler** (residual CO₂/steam after the evaporator; condenses a little more water) → mix with condensate → **butane subcooler** → condenser (economizer + boiler).
- `subcooler_before_ihx=True` (default): the 120 °C butane liquid heats the feed all the way to 110 °C and only cools a few K, so the IHX keeps its full superheat. Specific electricity (kWh/t steam) then equals the "saturated feed" ideal.
- With the subcooler after the IHX, the feed can only reach T4 − pinch (about 96 °C), which costs about 3% more electricity per tonne of steam.
- Once the subcooler can heat the feed to 110 °C, the gas cooler does not change kWh/t steam. It only shifts duty away from the subcooler and adds about 2% to the steam output per t CO₂. It still dries the CO₂ and recovers a little more water.
- Outputs: `COP` (heat pump: condenser + subcooler), `COP_system` (adds gas-cooler heat), `kWh_per_t_steam`, makeup/condensate flows and feed temperatures. Water and refrigerant balances are reported and tested.

## Benchmark
Verdnik & Rieberer measured COP 4.42 (source water 60→55 °C, sink water 80→110 °C). The model gives 3.35 with no subcooling and 4.18 when the condenser subcools the liquid down to T_w_in + 3 K (`subcool="auto"`). Most of the apparent gap therefore came from how the condenser uses the cold water inlet.
