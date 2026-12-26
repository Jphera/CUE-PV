"""Hourly rooftop PV generation from roof irradiance, air temperature and wind.

Main-text equation (4):
    E(t) = A * eta(T_mod) * [G_beam(t) f(theta) + G_diff(t) f(60 deg)] * PR
    eta(T_mod) = eta_ref * (1 - beta * (T_mod - 25))
    T_mod = T_air + G_eff / (u0 + u1 * v)                      (Faiman model)
with f the incidence-angle modifier of King et al. The rated efficiency already contains the
normal-incidence transmittance of the module cover, so no further cover term is applied.

Irradiance must be the irradiance on the roof plane. When it comes from a simulation with explicit
neighboring buildings (for example EnergyPlus shading surfaces), it already contains their shade.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

JOULES_PER_KWH = 3.6e6


@dataclass(frozen=True)
class Module:
    """Module and system parameters. Defaults: reference module of the annual simulations."""
    efficiency: float = 0.20          # at standard test conditions
    temperature_coefficient: float = 0.0029   # loss of efficiency per kelvin, positive number
    system_factor: float = 0.85       # soiling, mismatch, wiring, inverter
    u0: float = 25.0                  # W m-2 K-1
    u1: float = 6.84                  # W m-3 s K-1
    min_wind: float = 0.5             # m s-1


# Central module pathway of the paper (efficiency, temperature coefficient).
MODULE_PATHWAY = {2025: Module(0.200, 0.0029), 2035: Module(0.245, 0.0028), 2050: Module(0.260, 0.0021)}


def incidence_modifier(theta_deg):
    """King et al. fourth-degree polynomial; 1 at normal incidence, 0 or more at grazing angles."""
    t = np.asarray(theta_deg, dtype=float)
    f = 1 - 1.098e-4 * t - 6.267e-6 * t**2 + 6.583e-7 * t**3 - 1.4272e-8 * t**4
    return np.clip(f, 0.0, 1.05)


def effective_irradiance(beam, diffuse, cos_incidence):
    """Irradiance that reaches the cells (W m-2); diffuse light is treated as incident at 60 degrees."""
    theta = np.degrees(np.arccos(np.clip(np.asarray(cos_incidence, float), -1.0, 1.0)))
    theta = np.minimum(theta, 90.0)
    return np.asarray(beam, float) * incidence_modifier(theta) + np.asarray(diffuse, float) * float(incidence_modifier(60.0))


def module_temperature(g_eff, t_air, wind, module: Module = Module()):
    """Faiman model with air temperature (not roof surface temperature)."""
    return np.asarray(t_air, float) + np.asarray(g_eff, float) / (module.u0 + module.u1 * np.clip(wind, module.min_wind, None))


def hourly_generation(weather_and_roof: pd.DataFrame, panel_area_m2: float, module: Module = Module()) -> pd.DataFrame:
    """Hourly generation (kWh) of one roof.

    Required columns: roof_total_wm2, roof_beam_wm2 (both on the roof plane), cos_incidence,
    air_temperature_c, wind_speed_ms.
    """
    need = {"roof_total_wm2", "roof_beam_wm2", "cos_incidence", "air_temperature_c", "wind_speed_ms"}
    missing = need - set(weather_and_roof.columns)
    if missing:
        raise KeyError(f"missing columns: {sorted(missing)}")
    d = weather_and_roof
    total, beam = d.roof_total_wm2.to_numpy(float), d.roof_beam_wm2.to_numpy(float)
    g = effective_irradiance(beam, np.clip(total - beam, 0, None), d.cos_incidence.to_numpy(float))
    t = module_temperature(g, d.air_temperature_c.to_numpy(float), d.wind_speed_ms.to_numpy(float), module)
    eta = np.clip(module.efficiency * (1 - module.temperature_coefficient * (t - 25.0)), 0, None)
    out = d.copy()
    out["effective_wm2"], out["module_temperature_c"], out["efficiency"] = g, t, eta
    out["generation_kwh"] = np.clip(panel_area_m2 * eta * g * module.system_factor, 0, None) / 1000.0
    return out


def technology_factor(module: Module, temperature_c, reference: Module = Module(), reference_temperature_c=None):
    """Generation with `module` at its temperature relative to the reference module of the simulations.

    Module technology does not change building energy, so a future module can be applied to simulated generation
    by multiplication. `temperature_c` is the irradiance-weighted module temperature; by default the reference
    module is evaluated at the same temperature, so warming enters only through the climate factor.
    """
    r = temperature_c if reference_temperature_c is None else reference_temperature_c
    num = module.efficiency * (1 - module.temperature_coefficient * (np.asarray(temperature_c, float) - 25))
    den = reference.efficiency * (1 - reference.temperature_coefficient * (np.asarray(r, float) - 25))
    return num / den


def output_relative_to_new(year, first_year_loss=0.02, annual_loss=0.0055):
    """Remaining output in year 1, 2, ... of operation: first-year loss, then a constant loss per year."""
    y = np.asarray(year, float)
    return 1 - first_year_loss - annual_loss * (y - 1)


def panel_area(footprint_m2, category, coverage: dict, layout: str):
    """Panel area from roof footprint and a coverage ratio set by building function.

    coverage: {category: {layout: ratio}}, for example config/panel_coverage.yml
    """
    ratio = pd.Series(category).map(lambda c: coverage.get(c, coverage["default"])[layout]).to_numpy(float)
    return np.asarray(footprint_m2, float) * ratio


# --------------------------------------------------------------------------- reading EnergyPlus output
def read_energyplus_roof(table: pd.DataFrame) -> pd.DataFrame:
    """Roof irradiance of one building from an EnergyPlus CSV (hourly, full variable names).

    Averages all columns that belong to a surface whose name contains 'roof'. Hours without a beam incidence angle
    are treated as diffuse. Returns month, day, hour (1-24), roof_total_wm2, roof_beam_wm2, cos_incidence.
    """
    def pick(text):
        cols = [c for c in table.columns if text in c.lower() and "roof" in c.lower()]
        return table[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1) if cols else pd.Series(np.nan, index=table.index)

    total = pick("surface outside face incident solar radiation rate per area").clip(lower=0)
    if total.isna().all():
        raise KeyError("no roof 'Surface Outside Face Incident Solar Radiation Rate per Area' column")
    beam = pick("surface outside face incident beam solar radiation rate per area").clip(lower=0)
    cos_t = pick("surface outside face beam solar incident angle cosine value").clip(-1, 1)
    bad = beam.isna() | cos_t.isna()
    when = table[next(c for c in table.columns if c.strip().lower() == "date/time")].astype(str)
    when = when.str.extract(r"(\d{1,2})/(\d{1,2})\s+(\d{1,2}):").astype(float)
    return pd.DataFrame({"month": when[0], "day": when[1], "hour": when[2], "roof_total_wm2": total,
                         "roof_beam_wm2": beam.mask(bad, 0.0), "cos_incidence": cos_t.mask(bad, 0.0)})


def read_epw(path) -> pd.DataFrame:
    """Hourly weather from an EPW file (eight header lines)."""
    c = {1: "month", 2: "day", 3: "hour", 6: "air_temperature_c", 8: "relative_humidity_pct", 13: "ghi_wm2",
         14: "dni_wm2", 15: "dhi_wm2", 21: "wind_speed_ms"}
    return pd.read_csv(path, skiprows=8, header=None, usecols=list(c), encoding="latin1").rename(columns=c).astype(float)
