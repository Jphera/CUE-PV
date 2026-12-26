"""Rooftop PV share, its decomposition, and attribution of its change to the four drivers.

Main-text equation (1): S = sum(E_PV) / sum(E_load) = Y * A_PV / (F * EUI)
Main-text equation (5): climate factor = (1 + k_PV dT) / (1 + k_load dT)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def pv_share(generation, demand):
    """Total generation divided by total demand over the same period."""
    return float(np.sum(generation) / np.sum(demand))


def hour_matched(generation, demand):
    """Self-sufficiency and self-consumption from hourly series (hours on the first axis)."""
    g, d = np.asarray(generation, float), np.asarray(demand, float)
    used = np.minimum(g, d).sum(0)
    return {"self_sufficiency": used / d.sum(0), "self_consumption": used / g.sum(0)}


def log_share_change(p0, d0, p1, d1):
    """ln(S1 / S0) from total generation and demand before and after."""
    return float(np.log(np.sum(p1) / np.sum(p0)) - np.log(np.sum(d1) / np.sum(d0)))


def log_warming(d_temperature, k_pv, k_load):
    """ln of the climate factor, equation (5). k: fractional change per kelvin."""
    dt = np.asarray(d_temperature, float)
    return np.log((1 + k_pv * dt) / (1 + k_load * dt))


def per_kelvin(value_present, value_warm, kelvin=4.0):
    """Fractional change per kelvin from a present-climate run and a run `kelvin` warmer."""
    return (np.sum(value_warm) / np.sum(value_present) - 1) / kelvin


def decompose_change(before: pd.Series, after: pd.Series) -> dict:
    """Split ln(S1/S0) into floor area, panel area, PV yield and energy use intensity.

    Both series need: generation, demand, panel_area, floor_area. The four terms add up to the total.
    """
    r = {k: np.log(after[k] / before[k]) for k in ("generation", "demand", "panel_area", "floor_area")}
    out = {"floor_area": -r["floor_area"], "panel_area": r["panel_area"], "yield": r["generation"] - r["panel_area"],
           "energy_use_intensity": -(r["demand"] - r["floor_area"])}
    out["total"] = r["generation"] - r["demand"]
    return out


def attribute_to_drivers(factors, start_share):
    """Contributions of multiplicative factors to the change in share, proportional to their logarithms.

    factors: array (n_drivers, n_draws) or (n_drivers,). Returns (contributions, end_share).
    """
    f = np.asarray(factors, float)
    logs = np.log(f)
    end = start_share * f.prod(0)
    return logs / logs.sum(0) * (end - start_share), end


def share_variance(cells: pd.DataFrame) -> dict:
    """Demand-weighted variance of ln(S) across cells, split among its three terms.

    cells: generation, demand, panel_area, floor_area. Each term receives its covariance with ln(S) divided by the
    variance of ln(S), so the three parts add up to one.
    """
    c = cells[(cells.generation > 0) & (cells.demand > 0)]
    w = c.demand / c.demand.sum()
    terms = {"yield": np.log(c.generation / c.panel_area), "panel_area_per_floor_area": np.log(c.panel_area / c.floor_area),
             "energy_use_intensity": -np.log(c.demand / c.floor_area)}
    s = np.log(c.generation / c.demand)
    cov = lambda a, b: float((w * (a - (w * a).sum()) * (b - (w * b).sum())).sum())
    return {k: cov(v, s) / cov(s, s) for k, v in terms.items()}
