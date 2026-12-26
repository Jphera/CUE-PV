"""Where the city is redeveloped (main-text equation 3).

    p_i(t) = min( p_max, lambda * h(age_i) * exp(kappa z_i) * C_zone * (1 + backlog) )
h: annual hazard of a Weibull survival curve on building age; z_i: standardized change in building height or volume
observed by satellite in the building's cell; C_zone keeps the expected demolition of each planning zone unchanged, so
the satellite signal decides where, not how much. The renewal program fixes the demolished floor area of each year:
drawn buildings are kept in order of probability until that area is reached.
"""
from __future__ import annotations

from math import gamma

import numpy as np
import pandas as pd

STREAM = 1001        # fixed random stream of the demolition draws


def weibull_scale(mean_lifetime, shape):
    return mean_lifetime / gamma(1 + 1 / shape)


def annual_hazard(age, scale, shape):
    """Probability that a building standing at age a-1 is demolished before age a; zero for buildings not yet built."""
    a = np.asarray(age, float)
    out = np.zeros_like(a)
    live = np.isfinite(a) & (a > 0)
    out[live] = -np.expm1((np.clip(a[live] - 1, 0, None) / scale) ** shape - (a[live] / scale) ** shape)
    return out


def spatial_weight(priority, zone, hazard, floor_area, kappa=1.0, z_clip=3.0):
    """exp(kappa z) times the zone constant that preserves floor-area-weighted expected demolition."""
    priority, hazard, floor_area = (np.asarray(v, float) for v in (priority, hazard, floor_area))
    w = np.ones_like(priority)
    if kappa <= 0:
        return w
    for rows in pd.Series(np.arange(len(w))).groupby(np.asarray(zone)).indices.values():
        s = float(np.std(priority[rows]))
        if not s > 0:
            continue
        raw = np.exp(kappa * np.clip(priority[rows] / s, -z_clip, z_clip))
        expected = floor_area[rows] * hazard[rows]
        if (expected * raw).sum() > 0:
            w[rows] = raw * expected.sum() / (expected * raw).sum()
    return w


def uniform_draws(ids, year, seed):
    """One random number per building and year, independent of the order of the rows."""
    ids = np.asarray(ids, dtype=np.int64)
    order = np.argsort(ids, kind="stable")
    drawn = np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(STREAM, int(year)))).random(ids.size)
    out = np.empty_like(drawn)
    out[order] = drawn
    return out


def draw_demolitions(standing: pd.DataFrame, year, volume, scale, shape, kappa=1.0, z_clip=3.0, volume_factor=1.0,
                     p_max=0.35, backlog=None, seed=0) -> pd.DataFrame:
    """Buildings demolished in one year.

    standing: building_id, zone, construction_year, priority, floor_area. volume: floor area of the renewal program.
    backlog: {building_id: bonus} for buildings drawn earlier that could not be funded.
    """
    s = standing
    f = s.floor_area.to_numpy(float)
    h = annual_hazard(year - s.construction_year.to_numpy(float), scale, shape)
    p = volume_factor * h * spatial_weight(s.priority, s.zone, h, f, kappa, z_clip)
    if backlog:
        p = p * (1 + s.building_id.map(backlog).fillna(0).to_numpy(float))
    p = np.clip(p, 0, p_max)
    ids = s.building_id.to_numpy(np.int64)
    hit = np.flatnonzero(uniform_draws(ids, year, seed) < p)
    if f[hit].sum() > volume:
        hit = hit[np.lexsort((ids[hit], -p[hit]))]
        hit = hit[: int(np.searchsorted(np.cumsum(f[hit]), volume, side="right"))]
    return s.iloc[np.sort(hit)]
