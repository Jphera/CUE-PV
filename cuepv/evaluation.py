"""Tests of the transfer, of the demand response and of PV yield against independent data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .transfer import fit_elasticities

# ------------------------------------------------------------------ held-out districts


def predict_log_change(now: pd.DataFrame, floor_area_future, el: pd.DataFrame, zone="lcz") -> float:
    """ln(S1/S0) predicted from zone elasticities and the future floor area of the same cells."""
    g = now.assign(f1=floor_area_future).groupby(zone)[["floor_area", "demand", "generation", "f1"]].sum()
    x = g.f1 / g.floor_area - 1
    e = el.reindex(g.index)
    p = (g.generation * (1 + e.eps_generation.fillna(0) * x)).sum() / g.generation.sum()
    d = (g.demand * (1 + e.eps_demand.fillna(1) * x)).sum() / g.demand.sum()
    return float(np.log(p / d))


def district_holdout(now: pd.DataFrame, future: pd.DataFrame, district="district", n_splits=200, seed=42) -> dict:
    """Fit elasticities on a random half of the districts and predict each district of the other half.

    now: cells with floor_area, demand, generation, panel_area, lcz and the district; future: same cells and quantities.
    """
    names = sorted(now[district].dropna().unique())
    rng, obs, pred = np.random.default_rng(seed), [], []
    q = ["floor_area", "demand", "generation", "panel_area"]
    now, future = now.copy(), future.reindex(now.index)[q].fillna(0)
    now[q] = now[q].fillna(0)
    for _ in range(n_splits):
        train = set(rng.choice(names, len(names) // 2, replace=False))
        m = now[district].isin(train)
        el = fit_elasticities(now[m], future[m])
        for name in names:
            if name in train:
                continue
            s = now[district] == name
            a, b = now[s], future[s]
            obs.append(np.log(b.generation.sum() / a.generation.sum()) - np.log(b.demand.sum() / a.demand.sum()))
            pred.append(predict_log_change(a, b.floor_area, el))
    obs, pred = np.array(obs), np.array(pred)
    return {"observed": obs, "predicted": pred, "mean_absolute_error": float(np.abs(obs - pred).mean()),
            "r2": float(1 - ((obs - pred) ** 2).sum() / ((obs - obs.mean()) ** 2).sum())}


# ------------------------------------------------------------------ load-temperature response of a power system
def load_temperature_fit(load: pd.Series, temperature: pd.Series, holidays=(), n_boot=200, seed=1) -> dict:
    """Change in electricity load per kelvin from hourly load and air temperature (local-time index, same hours).

    Daily mean load is regressed on daily mean heating and cooling degrees with year, weekday and holiday effects.
    Balance temperatures come from a grid search; slopes are kept non-negative. The response is that of the fitted
    load to a uniform +1 K shift of temperature. 5-95% range: bootstrap of calendar weeks.
    """
    h = pd.DataFrame({"load": load, "t": temperature}).dropna()
    h = h[h.load > 0]
    day = h.groupby(h.index.normalize()).agg(load=("load", "mean"), n=("load", "size"))
    keep = (day.n >= 20) & day.load.between(0.5 * day.load.median(), 2 * day.load.median())
    day = day[keep]
    hourly = [np.asarray(v) for v in h.t.groupby(h.index.normalize()).apply(list).reindex(day.index)]
    off = pd.DatetimeIndex(holidays)
    fixed = [(day.index.year == y).astype(float) for y in sorted(set(day.index.year))]
    fixed += [(day.index.dayofweek == k).astype(float) for k in range(1, 7)]
    fixed += [day.index.isin(off).astype(float)] if day.index.isin(off).any() else []
    fixed, y = np.column_stack(fixed), day.load.to_numpy()

    def degrees(heat_base, cool_base, shift=0.0):
        return np.array([[np.clip(heat_base - v - shift, 0, None).mean(), np.clip(v + shift - cool_base, 0, None).mean()] for v in hourly])

    def solve(x, f, target):
        use = [0, 1]
        while True:
            design = np.column_stack([x[:, use], f])
            b = np.linalg.lstsq(design, target, rcond=None)[0]
            slopes = np.zeros(2)
            slopes[use] = b[:len(use)]
            if (slopes >= 0).all():
                return slopes, float(((target - design @ b) ** 2).sum())
            use = [i for i in use if slopes[i] >= 0]

    def search(heat, cool, best=(np.inf, None)):
        for hb in heat:
            for cb in cool:
                if cb >= hb + 2:
                    err = solve(degrees(hb, cb), fixed, y)[1]
                    best = min(best, (err, (hb, cb)), key=lambda q: q[0])
        return best

    best = search(np.arange(6, 20.01, 1), np.arange(14, 28.01, 1))
    hb, cb = best[1]
    best = search(np.arange(hb - 1, hb + 1.01, .25), np.arange(cb - 1, cb + 1.01, .25), best)
    hb, cb = best[1]
    x, x1 = degrees(hb, cb), degrees(hb, cb, 1.0)
    slopes, err = solve(x, fixed, y)
    response = lambda b, i: float((b * (x1[i] - x[i]).sum(0)).sum() / y[i].sum())
    every = np.arange(len(y))
    iso = day.index.isocalendar()
    week = (iso.year * 100 + iso.week).to_numpy(int)
    rng, names, boot = np.random.default_rng(seed), np.unique(week), []
    for _ in range(n_boot):
        i = np.concatenate([np.flatnonzero(week == w) for w in rng.choice(names, len(names))])
        boot.append(response(solve(x[i], fixed[i], y[i])[0], i))
    low, high = np.percentile(boot, [5, 95]) if n_boot else (np.nan, np.nan)
    return {"response_per_kelvin": response(slopes, every), "p5": float(low), "p95": float(high), "heat_base": float(hb),
            "cool_base": float(cb), "r2": float(1 - err / ((y - y.mean()) ** 2).sum()), "n_days": int(len(y)),
            "cooling_share": float(slopes[1] * x[:, 1].sum() / y.sum()), "heating_share": float(slopes[0] * x[:, 0].sum() / y.sum())}


# ------------------------------------------------------------------ PV yield chain
def unshaded_yield(weather: pd.DataFrame, latitude, longitude, altitude=0.0, tilt=0.0, azimuth=180.0, module=None):
    """Annual yield (kWh per kWp) of an unshaded panel, from typical-year weather.

    weather: time-zone-aware hourly index at mid-hour with ghi_wm2, dni_wm2, dhi_wm2, air_temperature_c, wind_speed_ms.
    Comparing a tilted, a flat and the simulated (flat and shaded) panel separates mounting and shading losses.
    Requires pvlib.
    """
    import pvlib
    from .pv import Module, incidence_modifier, module_temperature
    module = module or Module()
    sun = pvlib.location.Location(latitude, longitude, altitude=altitude).get_solarposition(weather.index)
    ghi, dni, dhi = (weather[c].clip(lower=0) for c in ("ghi_wm2", "dni_wm2", "dhi_wm2"))
    poa = pvlib.irradiance.get_total_irradiance(tilt, azimuth, sun.apparent_zenith, sun.azimuth, dni, ghi, dhi,
                                                dni_extra=pvlib.irradiance.get_extra_radiation(weather.index), model="perez", albedo=0.2)
    theta = pvlib.irradiance.aoi(tilt, azimuth, sun.apparent_zenith, sun.azimuth).clip(upper=90)
    g = poa.poa_direct.fillna(0) * incidence_modifier(theta) + poa.poa_diffuse.fillna(0) * float(incidence_modifier(60.0))
    t = module_temperature(g, weather.air_temperature_c, weather.wind_speed_ms, module)
    return float((g * (1 - module.temperature_coefficient * (t - 25))).sum() / 1000 * module.system_factor)
