"""Transfer of building-resolved responses from one reference city to other cities.

Redevelopment (main-text equations 6 and 7). For each local climate zone k, elasticities of rooftop generation
and building demand to floor area growth are computed from two building-resolved stocks of the reference city:
    eps_k = (dZ_k / Z_k) / (dF_k / F_k)
The generation elasticity is the sum of a panel-area part (roof lost) and a yield part (new shade). For city c:
    ln S_R = ln[ sum_k P_k (1 + a_k x_k) / sum_k P_k ] - ln[ sum_k D_k (1 + eps_D,k x_k) / sum_k D_k ]
    a_k = eps_area,k + g_c * eps_yield,k
P_k, D_k: built surface and built volume by zone; g_c: sun-angle factor (shadow length relative to the reference city).

Warming (main-text equations 5 and 8). Cooling and heating respond to local degree-hours:
    k_load = (c_C k_C + e c_H k_H) / (c_O + c_C + e c_H)
    ln S_W = ln[ (1 + k_PV dT) / (1 + k_load dT) ]

Growth-independent metrics. Share elasticity: derivative of ln S_R at zero uniform growth. Warming-equivalent growth X*:
the uniform growth x at which ln S_R(x) = ln S_W. Because x is the same in all zones, the solution is closed-form:
    (1 + A x) / (1 + B x) = q = exp(ln S_W)   ->   X* = (q - 1) / (A - B q)
with A, B the weighted generation and demand elasticities. X* = 0 where warming does not lower the share.

Geometric baseline: generation and energy use per floor area fixed (A = 0, B = 1), so the share elasticity is -1.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ELASTICITIES = ["eps_area", "eps_yield", "eps_demand"]


# ------------------------------------------------------------------ elasticities of the reference city
def fit_elasticities(now: pd.DataFrame, future: pd.DataFrame, zone="lcz") -> pd.DataFrame:
    """Elasticities by zone from two stocks on the same grid cells.

    now, future: indexed by cell with floor_area, demand, generation, panel_area (cells built only in the future stock
    carry zeros in `now`, and the reverse); `now[zone]` gives the zone of each cell.
    """
    col = ["floor_area", "demand", "generation", "panel_area"]
    future = future.reindex(now.index)
    a = now[col].fillna(0).groupby(now[zone]).sum()
    b = future[col].fillna(0).groupby(now[zone]).sum()
    a = a[a.floor_area > 0]
    b = b.loc[a.index]
    x = b.floor_area / a.floor_area - 1
    ok = x > 1e-4
    d = (b / a - 1).div(x, axis=0)
    out = pd.DataFrame({"growth": x, "eps_generation": d.generation, "eps_area": d.panel_area,
                        "eps_yield": d.generation - d.panel_area, "eps_demand": d.demand})
    out.loc[~ok, out.columns[1:]] = np.nan
    out["demand_share"] = a.demand / a.demand.sum()
    return out


def end_use_response(present: pd.Series, warm: pd.Series, kelvin=4.0) -> dict:
    """Per-kelvin responses and end-use shares of the reference city.

    Both series need demand, cooling, heating and generation (annual city totals).
    """
    k = lambda c: (warm[c] / present[c] - 1) / kelvin
    return {"k_pv": k("generation"), "k_load": k("demand"), "k_cool": k("cooling"), "k_heat": k("heating"),
            "cool_share": present["cooling"] / present["demand"], "heat_share": present["heating"] / present["demand"]}


# ------------------------------------------------------------------ climate of each city
def degree_hours(temperature, base, kind):
    """Sum of hourly cooling ('cool') or heating ('heat') degrees relative to a base temperature."""
    t = np.asarray(temperature, float)
    return float(np.clip(t - base if kind == "cool" else base - t, 0, None).sum())


def calibrate_base(temperature, k_per_kelvin, kind, kelvin=4.0):
    """Base temperature at which degree-hours reproduce a simulated response to warming."""
    best, gap = np.nan, np.inf
    for base in np.arange(-5, 35, 0.05):
        d0 = degree_hours(temperature, base, kind)
        if d0 <= 0:
            continue
        k = (degree_hours(np.asarray(temperature, float) + kelvin, base, kind) / d0 - 1) / kelvin
        if abs(k - k_per_kelvin) < gap:
            best, gap = float(base), abs(k - k_per_kelvin)
    return best


def solar_zenith(latitude, longitude, utc_offset, month, day, hour):
    """Solar zenith angle (degrees) at the middle of each hour; `hour` is hour-ending (1-24)."""
    doy = pd.to_datetime(dict(year=2001, month=month, day=day)).dt.dayofyear.to_numpy()
    b = 2 * np.pi * (doy - 81) / 364
    equation_of_time = 9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)
    solar_time = np.asarray(hour, float) - 0.5 + (4 * (longitude - 15 * utc_offset) + equation_of_time) / 60
    decl = np.radians(23.45) * np.sin(2 * np.pi * (284 + doy) / 365)
    ha, phi = np.radians(15 * (solar_time - 12)), np.radians(latitude)
    cos_z = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)
    return np.degrees(np.arccos(np.clip(cos_z, -1, 1)))


def mean_shadow_length(zenith_deg, ghi, max_zenith=85.0):
    """Irradiance-weighted mean of tan(zenith); the sun-angle factor g is its ratio to the reference city."""
    z, w = np.asarray(zenith_deg, float), np.asarray(ghi, float)
    m = (z < max_zenith) & (w > 0)
    return float(np.average(np.tan(np.radians(z[m])), weights=w[m]))


@dataclass(frozen=True)
class EndUseClimate:
    """Cooling, heating and other use of a city, relative to the reference city's present demand."""
    cooling: np.ndarray
    heating: np.ndarray
    other: np.ndarray
    k_cool: np.ndarray
    k_heat: np.ndarray

    def k_load(self, electric_heating=True, cooling_scale=1.0):
        """Equation (8). cooling_scale: optional factor on cooling, for example air-conditioner ownership."""
        e = 1.0 if electric_heating else 0.0
        c = self.cooling * cooling_scale
        return (c * self.k_cool + e * self.heating * self.k_heat) / (self.other + c + e * self.heating)


def end_use_climate(temperature, reference_temperature, reference: dict, bases: dict, kelvin=4.0) -> EndUseClimate:
    """Scale the reference city's end uses to another city with degree-hours.

    reference: output of end_use_response; bases: {'cool': deg C, 'heat': deg C} from calibrate_base.
    """
    t = np.asarray(temperature, float)
    out = {}
    for kind in ("cool", "heat"):
        d = degree_hours(t, bases[kind], kind)
        out[kind] = (reference[f"{kind}_share"] * d / degree_hours(reference_temperature, bases[kind], kind),
                     (degree_hours(t + kelvin, bases[kind], kind) / d - 1) / kelvin if d > 0 else 0.0)
    return EndUseClimate(out["cool"][0], out["heat"][0], 1 - reference["cool_share"] - reference["heat_share"],
                         out["cool"][1], out["heat"][1])


# ------------------------------------------------------------------ city calculation
@dataclass
class ZoneElasticities:
    """Elasticity table indexed by zone, with rules for zones that have little or no stock in the reference city.

    fallback: zone -> zone whose values are used instead (LCZ 7 takes those of LCZ 3, LCZ 9 those of LCZ 6); any other
    zone missing from the table takes its demand-weighted mean.
    """
    table: pd.DataFrame
    fallback: dict = field(default_factory=lambda: {7: 3, 9: 6})

    def __post_init__(self):
        t = self.table.dropna(subset=ELASTICITIES)
        self.known = t[ELASTICITIES]
        self.mean = self.known.mul(t.demand_share, axis=0).sum() / t.demand_share.sum()

    def lookup(self, zones):
        z = pd.Series(list(zones)).map(lambda k: self.fallback.get(k, k))
        return self.known.reindex(z).fillna(self.mean).reset_index(drop=True)


def zone_totals(cells: pd.DataFrame) -> pd.DataFrame:
    """Built surface and built volume of a city by zone. cells: lcz, surface, volume."""
    return cells[cells.volume > 0].groupby("lcz")[["surface", "volume"]].sum()


def redevelopment_effect(totals: pd.DataFrame, el: ZoneElasticities, growth, sun_factor=1.0):
    """ln S_R of equation (7). growth: one number for all zones, or a series by zone."""
    e = el.lookup(totals.index)
    x = growth if np.isscalar(growth) else pd.Series(growth).reindex(totals.index).to_numpy(float)
    p, d = totals.surface.to_numpy(float), totals.volume.to_numpy(float)
    a = (e.eps_area + sun_factor * e.eps_yield).to_numpy()
    return float(np.log((p * (1 + a * x)).sum() / p.sum()) - np.log((d * (1 + e.eps_demand.to_numpy() * x)).sum() / d.sum()))


def city_elasticities(totals: pd.DataFrame, el: ZoneElasticities, sun_factor=1.0) -> dict:
    """Weighted elasticities of a city: roof lost, new shade, demand, and the resulting share elasticity."""
    e = el.lookup(totals.index)
    wp, wd = totals.surface.to_numpy(float) / totals.surface.sum(), totals.volume.to_numpy(float) / totals.volume.sum()
    roof, shade = float(wp @ e.eps_area), float(sun_factor * (wp @ e.eps_yield))
    demand = float(wd @ e.eps_demand)
    return {"roof": roof, "shade": shade, "generation": roof + shade, "demand": demand, "share": roof + shade - demand}


def uniform_growth_effect(generation, demand, x):
    """ln S_R for the same fractional growth x in all zones, from the weighted elasticities."""
    return np.log((1 + np.asarray(generation) * x) / (1 + np.asarray(demand) * x))


def warming_equivalent_growth(generation, demand, ln_warming, limit=1.0):
    """X*: uniform growth with the same effect on the share as warming. Infinite if above `limit`."""
    w = np.asarray(ln_warming, float)
    q = np.exp(np.minimum(w, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        x = (q - 1) / (generation - demand * q)
    return np.where(w >= 0, 0.0, np.where((x > 0) & (x <= limit), x, np.inf))


GEOMETRIC_BASELINE = {"generation": 0.0, "demand": 1.0}


def effect_ratio(ln_redevelopment, ln_warming):
    """R = |ln S_R| / |ln S_W|; infinite where warming does not lower the share (redevelopment is the only loss)."""
    w = np.asarray(ln_warming, float)
    with np.errstate(divide="ignore"):
        return np.where(w < 0, np.abs(ln_redevelopment) / np.abs(w), np.inf)


def population_covered(x_star, population, growth):
    """Share of the sample population in cities whose warming-equivalent growth is at most `growth`."""
    p = np.asarray(population, float)
    return float(p[np.asarray(x_star) <= growth].sum() / p.sum())
