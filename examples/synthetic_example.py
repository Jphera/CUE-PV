"""Complete run of the method on an invented city. All numbers are made up; none comes from the study.

    python examples/synthetic_example.py

The city has 1,600 rectangular buildings. A simple formula stands in for EnergyPlus: demand follows floor area, and the
yield of a roof falls when taller buildings stand within 60 m. With real data, replace `simulate` by building energy
simulations with explicit neighbor shading.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cuepv import metrics, pv, reweighting, transfer, uncertainty  # noqa: E402
from cuepv.generator import PathwayRules, annual_requirement, floor_area_need, generate_pathway  # noqa: E402
from cuepv.generator.demand import per_capita_area  # noqa: E402
from cuepv.generator.layout import select_vacant_parcels  # noqa: E402

PITCH, CELL = 60.0, 300.0          # m: spacing of the sites, size of the analysis cells


def invented_city(side=40, seed=1):
    r = np.random.default_rng(seed)
    n = side * side
    x, y = (np.arange(n) % side) * PITCH, (np.arange(n) // side) * PITCH
    w, d = r.uniform(16, 44, n), r.uniform(12, 36, n)
    inner = np.hypot(x - x.mean(), y - y.mean()) < 0.3 * side * PITCH
    height = np.where(inner, r.choice([12, 18, 30, 54], n), r.choice([3, 6, 9, 18], n)).astype(float)
    b = pd.DataFrame({"building_id": np.arange(n), "geometry": [box(a, c, a + p, c + q) for a, c, p, q in zip(x, y, w, d)],
                      "height": height, "use": r.choice(["residential", "office", "commercial"], n, p=[.6, .25, .15]),
                      "construction_year": r.choice([0, 1985, 1992, 1998, 2004, 2012], n)})
    vacant = r.random(n) < 0.04
    parcels = pd.DataFrame({"geometry": [box(a, c, a + 45, c + 45) for a, c in zip(x[vacant], y[vacant])]})
    b = b[~vacant].reset_index(drop=True)
    b["zone"] = cell_id(b, 4 * CELL)
    signal = cell_id(b, CELL / 2)
    growth = pd.Series(r.normal(0.04, 0.08, signal.nunique()), index=signal.unique())
    b["volume_growth"], b["confidence"], b["coverage"] = signal.map(growth), 0.9, 1.0
    return b, parcels


def cell_id(b, size):
    c = [g.centroid for g in b.geometry]
    return pd.Series([f"{int(p.x // size)}_{int(p.y // size)}" for p in c], index=b.index)


def simulate(stock, warming=0.0):
    """Stand-in for EnergyPlus: annual demand and generation (kWh) of each building."""
    s = stock.assign(footprint=[g.area for g in stock.geometry])
    s["floor_area"] = s.footprint * s.height / 3.0
    use = s.use.map({"residential": 60.0, "office": 80.0, "commercial": 110.0})
    s["cooling"] = 0.28 * use * s.floor_area * (1 + 0.20 * warming)
    s["heating"] = 0.20 * use * s.floor_area * (1 - 0.12 * warming)
    s["demand"] = 0.52 * use * s.floor_area + s.cooling + s.heating
    xy = np.array([(g.centroid.x, g.centroid.y) for g in s.geometry])
    h = s.height.to_numpy()
    near = cKDTree(xy).query_ball_point(xy, 60.0)
    taller = np.array([np.clip(h[i] - h[k], 0, None).sum() for k, i in enumerate(near)])
    s["panel_area"] = 0.35 * s.footprint
    s["generation"] = s.panel_area * 0.20 * 1100 * np.exp(-taller / 400.0) * (1 - 0.003 * warming)
    return s


def to_cells(s):
    c = cell_id(s, CELL)
    t = s.groupby(c)[["floor_area", "panel_area", "generation", "demand", "cooling", "heating"]].sum()
    return t.join(reweighting.classify_cells(s.assign(cell=c, height_m=s.height, footprint_m2=s.footprint)))


def hourly_weather(mean, seasonal, seed):
    """8,760 invented hours: air temperature, irradiance and wind."""
    r, t = np.random.default_rng(seed), pd.date_range("2001-01-01", periods=8760, freq="h")
    day, hour = t.dayofyear.to_numpy(), t.hour.to_numpy()
    air = mean - seasonal * np.cos(2 * np.pi * (day - 15) / 365) + 4 * np.sin(2 * np.pi * (hour - 9) / 24) + r.normal(0, 1.5, 8760)
    z = transfer.solar_zenith(30.0, 120.0, 8, pd.Series(t.month), pd.Series(t.day), hour + 1)
    ghi = np.clip(np.cos(np.radians(z)), 0, None) * 900 * r.uniform(.4, 1, 8760)
    return pd.DataFrame({"air_temperature_c": air, "ghi_wm2": ghi, "zenith": z, "wind_speed_ms": r.uniform(.5, 6, 8760)})


def main():
    # 1. Present city and the floor area it will need
    city, parcels = invented_city()
    years = range(2025, 2051)
    floor = [g.area for g in city.geometry] * city.height / 3.0
    res = city.use == "residential"
    need = floor_area_need(years, floor[res].sum(), floor[~res].sum(), {2025: 50e3, 2050: 53e3},
                           per_capita_area(years, 2025, 35.0, 42.0, 15.0), 1.03 ** np.arange(26), 0.5)
    requirement = annual_requirement(need, demolition_volume=0.01 * floor.sum())

    # 2. Future stock
    parcels = select_vacant_parcels(parcels, city.assign(footprint=[g.area for g in city.geometry]))
    path = generate_pathway(city, requirement, PathwayRules(demolition_factor=4.0), seed=1, vacant_parcels=parcels)
    print("future stock:", path.stock.origin.value_counts().to_dict())

    # 3. Generation and demand, present and future
    today, future, warm = simulate(city), simulate(path.stock), simulate(city, warming=4.0)
    s0, s1 = (metrics.pv_share(q.generation, q.demand) for q in (today, future))
    print(f"floor area +{100 * (future.floor_area.sum() / today.floor_area.sum() - 1):.1f}%, rooftop PV share {100 * s0:.1f}% -> {100 * s1:.1f}%")
    parts = metrics.decompose_change(today.sum(numeric_only=True), future.sum(numeric_only=True))
    print("change in ln(share):", {k: round(float(v), 3) for k, v in parts.items()})

    # 4. Hourly generation of one roof with the physical PV model
    w = hourly_weather(16.0, 12.0, 2)
    w["roof_total_wm2"], w["roof_beam_wm2"] = w.ghi_wm2, 0.55 * w.ghi_wm2
    w["cos_incidence"] = np.cos(np.radians(np.minimum(w.zenith, 90)))
    print(f"one 100 m2 roof array: {pv.hourly_generation(w, 100.0).generation_kwh.sum():.0f} kWh per year")

    # 5. Elasticities and transfer to another city
    now_cells, future_cells = to_cells(today), to_cells(future)
    union = now_cells.index.union(future_cells.index)
    table = transfer.fit_elasticities(now_cells.reindex(union), future_cells.reindex(union))
    print(table.round(2).to_string())
    elasticities = transfer.ZoneElasticities(table)
    response = transfer.end_use_response(today.sum(numeric_only=True), warm.sum(numeric_only=True))
    bases = {k: transfer.calibrate_base(w.air_temperature_c, response[f"k_{k}"], k) for k in ("cool", "heat")}
    other = pd.DataFrame({"lcz": [3, 5, 6, 8], "surface": [4e6, 6e6, 9e6, 5e6], "volume": [2.4e7, 7e7, 5e7, 3e7]})
    hot = hourly_weather(24.0, 6.0, 3)
    climate = transfer.end_use_climate(hot.air_temperature_c, w.air_temperature_c, response, bases)
    e = transfer.city_elasticities(transfer.zone_totals(other), elasticities, sun_factor=0.9)
    warming = np.random.default_rng(4).normal(1.5, 0.3, 60).clip(0.5)
    for electric in (True, False):
        loss = metrics.log_warming(warming, response["k_pv"], climate.k_load(electric))
        x = transfer.warming_equivalent_growth(e["generation"], e["demand"], loss)
        print(f"other city, heating {'electric' if electric else 'not electric'}: share elasticity {e['share']:.2f}, "
              f"warming-equivalent growth {100 * np.median(x):.1f}%")

    # 6. Four drivers with uncertainty, and the reweighting comparison
    draws = uncertainty.driver_attribution(s0, 1.8, s1 / s0, (.245, .275), (.0015, .0027), warming, response["k_pv"], response["k_load"], 33.0, rng=5)
    print("drivers (points):", {k: round(100 * float(np.median(draws[k])), 2) for k in uncertainty.DRIVERS})
    c = reweighting.compare(now_cells, future_cells)
    print(f"change in share: {100 * c['change_simulated']:.2f} points from buildings, {100 * c['change_reweighted']:.2f} from reweighting")


if __name__ == "__main__":
    main()
