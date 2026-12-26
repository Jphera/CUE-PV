import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cuepv import evaluation, metrics, pv, reweighting, transfer, uncertainty

RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- PV
def test_module_at_standard_conditions():
    m = pv.Module()
    t_air = 25 - 1000 / (m.u0 + m.u1 * 2)                       # gives a module temperature of 25 deg C
    d = pd.DataFrame({"roof_total_wm2": [1000.0], "roof_beam_wm2": [1000.0], "cos_incidence": [1.0], "air_temperature_c": [t_air], "wind_speed_ms": [2.0]})
    out = pv.hourly_generation(d, 1.0, m)
    assert out.generation_kwh[0] == pytest.approx(m.efficiency * m.system_factor)
    hot = pv.hourly_generation(d.assign(air_temperature_c=t_air + 10), 1.0, m)
    assert hot.generation_kwh[0] / out.generation_kwh[0] == pytest.approx(1 - 10 * m.temperature_coefficient)


def test_technology_factor_matches_hourly_model():
    d = pd.DataFrame({"roof_total_wm2": [600.0], "roof_beam_wm2": [400.0], "cos_incidence": [0.8], "air_temperature_c": [28.0], "wind_speed_ms": [3.0]})
    a, b = (pv.hourly_generation(d, 1.0, pv.MODULE_PATHWAY[y]) for y in (2025, 2050))
    f = pv.technology_factor(pv.MODULE_PATHWAY[2050], a.module_temperature_c[0])
    assert b.generation_kwh[0] / a.generation_kwh[0] == pytest.approx(f)


def test_incidence_modifier():
    assert pv.incidence_modifier(0) == 1
    assert 0.85 < pv.incidence_modifier(60) < 1


# ---------------------------------------------------------------- metrics
def test_decomposition_adds_up():
    a = pd.Series(dict(generation=30.0, demand=100.0, panel_area=10.0, floor_area=500.0))
    b = pd.Series(dict(generation=28.0, demand=112.0, panel_area=9.5, floor_area=560.0))
    d = metrics.decompose_change(a, b)
    total = d.pop("total")
    assert sum(d.values()) == pytest.approx(total)
    assert total == pytest.approx(metrics.log_share_change(30, 100, 28, 112))


def test_attribution_adds_up():
    parts, end = metrics.attribute_to_drivers([1.6, 1.3, 0.86, 0.95], 0.3)
    assert parts.sum() == pytest.approx(end - 0.3)
    assert parts[2] < 0 < parts[0]


# ---------------------------------------------------------------- transfer
def table():
    return pd.DataFrame({"eps_area": [-.15, -.2, -.1], "eps_yield": [-.12, -.1, -.08], "eps_demand": [.86, .9, .98], "demand_share": [.2, .5, .3]}, index=[3, 5, 6])


def test_elasticities_recovered():
    now = pd.DataFrame({"lcz": [3, 3, 5, 5], "floor_area": [10., 20, 30, 40], "demand": [1., 2, 3, 4], "generation": [4., 3, 2, 1], "panel_area": [2., 2, 2, 2]})
    g, e = now.lcz.map({3: .1, 5: .2}), {"demand": .9, "generation": -.3, "panel_area": -.2}
    future = now.assign(floor_area=now.floor_area * (1 + g), **{k: now[k] * (1 + v * g) for k, v in e.items()})
    t = transfer.fit_elasticities(now, future)
    np.testing.assert_allclose(t[["eps_generation", "eps_area", "eps_yield", "eps_demand"]], [[-.3, -.2, -.1, .9]] * 2)


def test_closed_form_equals_numerical_root():
    el = transfer.ZoneElasticities(table())
    cells = transfer.zone_totals(pd.DataFrame({"lcz": [3, 5, 6, 8], "surface": [2., 3, 4, 1], "volume": [9., 30, 12, 5]}))
    e = transfer.city_elasticities(cells, el, 0.8)
    loss = float(metrics.log_warming(1.5, -.003, .029))
    root = brentq(lambda x: transfer.redevelopment_effect(cells, el, x, 0.8) - loss, 0, 1, xtol=1e-14)
    assert float(transfer.warming_equivalent_growth(e["generation"], e["demand"], loss)) == pytest.approx(root, abs=1e-10)
    step = 1e-6
    assert transfer.redevelopment_effect(cells, el, step, 0.8) / step == pytest.approx(e["share"], abs=1e-4)


def test_conventions_of_warming_equivalent_growth():
    x = transfer.warming_equivalent_growth(-.3, .9, [0.02, 0.0, -0.05, -3.0])
    assert x[0] == x[1] == 0 and 0 < x[2] < 1 and np.isinf(x[3])
    g = transfer.GEOMETRIC_BASELINE
    assert g["generation"] - g["demand"] == -1
    assert float(transfer.warming_equivalent_growth(**g, ln_warming=np.log(1 / 1.1))) == pytest.approx(0.1)
    assert transfer.population_covered([0, .05, .2], [1, 1, 2], .1) == 0.5
    assert np.isinf(transfer.effect_ratio(-.1, .02)) and transfer.effect_ratio(-.1, -.05) == pytest.approx(2)


def test_zones_without_stock():
    el = transfer.ZoneElasticities(table())
    t = el.lookup([7, 9, 1])
    assert t.eps_demand[0] == .86 and t.eps_demand[1] == .98 and t.eps_demand[2] == pytest.approx(.2 * .86 + .5 * .9 + .3 * .98)


def test_reference_city_keeps_its_own_demand_response():
    t = 16 + 12 * np.sin(np.arange(8760) / 8760 * 2 * np.pi) + RNG.normal(0, 4, 8760)
    ref = dict(k_cool=.2, k_heat=-.14, cool_share=.27, heat_share=.22)
    bases = {k: transfer.calibrate_base(t, ref[f"k_{k}"], k) for k in ("cool", "heat")}
    k = transfer.end_use_climate(t, t, ref, bases).k_load(True)
    assert k == pytest.approx(.27 * .2 - .22 * .14, abs=2e-4)


# ---------------------------------------------------------------- uncertainty
def transfer_inputs(nc=6):
    u = RNG.uniform
    levels = (1.0, .75, .5)
    climate = {h: transfer.EndUseClimate(h * u(.1, .6, nc), h * u(0, .4, nc), np.full(nc, .5), u(.1, .2, nc), -u(.1, .15, nc)) for h in levels}
    stocks = ("2050", "2035")
    return uncertainty.TransferInputs({s: -u(.1, .2, nc) for s in stocks}, {s: -u(.05, .12, nc) for s in stocks}, {(s, h): u(.85, .95, nc) for s in stocks for h in levels},
                                      climate, {1.0: .6, .75: .53, .5: .43}, u(.7, 1.2, nc), u(.8, 2.5, (20, nc)), np.r_[np.nan, u(.2, 1, nc - 1)],
                                      {True: u(0, .01, nc), False: u(.005, .015, nc)})


def test_joint_draws_reproducible_and_bounded():
    inp = transfer_inputs()
    a, b = (uncertainty.transfer_draws(inp, -.003, n=500) for _ in range(2))
    np.testing.assert_array_equal(a["x_star"][True], b["x_star"][True])
    assert (a["share_elasticity"] < 0).all() and (a["x_star"][False] >= 0).all()


def test_no_source_gives_central_case():
    inp = transfer_inputs()
    d = uncertainty.transfer_draws(inp, -.003, n=50, sources=())
    gen = inp.area["2050"] + inp.sun_factor * inp.yield_["2050"]
    np.testing.assert_allclose(d["share_elasticity"], np.tile(gen - inp.demand[("2050", 1.0)], (50, 1)))
    w = metrics.log_warming(np.median(inp.warming, 0), -.003, inp.climate[1.0].k_load(True))
    np.testing.assert_allclose(d["x_star"][True][0], transfer.warming_equivalent_growth(gen, inp.demand[("2050", 1.0)], w))


def test_driver_attribution_signs():
    d = uncertainty.driver_attribution(.3, 1.7, .87, (.24, .28), (.0015, .0027), [1., 1.5, 2.], -.003, .029, 33., n=2000, rng=1)
    s = uncertainty.summarize(d)
    assert s["redevelopment"]["p50"] < 0 < s["technology"]["p50"] and s["warming"]["p50"] < 0
    np.testing.assert_allclose(sum(d[k] for k in uncertainty.DRIVERS), d["end_share"] - .3)


# ---------------------------------------------------------------- reweighting and evaluation
def test_reweighting_is_exact_when_types_do_not_change():
    now = pd.DataFrame({"lcz": [3, 3, 5, 5], "floor_area": [1., 3, 5, 7]})
    intensity = {3: (.2, 20., 60.), 5: (.1, 9., 80.)}
    fill = lambda d: d.assign(**{c: d.floor_area * d.lcz.map(lambda k: intensity[k][i]) for i, c in enumerate(("panel_area", "generation", "demand"))})
    r = reweighting.compare(fill(now), fill(now.assign(floor_area=now.floor_area * [1, 2, 1, 1])))
    assert r["change_reweighted"] == pytest.approx(r["change_simulated"]) and r["cells_changing_zone"] == 0


def test_lcz_rules():
    assert reweighting.classify_cell(30, 60, 4e4, 60) == 1
    assert reweighting.classify_cell(14, 20, 4e4, 24) == 5
    assert reweighting.classify_cell(3, 3, 4e4, 10) == 0


def test_district_holdout_on_exact_responses():
    n = 400
    now = pd.DataFrame({"lcz": RNG.integers(1, 5, n), "district": RNG.integers(0, 8, n), "floor_area": RNG.uniform(1, 9, n)})
    now["demand"], now["generation"], now["panel_area"] = now.floor_area * 2, now.floor_area ** .5, now.floor_area ** .5 / 5
    g = now.lcz * .05
    future = now.assign(floor_area=now.floor_area * (1 + g), demand=now.demand * (1 + .9 * g), generation=now.generation * (1 - .3 * g), panel_area=now.panel_area * (1 - .2 * g))
    r = evaluation.district_holdout(now, future, n_splits=5)
    assert r["r2"] > .999999


def test_load_temperature_response_recovered():
    i = pd.date_range("2021-01-01", "2022-12-31 23:00", freq="h")
    t = pd.Series(14 - 11 * np.cos(2 * np.pi * (i.dayofyear - 15) / 365) + 4 * np.sin(2 * np.pi * (i.hour - 9) / 24) + RNG.normal(0, 2, len(i)), i)
    load = 100 + 1.5 * np.clip(t - 21, 0, None) + 0.8 * np.clip(13 - t, 0, None) - 6 * (i.dayofweek == 6) + RNG.normal(0, .5, len(i))
    r = evaluation.load_temperature_fit(load, t, n_boot=20)
    true = (1.5 * (np.clip(t + 1 - 21, 0, None) - np.clip(t - 21, 0, None)) + .8 * (np.clip(13 - t - 1, 0, None) - np.clip(13 - t, 0, None))).sum() / load.sum()
    assert r["response_per_kelvin"] == pytest.approx(true, rel=.05) and abs(r["cool_base"] - 21) <= .5 and abs(r["heat_base"] - 13) <= .5


# ---------------------------------------------------------------- files
def test_coverage_table():
    yaml = pytest.importorskip("yaml")
    c = yaml.safe_load((ROOT / "config" / "panel_coverage.yml").read_text(encoding="utf-8"))
    assert pv.panel_area([100.0, 100.0], ["school", "unknown"], c, "high_deployment").tolist() == [60.0, 60.0]
    assert all(v["lcz_differentiated"] < v["high_deployment"] for v in c.values())


def test_pathway_rules_file():
    yaml = pytest.importorskip("yaml")
    from cuepv.generator.layout import LayoutRules
    from cuepv.generator.planner import PathwayRules
    c = yaml.safe_load((ROOT / "config" / "generator_pathways.yml").read_text(encoding="utf-8"))
    r = {k: PathwayRules(**{**v, "layout": LayoutRules(**v["layout"])}) for k, v in c.items()}
    assert r["plan_consistent"] == PathwayRules() and r["accelerated_renewal"].layout.max_stories == 16


def test_wrf_tables(tmp_path):
    f = runpy.run_path(str(ROOT / "config" / "wrf" / "pv_roof_fractions.py"))
    f["write_tables"](ROOT / "config" / "wrf" / "URBPARM_LCZ.TBL", tmp_path)
    line = next(x for x in (tmp_path / "uniform_35" / "URBPARM_LCZ.TBL").read_text().splitlines() if x.startswith("PV_FRAC_ROOF:"))
    assert [float(v) for v in line.split(":")[1].split(",")] == [.35] * 10 + [0]


def test_example_runs():
    runpy.run_path(str(ROOT / "examples" / "synthetic_example.py"))["main"]()


def test_unshaded_yield():
    pytest.importorskip("pvlib")
    i = pd.date_range("2021-06-01 00:30", periods=240, freq="h", tz="Etc/GMT-8")
    sun = np.clip(np.sin((i.hour - 5) / 14 * np.pi), 0, None)
    w = pd.DataFrame({"ghi_wm2": 700 * sun, "dni_wm2": 500 * sun, "dhi_wm2": 250 * sun, "air_temperature_c": 25.0, "wind_speed_ms": 2.0}, i)
    flat = evaluation.unshaded_yield(w, 31.0, 121.0)
    assert 0.7 * w.ghi_wm2.sum() / 1000 < flat < w.ghi_wm2.sum() / 1000
