import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cuepv.generator import PathwayRules, annual_requirement, floor_area_need, generate_pathway
from cuepv.generator.affected import affected_buildings
from cuepv.generator.hazard import annual_hazard, spatial_weight, weibull_scale
from cuepv.generator.layout import LayoutRules, infill_footprint, replace_site


def small_city(n=900, seed=3):
    r = np.random.default_rng(seed)
    x, y = (np.arange(n) % 30) * 60.0, (np.arange(n) // 30) * 60.0
    return pd.DataFrame({"building_id": np.arange(n), "geometry": [box(a, b, a + w, b + d) for a, b, w, d in zip(x, y, r.uniform(15, 45, n), r.uniform(12, 45, n))],
                         "height": r.choice([3.0, 6.0, 9.0, 18.0, 36.0], n), "use": r.choice(["residential", "office"], n),
                         "construction_year": r.choice([0, 1985, 1995, 2010], n), "zone": (x // 600).astype(int),
                         "volume_growth": r.normal(0.03, 0.06, n), "confidence": 0.8, "coverage": 1.0})


@pytest.fixture(scope="module")
def result():
    b = small_city()
    years = range(2025, 2046)
    need = floor_area_need(years, 6e5, 4e5, {2025: 2e4, 2045: 2.2e4}, np.linspace(30, 34, 21), 1.03 ** np.arange(21), 0.5)
    req = annual_requirement(need, 30000.0)
    rules = PathwayRules(demolition_factor=4.0)
    return b, req, rules, generate_pathway(b, req, rules, seed=11)


def test_floor_area_balance(result):
    b, req, rules, p = result
    h = b.use.map(rules.story_height)
    before = (np.array([g.area for g in b.geometry]) * np.maximum(1, np.round(b.height / h))).sum()
    assert len(p.events) > 20
    assert p.stock.floor_area.sum() == pytest.approx(before + p.events.net_gain.sum(), rel=1e-9)
    assert (p.ledger.net_floor_area <= p.ledger.target + 1e-6).all()


def test_each_site_once_and_lineage(result):
    b, _, _, p = result
    assert not p.events.building_id.duplicated().any()
    kept = p.stock[p.stock.origin == "kept"]
    assert set(kept.building_id) | set(p.events.building_id) == set(b.building_id)
    assert set(p.stock.parent_id) == set(b.building_id)
    unknown = set(b.building_id[b.construction_year == 0])
    assert not unknown & set(p.events.building_id)


def test_demolition_stays_within_renewal_program(result):
    _, req, _, p = result
    assert (p.ledger.demolished_floor_area <= req.demolition.reindex(p.ledger.index) + 1e-6).all()


def test_result_does_not_depend_on_row_order(result):
    b, req, rules, p = result
    q = generate_pathway(b.sample(frac=1, random_state=0), req, rules, seed=11)
    pd.testing.assert_frame_equal(p.events.drop(columns="footprints"), q.events.drop(columns="footprints"))


def test_replacement_respects_site_and_spacing():
    site, rules = box(0, 0, 90, 120), LayoutRules()
    new = replace_site(site, 10800.0, 27000.0, 1e9, 1, 3.0, rules)
    assert new and 2 <= len(new.footprints) <= rules.max_buildings
    assert unary_union(new.footprints).within(site.buffer(-rules.setback + 1e-6))
    for i, a in enumerate(new.footprints):
        for c in new.footprints[i + 1:]:
            same_row = abs(a.centroid.y - c.centroid.y) < 1
            assert a.distance(c) >= (rules.side_gap if same_row else new.stories * 3.0) - 1e-6


def test_hazard_matches_weibull_survival():
    shape, scale = 3.5, weibull_scale(34.0, 3.5)
    ages = np.arange(1, 120)
    survival = np.cumprod(1 - annual_hazard(ages, scale, shape))
    np.testing.assert_allclose(survival, np.exp(-(ages / scale) ** shape), rtol=1e-9, atol=1e-12)
    assert survival.sum() + 0.5 == pytest.approx(34.0, abs=0.1)


def test_spatial_weight_keeps_zone_total():
    r = np.random.default_rng(0)
    z, h, f, s = r.integers(0, 4, 500), r.random(500) * 0.05, r.uniform(50, 5000, 500), r.normal(size=500)
    w = spatial_weight(s, z, h, f, kappa=0.8)
    for k in range(4):
        m = z == k
        assert (w * h * f)[m].sum() == pytest.approx((h * f)[m].sum())
        assert np.corrcoef(s[m], w[m])[0, 1] > 0.8


def test_infill_covers_requested_share():
    parcel = box(0, 0, 60, 50)
    assert infill_footprint(parcel).area == pytest.approx(0.35 * parcel.area, rel=1e-6)
    assert infill_footprint(box(0, 0, 12, 12)) is None


def test_affected_buildings():
    stock = pd.DataFrame({"building_id": ["1", "2", "3", "4-2030-0"], "origin": ["kept", "kept", "kept", "taller_rebuilding"], "parent_id": ["1", "2", "3", "4"]})
    pairs = lambda *p: pd.DataFrame(p, columns=["target_id", "shading_id"])
    a = affected_buildings(stock, pairs(("2", "4")), pairs(("1", "4-2030-0"), ("2", "3")))
    assert a.set_index("building_id").reason.to_dict() == {"1": "shading changed", "2": "shading changed", "4-2030-0": "new"}
