"""Annual loop of the future-city generator.

Each year: (1) draw the buildings that are demolished; (2) set the net floor area to add; (3) share it among planning
zones in proportion to the satellite-observed growth, weighted by data confidence, coverage and floor area; (4) place it on
the demolished sites of each zone, first by replacement with several buildings, then by taller rebuilding on the same
footprint. Demolition that the budget of a year cannot fund is deferred with a raised probability. Every site is
redeveloped at most once, and floor area that does not fit is left unbuilt.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import floor

import numpy as np
import pandas as pd

from .demand import net_addition
from .hazard import draw_demolitions, weibull_scale
from .layout import TOLERANCE, LayoutRules, place_infill, replace_site


@dataclass(frozen=True)
class PathwayRules:
    """Planning rules and lifetimes. Defaults: plan-consistent pathway (Supplementary Note 3)."""
    story_heights: dict = field(default_factory=lambda: {"residential": 3.0, "commercial": 4.5, "default": 4.0})
    mean_lifetime: float = 34.0           # years
    weibull_shape: float = 3.5
    kappa: float = 0.8                    # strength of the satellite signal within a zone
    z_clip: float = 3.0
    demolition_factor: float = 3.0        # scales the hazard; the renewal program still limits the demolished area
    max_annual_probability: float = 0.35
    backlog_bonus: float = 0.5
    max_zone_growth: float = 0.50         # annual addition / floor area of the zone
    min_site_gain: float = 200.0          # m2
    replacement_intensity: float = 2.5    # target floor area / old floor area
    min_site_footprint: float = 400.0     # m2
    max_site_stories: int = 3
    latest_site_year: int = 2000          # construction year of sites that may be replaced by several buildings
    added_stories: int = 2                # taller rebuilding on the same footprint
    layout: LayoutRules = LayoutRules()

    def story_height(self, use):
        return self.story_heights.get(use, self.story_heights["default"])


@dataclass
class Pathway:
    stock: pd.DataFrame          # future buildings with lineage
    events: pd.DataFrame         # one row per redeveloped site
    ledger: pd.DataFrame         # one row per year


def prepare_stock(buildings: pd.DataFrame, rules: PathwayRules, seed: int) -> pd.DataFrame:
    """Derived fields of the present stock (see docs/inputs.md for the required columns)."""
    b = buildings.sort_values("building_id", kind="stable").reset_index(drop=True).copy()
    if b.building_id.duplicated().any():
        raise ValueError("building_id must be unique")
    if "eligible" not in b:
        b["eligible"] = True
    b["footprint"] = [g.area for g in b.geometry] if "footprint" not in b else b.footprint.clip(lower=0)
    h = b.use.map(rules.story_height)
    b["stories"] = np.maximum(1, np.round(b.height / h)).astype(int)
    b["floor_area"] = b.footprint * b.stories
    support = b.confidence.clip(0, 1).fillna(0) * b.coverage.clip(0, 1).fillna(0)
    ok = b.volume_growth.notna() & (support > 0) & (b.floor_area > 0)
    b["score"] = np.where(ok, b.volume_growth.fillna(0) * support, 0.0)
    b["priority"] = 0.0
    for rows in b.groupby("zone").indices.values():
        r = rows[ok.to_numpy()[rows]]
        if len(r) >= 2:
            b.loc[r, "priority"] = b.score[r] - np.average(b.score[r], weights=b.floor_area[r])
    b["tiebreak"] = np.random.default_rng(seed).random(len(b))
    b["in_pool"] = ok & b.eligible.astype(bool) & (b.footprint > 0) & (b.construction_year > 0)   # unknown year: never drawn
    return b


def allocate_to_zones(standing: pd.DataFrame, target, max_growth, zones) -> dict:
    """Share the net addition among zones that have demolished sites this year."""
    z = pd.DataFrame({"area": standing.floor_area, "w": standing.score.clip(lower=0) * standing.floor_area}).groupby(standing.zone).sum()
    z = z[z.index.isin(zones)]
    if target <= 0 or z.empty:
        return {}
    w = z.w if z.w.sum() > 0 else z.area
    return np.minimum(w / w.sum() * target, max_growth * z.area).to_dict()


def place_in_zone(sites: pd.DataFrame, budget: float, rules: PathwayRules) -> list:
    """Spend the budget of one zone on its demolished sites."""
    left, events, used = float(budget), [], set()
    cand = sites[(sites.footprint >= rules.min_site_footprint) & (sites.stories <= rules.max_site_stories)
                 & (sites.construction_year <= rules.latest_site_year)]
    cand = cand.sort_values(["priority", "footprint", "tiebreak", "building_id"], ascending=[False, False, True, True], kind="stable")
    for s in cand.itertuples():
        if left < rules.min_site_gain:
            break
        new = replace_site(s.geometry, s.floor_area, rules.replacement_intensity * s.floor_area, left, s.stories,
                           rules.story_height(s.use), rules.layout)
        if new is None or new.net_gain < rules.min_site_gain:
            continue
        events.append(dict(building_id=s.building_id, zone=s.zone, kind="replacement", stories=new.stories,
                           n_buildings=len(new.footprints), floor_area=new.floor_area, net_gain=new.net_gain, footprints=new.footprints))
        used.add(s.building_id)
        left -= new.net_gain
    rest = sites[~sites.building_id.isin(used)].sort_values(["priority", "tiebreak", "building_id"], ascending=[False, True, True], kind="stable")
    for s in rest.itertuples():
        if left <= TOLERANCE:
            break
        room = max(0, floor(rules.layout.max_height / rules.story_height(s.use) - s.stories + 1e-9))
        k = next((k for k in range(min(rules.added_stories, room), 0, -1) if k * s.footprint <= left + TOLERANCE), 0)
        if k:
            events.append(dict(building_id=s.building_id, zone=s.zone, kind="taller_rebuilding", stories=s.stories + k, n_buildings=1,
                               floor_area=s.footprint * (s.stories + k), net_gain=k * s.footprint, footprints=[s.geometry]))
            left -= k * s.footprint
    return events


def generate_pathway(buildings: pd.DataFrame, requirement: pd.DataFrame, rules: PathwayRules = PathwayRules(), seed: int = 2035,
                     vacant_parcels: pd.DataFrame | None = None, infill_share: float = 1.0) -> Pathway:
    """Future stock at the last year of `requirement` (output of demand.annual_requirement)."""
    b = prepare_stock(buildings, rules, seed)
    scale = weibull_scale(rules.mean_lifetime, rules.weibull_shape)
    free, backlog, events, ledger, unused = b.in_pool.to_numpy(copy=True), {}, [], [], {}
    for year, need in requirement.iterrows():
        standing = b[free]
        if standing.empty:
            break
        drawn = draw_demolitions(standing, int(year), need.demolition, scale, rules.weibull_shape, rules.kappa, rules.z_clip,
                                 rules.demolition_factor, rules.max_annual_probability, backlog, seed)
        target = net_addition(need, float(drawn.floor_area.sum()))
        budget = allocate_to_zones(standing, target, rules.max_zone_growth, set(drawn.zone))
        placed = []
        for zone, sites in drawn.groupby("zone", sort=True):
            if budget.get(zone, 0) > 0:
                new = place_in_zone(sites, budget[zone], rules)
                unused[zone] = unused.get(zone, 0.0) + budget[zone] - sum(e["net_gain"] for e in new)
                placed += new
        done = {e["building_id"] for e in placed}
        free &= ~b.building_id.isin(done).to_numpy()
        backlog = {k: v for k, v in backlog.items() if k not in done}
        backlog.update({i: rules.backlog_bonus for i in drawn.building_id if i not in done})
        events += [dict(e, year=int(year)) for e in placed]
        ledger.append(dict(year=int(year), drawn=len(drawn), demolished=len(done), demolished_floor_area=float(b.floor_area[b.building_id.isin(done)].sum()),
                           target=target, net_floor_area=sum(e["net_gain"] for e in placed), deferred=len(backlog)))
    events = pd.DataFrame(events, columns=["year", "building_id", "zone", "kind", "stories", "n_buildings", "floor_area", "net_gain", "footprints"])
    stock = _future_stock(b, events, rules)
    if vacant_parcels is not None and len(vacant_parcels) and len(events):
        infill = place_infill(vacant_parcels, b, rules.story_height, events.groupby("year").floor_area.sum(), unused, infill_share, seed)
        infill.insert(0, "building_id", [f"infill-{i}" for i in range(len(infill))])
        stock = pd.concat([stock, infill.assign(origin="infill", parent_id=None)], ignore_index=True)
    return Pathway(stock, events, pd.DataFrame(ledger).set_index("year"))


def _future_stock(b: pd.DataFrame, events: pd.DataFrame, rules: PathwayRules) -> pd.DataFrame:
    cols = ["building_id", "geometry", "use", "stories", "height", "footprint", "floor_area", "zone", "construction_year", "origin", "parent_id"]
    kept = b[~b.building_id.isin(events.building_id)].assign(origin="kept", parent_id=lambda d: d.building_id)[cols]
    use, new = b.set_index("building_id").use, []
    for e in events.itertuples():
        h = rules.story_height(use[e.building_id])
        for j, g in enumerate(e.footprints):
            new.append((f"{e.building_id}-{e.year}-{j}", g, use[e.building_id], e.stories, e.stories * h, g.area, g.area * e.stories,
                        e.zone, e.year, e.kind, e.building_id))
    return pd.concat([kept, pd.DataFrame(new, columns=cols)], ignore_index=True) if new else kept.reset_index(drop=True)
