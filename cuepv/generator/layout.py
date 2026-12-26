"""What is built: geometry of replacement buildings and of infill buildings (flat-roofed blocks, LoD1).

Coordinates must be projected, in meters, with the y axis toward north.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import shapely
from shapely import affinity
from shapely.geometry import Polygon
from shapely.strtree import STRtree

TOLERANCE = 1e-6


@dataclass(frozen=True)
class LayoutRules:
    setback: float = 3.0              # m, from the site boundary
    side_gap: float = 6.0             # m, east-west gap between new buildings
    min_gap: float = 6.0              # m, smallest north-south gap
    sun_spacing: float = 1.0          # north-south gap / building height
    min_stories: int = 4
    max_stories: int = 12
    max_buildings: int = 6
    min_footprint: float = 20.0       # m2
    min_side: float = 4.5             # m
    max_side: float = 40.0            # m
    max_height: float = 150.0         # m
    shrink: tuple = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)


@dataclass
class SiteLayout:
    footprints: list = field(default_factory=list)
    stories: int = 0
    floor_area: float = 0.0
    net_gain: float = 0.0


def _site_frame(interior):
    """Origin, axes and size of the minimum rotated rectangle; the y axis is the one closer to north-south."""
    r = interior.minimum_rotated_rectangle
    if r.geom_type != "Polygon":
        return None
    c = np.asarray(r.exterior.coords[:4], float)
    a, b = c[1] - c[0], c[3] - c[0]
    la, lb = float(np.hypot(*a)), float(np.hypot(*b))
    if la <= 0 or lb <= 0:
        return None
    a, b = a / la, b / lb
    return (c[0], b, a, lb, la) if abs(a[1]) > abs(b[1]) else (c[0], a, b, la, lb)


def replace_site(site, old_floor_area, target_floor_area, budget, old_stories, story_height, rules=LayoutRules()):
    """Two or more equal-height rectangular buildings inside a cleared site; None if no layout adds floor area.

    All story numbers and grids of up to `max_buildings` are tried; the layout whose floor area is closest to the
    target is kept, and buildings are dropped from its end while the gain exceeds the remaining budget.
    """
    if site is None or site.is_empty or site.area <= 0:
        return None
    inner = site.buffer(-rules.setback)
    if inner.is_empty or inner.area < 2 * rules.min_footprint:
        return None
    shapely.prepare(inner)
    frame = _site_frame(inner)
    if frame is None or min(frame[3:]) < rules.min_side:
        return None
    origin, ex, ey, width, depth = frame
    best, best_key = None, None
    for stories in range(max(rules.min_stories, int(old_stories) + 1), rules.max_stories + 1):
        height = stories * story_height
        if height > rules.max_height + 1e-9:
            break
        if inner.area * stories <= old_floor_area + TOLERANCE:
            continue
        gap_y = max(rules.min_gap, rules.sun_spacing * height)
        for nx in range(1, rules.max_buildings + 1):
            for ny in range(1, rules.max_buildings + 1):
                if not 2 <= nx * ny <= rules.max_buildings:
                    continue
                sw, sd = (width - (nx - 1) * rules.side_gap) / nx, (depth - (ny - 1) * gap_y) / ny
                if sw < rules.min_side or sd < rules.min_side:
                    continue
                bw, bd = min(sw, rules.max_side), min(sd, rules.max_side)
                if bw * bd < rules.min_footprint:
                    continue
                placed = []
                for j in range(ny):
                    for i in range(nx):
                        for k in rules.shrink:
                            w, d = bw * k, bd * k
                            if w < rules.min_side or d < rules.min_side or w * d < rules.min_footprint:
                                break
                            p = origin + ex * (i * (sw + rules.side_gap) + (sw - w) / 2) + ey * (j * (sd + gap_y) + (sd - d) / 2)
                            box = Polygon([p, p + ex * w, p + ex * w + ey * d, p + ey * d])
                            if inner.contains(box):
                                placed.append(box)
                                break
                if len(placed) < 2:
                    continue
                area = float(sum(b.area for b in placed)) * stories
                if area <= old_floor_area + TOLERANCE:
                    continue
                key = (abs(area - target_floor_area), len(placed), stories, nx, ny)
                if best_key is None or key < best_key:
                    best, best_key = SiteLayout(placed, stories, area, area - old_floor_area), key
    if best is None:
        return None
    while len(best.footprints) > 2 and best.net_gain > budget + TOLERANCE:
        best.floor_area -= best.footprints.pop().area * best.stories
        best.net_gain = best.floor_area - old_floor_area
    return best if TOLERANCE < best.net_gain <= budget + TOLERANCE else None


# ------------------------------------------------------------------ infill on vacant parcels
def infill_footprint(parcel, coverage=0.35, setback=3.0, min_area=100.0, min_side=6.0):
    """Oriented rectangle that covers a given share of a vacant parcel, or None."""
    inner = parcel.buffer(-setback)
    if inner.is_empty:
        return None
    if inner.geom_type == "MultiPolygon":
        inner = max(inner.geoms, key=lambda g: g.area)
    rect = inner.minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        return None
    k = min(1.0, (coverage * parcel.area / rect.area) ** 0.5)
    rect = affinity.scale(rect, k, k, origin="centroid")
    for _ in range(12):
        if rect.within(inner.buffer(TOLERANCE)):
            break
        rect = affinity.scale(rect, 0.9, 0.9, origin="centroid")
    else:
        return None
    c = np.asarray(rect.exterior.coords, float)
    sides = np.hypot(*np.diff(c, axis=0).T)
    return rect if rect.area >= min_area and sides.min() >= min_side else None


def select_vacant_parcels(parcels: pd.DataFrame, buildings: pd.DataFrame, radius=300.0, min_coverage=0.10, tall=12.0,
                          tall_radius=150.0, min_tall=3) -> pd.DataFrame:
    """Vacant parcels enclosed by the built fabric: enough building coverage and enough tall buildings nearby."""
    from scipy.spatial import cKDTree
    xy = lambda g: np.array([(p.x, p.y) for p in (q.centroid for q in g)])
    at, pts = xy(parcels.geometry), xy(buildings.geometry)
    area = buildings.footprint.to_numpy(float)
    coverage = np.array([area[i].sum() for i in cKDTree(pts).query_ball_point(at, radius)]) / (np.pi * radius**2)
    high = pts[buildings.height.to_numpy(float) >= tall]
    n_tall = np.array([len(i) for i in cKDTree(high).query_ball_point(at, tall_radius)]) if len(high) else np.zeros(len(at))
    return parcels[(coverage >= min_coverage) & (n_tall >= min_tall)].reset_index(drop=True)


def place_infill(parcels: pd.DataFrame, buildings: pd.DataFrame, story_height, new_area_by_year: pd.Series, zone_room: dict,
                 selected_share=1.0, seed=0, neighbors=8, min_stories=3, max_stories=18, min_gap=6.0, **footprint_rules) -> pd.DataFrame:
    """One building on each selected vacant parcel.

    Use: most common use of the nearest buildings. Stories: their median height, reduced until the height does not exceed
    the gap to the nearest building. Construction year follows the pathway's own curve of new floor area, and floor
    area counts against the unused budget of the zone. One random number per parcel makes pathways nested:
    `selected_share` below 1 takes a subset of the same parcels.
    """
    from scipy.spatial import cKDTree
    shape = [infill_footprint(p, **footprint_rules) for p in parcels.geometry]
    shape = [s for s in shape if s is not None]
    if not shape:
        return pd.DataFrame(columns=["geometry", "use", "stories", "height", "footprint", "floor_area", "zone", "construction_year"])
    pts = np.array([(p.x, p.y) for p in (g.centroid for g in buildings.geometry)])
    here = np.array([(p.x, p.y) for p in (s.centroid for s in shape)])
    near = np.atleast_2d(cKDTree(pts).query(here, k=min(neighbors, len(pts)))[1].reshape(len(shape), -1))
    use = [pd.Series(buildings.use.to_numpy()[i]).mode().iloc[0] for i in near]
    height = np.median(buildings.height.to_numpy(float)[near], axis=1)
    valid = [g if g.is_valid else g.buffer(0) for g in buildings.geometry]
    gap = STRtree(valid).query_nearest(shape, return_distance=True, all_matches=False)[1]
    h = np.array([story_height(u) for u in use])
    stories = np.minimum(np.clip(np.round(height / h), min_stories, max_stories), np.floor(gap / h)).astype(int)
    u = np.random.default_rng(seed).random(len(shape))
    share = (new_area_by_year.cumsum() / new_area_by_year.sum()).to_numpy()
    year = new_area_by_year.index.to_numpy()[np.minimum(np.searchsorted(share, u / selected_share), len(share) - 1)]
    zone, room, rows = buildings.zone.to_numpy()[near[:, 0]], dict(zone_room), []
    for i in np.argsort(u):
        area = shape[i].area * stories[i]
        if u[i] > selected_share or gap[i] < min_gap or stories[i] < 2 or room.get(zone[i], 0.0) < area:
            continue
        room[zone[i]] -= area
        rows.append(dict(geometry=shape[i], use=use[i], stories=int(stories[i]), height=float(stories[i] * h[i]),
                         footprint=shape[i].area, floor_area=area, zone=zone[i], construction_year=int(year[i])))
    return pd.DataFrame(rows)
