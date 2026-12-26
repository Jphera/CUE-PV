"""Reweighting of today's building types, compared with the building-resolved future stock.

Every cell keeps its future floor area but receives today's mean generation and demand per unit floor area of the local
climate zone it will belong to. The method has no explicit geometry and is used only for comparison.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def classify_cell(mean_height, p90_height, footprint_m2, n_buildings) -> int:
    """Building-based local climate zone of one grid cell (0 = low plants).

    Density is the number of buildings per square kilometer of building footprint.
    """
    density = n_buildings / max(footprint_m2 / 1e6, 1e-4)
    compact, mid = density >= 1200, 450 <= density < 1200
    if compact:
        for zone, height in ((1, 25), (2, 18), (3, 8)):
            if mean_height >= height:
                return zone
    elif mid:
        for zone, height in ((4, 25), (5, 12), (6, 6)):
            if mean_height >= height:
                return zone
    else:
        if mean_height >= 4:
            return 9
        if p90_height < 4:
            return 0
    return 8


def classify_cells(buildings: pd.DataFrame, cell="cell") -> pd.DataFrame:
    """Zone and mean height of every cell. buildings: height_m, footprint_m2 and the cell identifier."""
    g = buildings.groupby(cell).agg(n=("height_m", "size"), mean_height=("height_m", "mean"),
                                    p90=("height_m", lambda h: np.nanpercentile(h, 90)), footprint=("footprint_m2", "sum"))
    g["lcz"] = [classify_cell(m, p, a, n) for m, p, a, n in zip(g.mean_height, g.p90, g.footprint, g.n)]
    return g[["lcz", "mean_height"]]


def compare(now: pd.DataFrame, future: pd.DataFrame) -> dict:
    """Change in rooftop PV share from reweighting and from the building-resolved stock.

    now, future: indexed by cell with floor_area, panel_area, generation, demand, lcz.
    """
    quantities = ["floor_area", "panel_area", "generation", "demand"]
    mean = now.groupby("lcz")[quantities].sum()
    both = now.add_suffix("_0").join(future.reindex(now.index).add_suffix("_1")).dropna(subset=["lcz_0", "lcz_1"])
    new, old, floor = mean.reindex(both.lcz_1), mean.reindex(both.lcz_0), both.floor_area_1.to_numpy()
    p, d = (floor * (new[c] / new.floor_area).to_numpy() for c in ("generation", "demand"))
    s0 = both.generation_0.sum() / both.demand_0.sum()
    simulated, reweighted = both.generation_1.sum() / both.demand_1.sum() - s0, p.sum() / d.sum() - s0
    out = {"share_now": s0, "change_simulated": simulated, "change_reweighted": reweighted,
           "overestimate": reweighted / simulated - 1}
    moved = (both.lcz_0 != both.lcz_1).to_numpy()
    out["cells_changing_zone"] = float(moved.mean())
    if moved.any():
        f0, f1 = both.floor_area_0[moved].sum(), both.floor_area_1[moved].sum()
        weight = lambda f, m: float((f.to_numpy() * (m.panel_area / m.floor_area).to_numpy()[moved]).sum() / f.sum())
        out["panel_per_floor_simulated"] = (both.panel_area_0[moved].sum() / f0, both.panel_area_1[moved].sum() / f1)
        out["panel_per_floor_reweighted"] = (weight(both.floor_area_0[moved], old), weight(both.floor_area_1[moved], new))
    return out
