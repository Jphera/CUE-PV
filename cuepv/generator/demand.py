"""How much floor area is needed (main-text equation 2) and how much is demolished and built each year."""
from __future__ import annotations

import numpy as np
import pandas as pd


def interpolate(anchors: dict, years):
    """Linear interpolation between anchor years."""
    k = sorted(anchors)
    return np.interp(list(years), k, [anchors[i] for i in k])


def per_capita_area(years, start_year, start_value, asymptote, half_life):
    """Residential floor area per resident that closes half of its gap to `asymptote` every `half_life` years."""
    y = np.asarray(list(years), float)
    return asymptote - (asymptote - start_value) * 0.5 ** ((y - start_year) / half_life)


def floor_area_need(years, residential_0, nonresidential_0, population: dict, per_capita, gdp_index, elasticity) -> pd.DataFrame:
    """Total floor area by year, relative to the stock of the first year.

    population: anchors {year: residents}; per_capita: m2 per resident by year; gdp_index: real GDP index by year.
    """
    years = list(years)
    pop, pc, gdp = interpolate(population, years), np.asarray(per_capita, float), np.asarray(gdp_index, float)
    res = residential_0 * (pop * pc) / (pop[0] * pc[0])
    non = nonresidential_0 * (gdp / gdp[0]) ** elasticity
    return pd.DataFrame({"residential": res, "nonresidential": non, "total": res + non, "population": pop,
                         "per_capita_area": pc}, index=pd.Index(years, name="year"))


def annual_requirement(need: pd.DataFrame, demolition_volume) -> pd.DataFrame:
    """Inputs of the planner for every year after the first.

    demolition_volume: floor area demolished per year by the renewal program (number or series by year).
    planned_new = net growth of the need + demolition; residents_area = area needed by added residents.
    """
    d = pd.Series(demolition_volume, index=need.index[1:], dtype=float) if np.isscalar(demolition_volume) else pd.Series(demolition_volume).reindex(need.index[1:]).astype(float)
    added = need.population.diff().clip(lower=0).iloc[1:]
    return pd.DataFrame({"demolition": d, "planned_new": (need.total.diff().iloc[1:] + d).clip(lower=0),
                         "residents_area": added * need.per_capita_area.iloc[1:]})


def net_addition(requirement_of_year, demolished_floor_area: float) -> float:
    """Net floor area to add: gross construction is at least the demolished area plus the area for new residents."""
    gross = max(requirement_of_year.planned_new, demolished_floor_area + requirement_of_year.residents_area)
    return max(0.0, gross - demolished_floor_area)
