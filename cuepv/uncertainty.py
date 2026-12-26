"""Monte Carlo propagation for the four drivers (reference city) and for the transfer to other cities.

The ranges combine the spread of climate models with judgment-based ranges; the results are sensitivity ranges and
not statistical confidence intervals.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import attribute_to_drivers, log_warming
from .pv import Module, technology_factor
from .transfer import EndUseClimate, warming_equivalent_growth

DRIVERS = ("deployment", "technology", "redevelopment", "warming")


def driver_attribution(start_share, deployment, redevelopment, efficiency, coefficient, warming, k_pv, k_load,
                       module_temperature, reference: Module = Module(), deployment_spread=(0.9, 1.1),
                       sensitivity_spread=(0.85, 1.15), n=20000, rng=None) -> dict:
    """Attribution of the change in rooftop PV share to the four drivers with propagated uncertainty.

    start_share            share at the start year
    deployment             factor of panel area relative to the start year
    redevelopment          factor of the share from the building-resolved future stock
    efficiency, coefficient  (low, high) of the future module; coefficient as positive loss per kelvin
    warming                local warming of each climate-model run (K); resampled
    module_temperature     irradiance-weighted module temperature at present (deg C)
    """
    rng = np.random.default_rng(rng)
    eta = rng.uniform(*efficiency, n)
    beta = rng.uniform(*coefficient, n)
    cover = deployment * rng.uniform(*deployment_spread, n)
    dt = rng.choice(np.asarray(warming, float), n)
    s = rng.uniform(*sensitivity_spread, n)
    tech = technology_factor(Module(eta, beta), module_temperature + dt, reference)
    climate = np.exp(log_warming(dt, s * k_pv, s * k_load))
    parts, end = attribute_to_drivers(np.vstack([cover, tech, np.full(n, redevelopment), climate]), start_share)
    out = dict(zip(DRIVERS, parts))
    out["technology_redevelopment_warming"] = parts[1:].sum(0)
    out["end_share"], out["redevelopment_to_warming"] = end, parts[2] / parts[3]
    return out


def summarize(draws, percentiles=(50, 5, 95)) -> dict:
    """Percentiles and share of positive draws for each quantity."""
    return {k: {**{f"p{p}": float(np.percentile(v, p)) for p in percentiles}, "share_positive": float(np.mean(v > 0))}
            for k, v in draws.items()}


@dataclass
class TransferInputs:
    """Inputs of the joint uncertainty analysis. n_c = number of cities; H = levels of residential heating and cooling.

    area, yield_        {stock: (n_c,)} weighted elasticities of panel area and of PV yield before the sun-angle factor
    demand              {(stock, h): (n_c,)} weighted demand elasticity when residential heating and cooling is scaled by h
    climate             {h: EndUseClimate} end uses of the cities for the same scaling
    residential_cooling {h: float} residential share of cooling in the reference city
    sun_factor          (n_c,)
    warming             (n_runs, n_c) local warming in each climate-model run (K)
    ownership           (n_c,) share of households with air conditioning; nan = no data
    system_response     {True/False: (n_c,)} change in system electricity load per kelvin, with / without electric heating
    """
    area: dict
    yield_: dict
    demand: dict
    climate: dict
    residential_cooling: dict
    sun_factor: np.ndarray
    warming: np.ndarray
    ownership: np.ndarray
    system_response: dict


ALL_SOURCES = ("climate_models", "growth", "demand", "warming")


def transfer_draws(inp: TransferInputs, k_pv, main="2050", other="2035", levels=(1.0, 0.75, 0.5), sources=ALL_SOURCES,
                   n=10000, rng=42) -> dict:
    """Joint draws for all cities; within a draw, the same factors apply to every city.

    Sources (others stay at their central value):
      climate_models  one climate-model run per draw
      growth          roof and shade elasticities x U(0.5, 1.5) each; strength of the sun-angle factor U(0, 2);
                      weight between the two stocks U(0, 1)
      demand          demand elasticity x U(0.85, 1.15)
      warming         k_PV U(0.21, 0.40) % per K; residential heating and cooling x U(0.5, 1); with probability 0.5 the
                      transferred response with air-conditioner ownership (weight U(0, 1); U(0.05, 0.90) for cities
                      without data), otherwise the response of system load divided by a building share U(0.3, 0.6)
    Returns share_elasticity (n, n_c) and x_star {electric_heating: (n, n_c)} as fractions.
    """
    r = np.random.default_rng(rng)
    nc = len(inp.sun_factor)

    def u(low, high, source, central):
        v = r.uniform(low, high, n)
        return v if source in sources else np.full(n, float(central))

    run = r.integers(0, len(inp.warming), n)
    m_area, m_yield = u(.5, 1.5, "growth", 1), u(.5, 1.5, "growth", 1)
    strength, w = u(0, 2, "growth", 1), u(0, 1, "growth", 0)
    m_demand = u(.85, 1.15, "demand", 1)
    kp = -u(.0021, .0040, "warming", -k_pv)
    h = u(.5, 1., "warming", 1)
    own_weight, share = u(0, 1, "warming", 0), u(.3, .6, "warming", .5)
    use_system = (r.random(n) < .5) & ("warming" in sources)
    own_missing = r.uniform(.05, .90, (n, nc))

    hi = np.where(h >= levels[1], 1, 2)                           # interpolate linearly between the simulated levels
    t = (np.array([levels[i - 1] for i in hi]) - h) / (levels[0] - levels[1])

    def between(f):
        stack = np.stack([np.broadcast_to(np.asarray(f(v), float), (nc,)) for v in levels])
        return (1 - t)[:, None] * stack[hi - 1] + t[:, None] * stack[hi]

    mix = lambda q: (1 - w)[:, None] * q[main] + w[:, None] * q[other]
    a = m_area[:, None] * mix(inp.area) + m_yield[:, None] * mix(inp.yield_) * (1 + strength[:, None] * (inp.sun_factor - 1))
    d = {s: between(lambda v, s=s: inp.demand[(s, v)]) for s in (main, other)}
    b = m_demand[:, None] * mix(d)
    climate = EndUseClimate(*(between(lambda v, c=c: getattr(inp.climate[v], c)) for c in ("cooling", "heating", "other", "k_cool", "k_heat")))
    residential = between(lambda v: inp.residential_cooling[v])
    owned = np.where(np.isnan(inp.ownership), own_missing, inp.ownership)
    owned = 1 - own_weight[:, None] * (1 - owned)
    dt = inp.warming[run] if "climate_models" in sources else np.broadcast_to(np.median(inp.warming, 0), (n, nc))
    out = {}
    for electric in (True, False):
        k = climate.k_load(electric, 1 - residential + residential * owned)
        k = np.where(use_system[:, None], np.asarray(inp.system_response[electric]) / share[:, None], k)
        out[electric] = warming_equivalent_growth(a, b, log_warming(dt, kp[:, None], k))
    return {"share_elasticity": a - b, "x_star": out, "uses_system_load": use_system}
