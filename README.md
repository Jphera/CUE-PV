# CUE-PV: core code for "Urban redevelopment can rival climate warming in reducing rooftop solar share"

Code: MIT license (`LICENSE`)

CUE-PV (Co-evolving Urban Energy and Photovoltaics) measures how the rooftop PV share of a city, the ratio of annual rooftop generation to annual building electricity demand, changes with four drivers: deployment, module technology, redevelopment and climate warming. A generator turns planning policy, statistics and satellite observations into future building stocks, building by building. The responses of generation and demand are then transferred to other cities, which gives the warming-equivalent growth: the floor area growth that lowers the share as much as projected warming does.

This repository holds the core methods as a Python package. It contains no research data, results or plotting scripts. `docs/inputs.md` documents the inputs that users supply, and `examples/synthetic_example.py` runs the method from start to end on an invented city.

## Contents

| Path | Content |
|---|---|
| `cuepv/generator/` | Future-city generator: floor area need, demolition, replacement, taller rebuilding, infill, and the buildings to simulate again |
| `cuepv/pv.py` | Hourly rooftop PV generation from roof irradiance; module pathway |
| `cuepv/metrics.py` | Rooftop PV share, its decomposition and the attribution to four drivers |
| `cuepv/transfer.py` | Elasticities by local climate zone, transfer to other cities, warming-equivalent growth |
| `cuepv/uncertainty.py` | Monte Carlo propagation for the drivers and for the transfer |
| `cuepv/reweighting.py` | Reweighting of today's building types, for comparison |
| `cuepv/evaluation.py` | Held-out districts, response of electricity load to temperature, PV yield chain |
| `config/` | Panel coverage by building function, rules of the two redevelopment pathways, WRF v4.5.2 settings |
| `docs/` | `methods.md` links each equation of the article to its function; `inputs.md` lists tables, fields and units |
| `tests/` | Tests with constructed data |

## Installation

Python 3.10 or later.

```
git clone https://github.com/Jphera/CUE-PV.git
cd CUE-PV
pip install .
python examples/synthetic_example.py
```

`pip install ".[yield,test]"` adds pvlib, which only the PV yield chain needs, and pytest. `python -m pytest` runs the tests.

The urban-climate and building simulations need WRF v4.5.2 and EnergyPlus, which are distributed by their developers.

## Use with your own data

1. **Present city.** Prepare a table of buildings with footprint, height, function and, if known, construction year, in projected coordinates. Simulate demand and roof irradiance with EnergyPlus and explicit neighbor shading, for typical-year weather and for a warmer copy of it.
2. **Future city.** Compute the floor area need with `floor_area_need` and `annual_requirement`, then call `generate_pathway`. `affected_buildings` lists the buildings to simulate again.
3. **Share and drivers.** `pv.hourly_generation` converts roof irradiance into generation. `metrics` and `uncertainty.driver_attribution` give the share and its drivers.
4. **Other cities.** `transfer.fit_elasticities` gives the responses by local climate zone. `transfer.city_elasticities` and `transfer.warming_equivalent_growth` apply them to any city described by built-up surface and building volume per zone, weather and projected warming.

## Data availability

The building data of the study are licensed and are not included, and neither are outputs derived from them at building or grid level. Source Data for the figures are published with the article. The article lists the open data sets behind the global analysis. Scripts that operate directly on the licensed building data are available from the corresponding authors on reasonable request.

## Changes in 4.0.0

- The research scripts are replaced by a self-contained package with tests and a synthetic example.
- The transfer separates the loss of roof area from new shade, adds the warming-equivalent growth and the geometric baseline, and fits elasticities to floor area at 3 m per story.
- Plotting, data-download and data-specific scripts are no longer part of the repository.

## Citation

Please cite the article. Citation metadata are in `CITATION.cff`.
