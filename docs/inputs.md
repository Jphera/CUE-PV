# Inputs

No research data are included. All inputs are pandas tables in the units below; `examples/synthetic_example.py` builds each of them for an invented city.

## Future-city generator

`generator.generate_pathway(buildings, requirement, rules, seed, vacant_parcels)`

**buildings** (one row per building)

| Column | Unit | Meaning |
|---|---|---|
| `building_id` | – | unique integer |
| `geometry` | m | footprint, shapely polygon, projected coordinates, y axis toward north |
| `height` | m | building height |
| `use` | – | function, for example `residential`, `commercial`, `office`; sets the story height |
| `construction_year` | year | 0 or missing = unknown; such buildings are never drawn for demolition |
| `zone` | – | planning zone in which new floor area is allocated |
| `volume_growth` | fraction | change in building volume observed in the building's cell; missing = no signal |
| `confidence` | 0–1 | reliability of the signal |
| `coverage` | 0–1 | part of the cell covered by the signal |
| `eligible` | bool | optional; False keeps the building out of redevelopment |

Buildings outside the coverage of the satellite data need a neutral value of `volume_growth`, for example the floor-area-weighted mean of the covered buildings.

**requirement** (one row per year; output of `annual_requirement`)

| Column | Unit | Meaning |
|---|---|---|
| `demolition` | m² yr⁻¹ | floor area demolished by the renewal program |
| `planned_new` | m² yr⁻¹ | growth of the total need plus demolition |
| `residents_area` | m² yr⁻¹ | floor area needed by added residents |

`floor_area_need` computes the total need from population, floor area per resident, a real GDP index and the GDP elasticity of non-residential floor area.

**vacant_parcels** (optional): `geometry` of vacant parcels. `layout.select_vacant_parcels` keeps parcels enclosed by the built fabric; it needs buildings with `geometry`, `footprint` (m²) and `height` (m).

**Output**: `Pathway.stock` (future buildings with `origin` = kept, replacement, taller_rebuilding or infill, and `parent_id`), `Pathway.events` and `Pathway.ledger`.

## Rooftop PV

`pv.hourly_generation(table, panel_area_m2, module)`

| Column | Unit | Meaning |
|---|---|---|
| `roof_total_wm2` | W m⁻² | total solar irradiance on the roof, with the shade of neighbors |
| `roof_beam_wm2` | W m⁻² | beam part |
| `cos_incidence` | – | cosine of the beam incidence angle on the roof |
| `air_temperature_c` | °C | outdoor air temperature |
| `wind_speed_ms` | m s⁻¹ | wind speed |

`pv.read_energyplus_roof` reads the first three from an EnergyPlus CSV that reports, hourly, *Surface Outside Face Incident Solar Radiation Rate per Area*, *Surface Outside Face Incident Beam Solar Radiation Rate per Area* and *Surface Outside Face Beam Solar Incident Angle Cosine Value* for surfaces whose name contains "roof". `pv.read_epw` reads the weather. Coverage ratios by building function are in `config/panel_coverage.yml`.

## Elasticities and transfer

**Reference city**: one table per stock, indexed by grid cell.

| Column | Unit | Meaning |
|---|---|---|
| `floor_area` | m² | footprint × height / 3 m |
| `panel_area` | m² | area of PV panels |
| `generation` | any energy unit | annual PV generation |
| `demand` | same unit | annual building electricity demand |
| `cooling`, `heating` | same unit | parts of demand (present stock, for the climate transfer) |
| `lcz` | 1–10 | local climate zone of the cell in the present stock |
| `district` | – | for the held-out test |

Run the present stock under the present climate and under uniform warming to obtain the responses per kelvin (`transfer.end_use_response`).

**Other cities**: a table of cells with `lcz`, `surface` (built-up surface, m²) and `volume` (building volume, m³), hourly weather (EPW), local warming of each climate-model run (K) and population. The article uses open data for these: GHSL built-up surface, volume and Urban Centre Database, the global map of local climate zones, TMYx weather files and the CMIP6 data of the IPCC AR6 WGI Atlas; sources are listed in its Data availability statement.

**Joint sensitivity analysis**: `uncertainty.TransferInputs` documents the arrays.

## Load–temperature response

`evaluation.load_temperature_fit` needs two hourly series with the same local-time index: electricity load (any power unit) and air temperature (°C), at least one full year.
