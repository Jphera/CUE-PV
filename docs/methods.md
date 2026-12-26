# Methods and where they are implemented

Equation numbers refer to the article. Symbols: *S*, rooftop PV share; *P*, generation; *D*, electricity demand; *F*, floor area.

| Article | Function |
|---|---|
| Eq. (1), rooftop PV share | `metrics.pv_share`; split into floor area, panel area, yield and energy use intensity: `metrics.decompose_change`; variance across cells: `metrics.share_variance` |
| Eq. (2), floor area need | `generator.demand.floor_area_need`, `per_capita_area`, `annual_requirement` |
| Eq. (3), demolition probability | `generator.hazard.annual_hazard`, `spatial_weight`, `draw_demolitions` |
| What is built (replacement, taller rebuilding, infill) | `generator.planner.generate_pathway`, `generator.layout.replace_site`, `select_vacant_parcels`, `place_infill` |
| Buildings to simulate again | `generator.affected.affected_buildings` |
| Eq. (4), hourly generation | `pv.hourly_generation`; future modules: `pv.technology_factor`, `pv.MODULE_PATHWAY` |
| Eq. (5), climate factor | `metrics.log_warming`, `metrics.per_kelvin` |
| Four-driver attribution | `metrics.attribute_to_drivers`; Monte Carlo: `uncertainty.driver_attribution` |
| Eq. (6), elasticities by local climate zone | `transfer.fit_elasticities` |
| Eq. (7), change in share in another city | `transfer.redevelopment_effect`, `transfer.city_elasticities`; sun-angle factor: `transfer.mean_shadow_length` |
| Eq. (8), demand response to warming | `transfer.end_use_climate`, `EndUseClimate.k_load`; base temperatures: `transfer.calibrate_base` |
| Share elasticity and warming-equivalent growth | `transfer.city_elasticities`, `transfer.warming_equivalent_growth`, `transfer.population_covered` |
| Geometric baseline | `transfer.GEOMETRIC_BASELINE` |
| Ratio *R* of the two effects | `transfer.effect_ratio` |
| Joint sensitivity analysis of the transfer | `uncertainty.transfer_draws` |
| Comparison with reweighting of today's building types | `reweighting.compare`, `reweighting.classify_cells` |
| Held-out districts | `evaluation.district_holdout` |
| Response of electricity load to temperature | `evaluation.load_temperature_fit` |
| Unshaded PV yield chain | `evaluation.unshaded_yield` (needs pvlib) |

## Notes

**Order of the calculation.** (1) Simulate demand and roof irradiance of the present stock with EnergyPlus and neighbor shading. (2) Generate the future stock. (3) Simulate new buildings and kept buildings whose shading changed; all others keep their present results. (4) Compute generation and the share. (5) Fit elasticities by local climate zone and transfer them.

**Panel area and yield are kept apart.** The generation elasticity is the sum of a panel-area part (roof lost) and a yield part (new shade). Only the yield part is scaled by the sun-angle factor, because the loss of roof does not depend on latitude.

**Warming-equivalent growth.** With the same growth in every zone, equation (7) reduces to ln[(1 + A x)/(1 + B x)], so the solution is available in closed form. It is identical to the root found numerically. The value is 0 where warming does not lower the share, because redevelopment is then the only loss.

**Zones without stock in the reference city.** LCZ 7 takes the elasticities of LCZ 3 and LCZ 9 those of LCZ 6. Any other missing zone takes the demand-weighted mean.

**Generator.** The renewal program fixes the demolished floor area of each year. Drawn buildings are kept in order of probability until that area is reached. Sites that the year's budget cannot fund stay standing and have a higher probability in later years. Taller rebuilding means that the building is demolished and rebuilt on the same footprint with more stories. Floor area that does not fit is left unbuilt. All draws use a fixed seed and do not depend on the order of the rows.

**Uncertainty ranges** combine the spread of climate models with judgment-based ranges. They are sensitivity ranges, not statistical confidence intervals.

## External models

| Model | Use | Settings |
|---|---|---|
| WRF v4.5.2 (BEP+BEM, rooftop PV) | representative summer and winter weeks, 500 m | `config/wrf/` |
| EnergyPlus | hourly demand and roof irradiance of each building | see `docs/inputs.md` for the output variables that are read |

`config/wrf/URBPARM_LCZ.TBL` is based on the table distributed with WRF. The namelists describe the summer week (12–19 July 2021). The winter week (15–22 January 2021) uses the same settings with other dates. `config/wrf/scenarios.tsv` lists the ten combinations of climate and PV layout; `config/wrf/pv_roof_fractions.py` writes the urban parameter table of each layout.
