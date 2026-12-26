"""Future-city generator: which buildings are kept, replaced or joined by new ones, year by year.

demand    floor area needed each year (main-text equation 2)
hazard    which buildings are demolished (main-text equation 3)
layout    geometry of replacement and infill buildings
planner   annual loop, allocation to planning zones, future stock with lineage
affected  buildings whose energy simulation must be repeated
"""
from .demand import annual_requirement, floor_area_need
from .planner import PathwayRules, Pathway, generate_pathway

__all__ = ["annual_requirement", "floor_area_need", "PathwayRules", "Pathway", "generate_pathway"]
