"""Buildings whose energy simulation must be repeated: new buildings, and kept buildings whose shading changed."""
from __future__ import annotations

import pandas as pd


def affected_buildings(stock: pd.DataFrame, shading_now: pd.DataFrame, shading_future: pd.DataFrame) -> pd.DataFrame:
    """stock: future stock with building_id, origin, parent_id. shading_*: pairs target_id, shading_id of buildings close
    enough to shade each other's roofs, before and after redevelopment (building identifiers of the respective stock).

    A kept building is affected if it is paired with a new building in the future, or was paired with a demolished one.
    All other buildings keep their present results.
    """
    new = set(stock.building_id[stock.origin != "kept"])
    kept = set(stock.building_id[stock.origin == "kept"])
    gone = set(stock.parent_id[stock.origin != "kept"].dropna())

    def partners(pairs, changed):
        a = pairs.target_id[pairs.shading_id.isin(changed)]
        b = pairs.shading_id[pairs.target_id.isin(changed)]
        return set(a) | set(b)

    touched = (partners(shading_future, new) | partners(shading_now, gone)) & kept
    reason = stock.building_id.map(lambda i: "new" if i in new else ("shading changed" if i in touched else None))
    return pd.DataFrame({"building_id": stock.building_id, "reason": reason}).dropna().reset_index(drop=True)
