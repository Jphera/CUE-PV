#!/usr/bin/env python3
"""Write one copy of the WRF urban parameter table for each rooftop PV layout (PV_FRAC_ROOF, main-text Table 1a).

Usage: python pv_roof_fractions.py URBPARM_LCZ.TBL output_folder
"""
import argparse
from pathlib import Path

# Panel-covered roof fraction for LCZ 1-10 and the asphalt class of the table.
LAYOUTS = {
    "none": [0.0] * 11,
    "lcz_differentiated": [0.40, 0.40, 0.20, 0.40, 0.40, 0.20, 0.20, 0.50, 0.10, 0.50, 0.0],
    "uniform_35": [0.35] * 10 + [0.0],
    "high_deployment": [0.80] * 10 + [0.0],
}


def write_tables(table: Path, output: Path):
    lines = table.read_text(encoding="utf-8").splitlines(keepends=True)
    at = [i for i, line in enumerate(lines) if line.lstrip().startswith("PV_FRAC_ROOF:")]
    if len(at) != 1:
        raise SystemExit(f"expected one PV_FRAC_ROOF line in {table}, found {len(at)}")
    for name, values in LAYOUTS.items():
        lines[at[0]] = "PV_FRAC_ROOF: " + ", ".join(f"{v:.2f}" for v in values) + "\n"
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "URBPARM_LCZ.TBL").write_text("".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_tables(args.table, args.output)
