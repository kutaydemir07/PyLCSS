# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Calculate the stiffness tables of the lattice cells.

    python scripts/homogenize_cells.py results [family ...]

Each family takes about ten minutes and is saved in the folder ``results``. Finished families are
not calculated again. ``--write`` puts the saved tables into ``manufacturing/cell_material_data.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pylcss.cae.design_studio.topology_optimization.manufacturing import cell_material_data  # noqa: E402
from pylcss.cae.design_studio.topology_optimization.manufacturing.cell_geometry import lowest_density  # noqa: E402
from pylcss.cae.design_studio.topology_optimization.manufacturing.cell_material import (  # noqa: E402
    HOMOGENIZED_CELL_FAMILIES,
    TABLE_RESOLUTION,
    limit_to_bounds,
    solid_cubic_constants,
    unit_cell,
)
from pylcss.cae.design_studio.topology_optimization.manufacturing.homogenization import homogenize_cell  # noqa: E402

#: More samples at low density, where lattices are used and the curve bends most.
DENSITIES = (0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.75, 0.90)
POISSON = (0.30, 0.40)
#: The change with the Poisson's ratio is a ratio of two solutions and needs no fine cell.
COARSE_RESOLUTION = 48

HEADER = '''# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Homogenized stiffness of the lattice cells, for a Young's modulus of 1.

Written by ``scripts/homogenize_cells.py``; do not edit by hand. The rows of a cell are its relative
densities, then C11, C12 and C44 for the first Poisson's ratio, then the same for the second.
"""

'''


def constants(family: str, density: float, voxels: int, poisson: float) -> np.ndarray:
    cell = homogenize_cell(unit_cell(family, density, voxels), young=1.0, poisson=poisson, cubic=True)
    return np.array(limit_to_bounds(cell.c11, cell.c12, cell.c44, cell.relative_density, poisson))


def table(family: str, saved: dict) -> list[list[float]]:
    """Rows of one family. ``saved`` maps a density to its constants at the first Poisson's ratio."""
    columns = []
    for requested in DENSITIES:
        if requested <= lowest_density(family):
            continue
        density = float(unit_cell(family, requested).mean())
        fine = saved.get(f"{density:.6f}")
        if fine is None:
            fine = constants(family, requested, TABLE_RESOLUTION, POISSON[0])
        change = (constants(family, requested, COARSE_RESOLUTION, POISSON[1])
                  / constants(family, requested, COARSE_RESOLUTION, POISSON[0]))
        columns.append([density, *fine, *(np.asarray(fine) * change)])
        print(f"{family} {density:.3f}", np.round(columns[-1][1:4], 6), np.round(change, 4), flush=True)
    columns.append([1.0, *solid_cubic_constants(POISSON[0]), *solid_cubic_constants(POISSON[1])])
    return np.transpose(columns).tolist()


def write_tables(folder: Path) -> None:
    lines = [HEADER, f"TABLE_POISSON = {POISSON}\n\nCELL_LAWS: dict[str, tuple[tuple[float, ...], ...]] = {{\n"]
    for family in HOMOGENIZED_CELL_FAMILIES:
        rows = json.loads((folder / f"{family}.json").read_text("utf-8"))
        lines.append(f'    "{family}": (\n')
        lines.extend("        (" + ", ".join(f"{value:.5g}" for value in row) + "),\n" for row in rows)
        lines.append("    ),\n")
    lines.append("}\n")
    Path(cell_material_data.__file__).write_text("".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("families", nargs="*", default=HOMOGENIZED_CELL_FAMILIES)
    parser.add_argument("--write", action="store_true", help="write the saved tables into the program")
    arguments = parser.parse_args()
    arguments.folder.mkdir(parents=True, exist_ok=True)
    for family in arguments.families:
        target = arguments.folder / f"{family}.json"
        if not target.exists():
            target.write_text(json.dumps(table(family, {})), encoding="utf-8")
    if arguments.write:
        write_tables(arguments.folder)


if __name__ == "__main__":
    main()
