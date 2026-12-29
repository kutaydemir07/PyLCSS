# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Time step of automatic mass scaling.

The smallest elements set the time step of an explicit run. Radioss can hold a larger step by adding
mass to their nodes (/DT/NODA/CST), which the Altair Radioss User Guide recommends for most runs, as
long as the mass stays small. A nodal time step is sqrt(2 m / k), so a node needs its mass times
(step / own step)² for a larger step.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from pylcss.process_utils import windows_io_path

# Share of the mass of the structure that may be added before the impact. Elements that fold need
# more during the run; the check of the added mass allows 1 % in all.
_LARGEST_SHARE = 0.002
# The Starter lists about 100 nodes. The others can lie just above the last one, and all of them would
# need mass as soon as their elements shrink; 5 % below it, a pressed plate gains 0.1 % instead of 2.3 %.
_BELOW_THE_LAST = 0.95
_TABLE = re.compile(r"NODAL TIME STEP \(estimation\).*?NODE NUMBER\s*\n(.*?)\n\s*\n", re.DOTALL)


def _smallest_nodal_steps(listing: Path) -> tuple[np.ndarray, np.ndarray]:
    """The smallest nodal time steps in ms, ascending, and their nodes from 0, as the Starter lists them."""
    found = _TABLE.search(windows_io_path(listing).read_text(encoding="utf-8", errors="replace"))
    rows = np.array([line.split() for line in found[1].splitlines()], dtype=float) if found else np.empty((0, 2))
    return rows[:, 0], rows[:, 1].astype(int) - 1


def automatic_time_step(listing: Path, node_mass: np.ndarray) -> float:
    """Largest nodal time step in ms that adds little mass, among those that the Starter lists.

    The run then keeps this step while the elements fold.
    """
    steps, nodes = _smallest_nodal_steps(listing)
    # The nodes of spot welds are not in the mesh; the step stays below theirs.
    steps, nodes = (values[:np.argmax(np.append(nodes >= len(node_mass), True))] for values in (steps, nodes))
    if not steps.size:
        return 0.0
    added = [np.sum(node_mass[nodes[:row]] * ((step / steps[:row]) ** 2 - 1.0)) for row, step in enumerate(steps)]
    allowed = np.flatnonzero(np.array(added) <= _LARGEST_SHARE * np.sum(node_mass))
    return float(min(steps[allowed[-1]], _BELOW_THE_LAST * steps[-1]))
