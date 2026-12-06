# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Identity of the density studies.

Topology optimization and geometric lattice infill share result consumers.
Cell generation from a completed TopOpt result is a post-processing action.
"""

from __future__ import annotations

from typing import Any

TOPOLOGY_KIND = "topopt"
LATTICE_INFILL_KIND = "lattice"
DENSITY_STUDY_KINDS: frozenset[str] = frozenset({TOPOLOGY_KIND, LATTICE_INFILL_KIND})


def is_density_study(settings: Any) -> bool:
    """Return whether *settings* belong to a topology or lattice-infill study."""
    return getattr(settings, "KIND", "") in DENSITY_STUDY_KINDS


def is_topology_study(settings: Any) -> bool:
    return getattr(settings, "KIND", "") == TOPOLOGY_KIND


def is_lattice_infill(settings: Any) -> bool:
    """Return whether *settings* fill a body with a lattice instead of solving.

    A lattice infill shares the density pipeline and result payload but has
    no material, support or load, so analysis checks do not apply to it.
    """
    return getattr(settings, "KIND", "") == LATTICE_INFILL_KIND
