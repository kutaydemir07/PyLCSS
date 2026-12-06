# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Settings and run entry points of density studies (TopOpt, lattice infill)."""

from __future__ import annotations

from pylcss.cae.design_studio._lazy_imports import load_attribute, public_names

__all__ = [
    "LatticeInfillSettings",
    "TopologyOptimizationSettings",
]

_LAZY_EXPORTS = {
    "LatticeInfillSettings": (
        "pylcss.cae.design_studio.topology_optimization.integration.lattice_infill",
        "LatticeInfillSettings",
    ),
    "TopologyOptimizationSettings": (
        "pylcss.cae.design_studio.topology_optimization.integration.topology_settings",
        "TopologyOptimizationSettings",
    ),
}


def __getattr__(name: str) -> object:
    return load_attribute(name, _LAZY_EXPORTS, globals())


def __dir__() -> list[str]:
    return public_names(_LAZY_EXPORTS, globals())
