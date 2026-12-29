# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Measured values and warnings of a lattice infill."""

from __future__ import annotations

from typing import Any

from pylcss.input_values import as_bool

from ..manufacturing.lattice_families import family_for
from ..verification.result_checks import ResultChecks

#: Difference between the built and the requested relative density that gives a warning.
DENSITY_TOLERANCE = 0.01
#: Share of the material that may be removed as loose pieces without a warning.
LOOSE_SHARE = 0.05


def _effective_stiffness(settings: Any, options: Any, density: float, *, graded: bool) -> dict[str, Any]:
    from ..geometry.lattice_stiffness import effective_stiffness

    if not as_bool(settings.get_property("infill_effective_stiffness")):
        return {}
    try:
        stiffness = effective_stiffness(options, density)
    except (ValueError, RuntimeError) as exc:
        return {"unavailable": str(exc)}
    if graded:
        stiffness["note"] = "For a graded infill, values of a cell at the mean density."
    return stiffness


def infill_report(settings: Any, plan: Any, options: Any, recovered: dict[str, Any]) -> dict[str, Any]:
    """What was asked for and what was built; the measured values are in ``recovered_shape``.

    The relative densities are those of the cells, without the skin and the non-design regions.
    """
    sizing, surface = recovered["lattice_sizing"], recovered["surface_quality"]
    connectivity = recovered["lattice_connectivity"]
    cells = sizing["cell_relative_density"]
    return {
        "pattern": options.display_name,
        "requested_relative_density": sizing["requested_cell_density"],
        "achieved_relative_density": cells,
        "cell_sizes": [plan.cells.x, plan.cells.y, plan.cells.z],
        "build_quality": str(settings.get_property("infill_build_quality")),
        "skin_thickness": plan.skin,
        "built_member": sizing["built_member"],
        "connected_bodies": surface["positive_outer_shell_count"],
        "enclosed_cavities": surface["negative_cavity_shell_count"],
        "removed_material_fraction": connectivity["removed_material_fraction"],
        "added_connections": bool(connectivity["repaired_samples"]),
        "effective_stiffness": _effective_stiffness(settings, options, cells,
                                                  graded=bool(sizing.get("grading"))) if cells else {},
    }


def check_infill(infill: dict[str, Any], part_bodies: int) -> ResultChecks:
    """Warn about what the user would not expect from their settings."""
    checks = ResultChecks()
    bodies = infill["connected_bodies"]
    if bodies > part_bodies and bodies == family_for(infill["pattern"]).networks * part_bodies:
        checks.block("disconnected_lattice", "The two networks of this cell do not touch. Use a skin to join them.")
    elif bodies > part_bodies:
        checks.block(
            "disconnected_lattice",
            f"The lattice consists of {bodies} separate bodies. Use a skin, smaller cells or a higher "
            "relative density.")
    if infill["removed_material_fraction"] > LOOSE_SHARE:
        checks.advise(
            f"{infill['removed_material_fraction']:.0%} of the lattice was loose and has been removed. Use "
            "a skin, smaller cells or a higher relative density.")
    if infill["added_connections"]:
        checks.advise(
            "Struts that do not belong to the cells were added to connect loose pieces.")
    cavities = infill["enclosed_cavities"]
    if cavities and not infill["skin_thickness"]:  # a skin closes the cells on purpose
        checks.advise(
            "Powder or resin cannot leave one closed cavity." if cavities == 1
            else f"Powder or resin cannot leave {cavities} closed cavities.")
    built, requested = infill["achieved_relative_density"], infill["requested_relative_density"]
    if built is not None and abs(built - requested) > DENSITY_TOLERANCE:
        checks.advise(
            f"The cells have a relative density of {built:.1%} instead of {requested:.1%}.")
    return checks


__all__ = ["check_infill", "infill_report"]
