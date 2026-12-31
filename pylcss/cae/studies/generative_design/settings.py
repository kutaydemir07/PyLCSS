# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The settings of a generative design study."""

from __future__ import annotations

from typing import Any

from pylcss.cae.design_studio.topology_optimization.integration.topology_settings import TopologyOptimizationSettings

from .cost import declare_cost

MINIMUM_MASS, MAXIMUM_STIFFNESS = GOALS = ("Minimize mass", "Maximize stiffness")
SHARE_OF_SPACE = "% of design space"
MASS_UNITS = (SHARE_OF_SPACE, "g", "kg")
MOST_PARALLEL_DESIGNS = 16


class GenerativeSettings(TopologyOptimizationSettings):
    """What the designs of a study share, and what changes from one to the next.

    The grid, the smallest member, the symmetry, the kept faces and the FEA mesh are those of a topology study. The
    safety factor and the displacement limit of the study apply to every design.
    """

    KIND = "generative"
    TITLE = "Generative design"

    def declare(self) -> None:
        super().declare()
        self.create_property("goal", MINIMUM_MASS, "combo", GOALS)
        # Allowed masses for the stiffest designs, for example "150, 200"
        self.create_property("mass_targets", "30", "text")
        self.create_property("mass_unit", SHARE_OF_SPACE, "combo", MASS_UNITS)
        # Material presets in addition to the material of the design space
        self.create_property("additional_materials", [])
        self.create_property("methods", ["Unrestricted"])
        self.create_property("build_directions", ["+Z"])
        self.create_property("overhang_angle", 45.0, "float")
        self.create_property("tool_directions", ["+Z", "-Z"])
        self.create_property("tool_diameter", 10.0, "float")
        self.create_property("tool_length", 50.0, "float")
        self.create_property("head_diameter", 40.0, "float")
        self.create_property("cutting_axes", ["Z"])
        self.create_property("draw_directions", ["±Z"])
        # Designs calculated at the same time; 0 chooses by the processor and the free memory.
        self.create_property("parallel_designs", 0, "int")
        self.set_property("validation_yield_safety_factor", 2.0)
        self._specs["validation_yield_safety_factor"] = self._changed_default("validation_yield_safety_factor", 2.0)
        declare_cost(self)
        # Results of earlier runs by the fingerprint of their design; not saved
        self.finished: dict[str, dict[str, Any]] = {}

    def _changed_default(self, name: str, default: Any) -> Any:
        from dataclasses import replace

        return replace(self._specs[name], default=default)

    @property
    def minimizes_mass(self) -> bool:
        return self.get_property("goal") == MINIMUM_MASS

    def topology_values(self) -> dict[str, Any]:
        """The settings that a single topology optimization reads."""
        single = TopologyOptimizationSettings()
        return {name: value for name, value in self.values().items() if single.has_property(name)}
