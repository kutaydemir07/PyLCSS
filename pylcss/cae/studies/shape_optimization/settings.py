# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Settings of a shape or size optimization."""

from __future__ import annotations

from typing import Any, Mapping

from ..settings import SettingsBlock
from ..solvers import (
    CONTACT_OPTION_NAMES,
    DEFORMATION_SCALES,
    FEA_VISUALIZATIONS,
    FEASolverSettings,
    declare_contact_options,
)
from .variables import normalize_design_variable

SHAPE_OPT_OBJECTIVES = (
    "Minimize Mass",
    "Minimize Peak Stress",
    "Minimize Compliance",
    "Minimize Displacement",
    "Maximize Natural Frequency",
)

AWAY_FROM_SUPPORTS = "Away From Supports"
SHAPE_OPT_STRESS_METRICS = (
    "Peak Nodal",
    AWAY_FROM_SUPPORTS,
)

SYMMETRY_OPTIONS = ("None", "X", "Y", "Z")

# The search ends by itself after 10 to 25 analyses per variable; this leaves some room.
TRIALS_PER_VARIABLE = 30
MOST_TRIALS = 500


class ShapeOptSolverSettings(SettingsBlock):
    """Settings of a shape or size optimization."""

    KIND = "shape_opt"
    TITLE = "Optimization"

    def migrate_saved_settings(self, _saved: dict[str, Any]) -> list[str]:
        """Older files can take the stress at a percentile of the volume."""
        if self.get_property("stress_metric") in SHAPE_OPT_STRESS_METRICS:
            return []
        self.set_property("stress_metric", "Peak Nodal", push_undo=False)
        return ["The stress limit now applies to all nodes. It can no longer leave out a part of the volume."]

    def declare(self) -> None:
        # Goal and constraints
        self.create_property("objective", "Minimize Mass", widget_type="combo", items=SHAPE_OPT_OBJECTIVES)
        self.create_property("stress_limit_mpa", 0.0, widget_type="float")
        # The optimizer aims this far below the stress limit; the exported design is then
        # verified against the limit itself. Another or a finer mesh changes the peak by 1 to 3 percent,
        # and without a margin the best design lies on the limit.
        self.create_property("stress_design_margin_pct", 3.0, widget_type="float")
        self.create_property("stress_metric", "Peak Nodal", widget_type="combo", items=SHAPE_OPT_STRESS_METRICS)
        self.create_property("displacement_limit_mm", 0.0, widget_type="float")
        self.create_property("safety_factor_min", 0.0, widget_type="float")
        self.create_property("frequency_min_hz", 0.0, widget_type="float")
        self.create_property("buckling_factor_min", 0.0, widget_type="float")
        self.create_property("mass_limit_kg", 0.0, widget_type="float")
        self.create_property("response_limits", [], widget_type="response_limits")
        # Search
        self.create_property("budget", 0, widget_type="int")  # 0: from the number of variables
        self.create_property("stall_limit", 0, widget_type="int")
        # Morphing, and protection of the support and load faces
        self.create_property("freeze_supports", True, widget_type="bool")
        self.create_property("freeze_loads", True, widget_type="bool")
        self.create_property("protected_selection_sets", [], widget_type="selection_sets")
        self.create_property("symmetry_plane", "None", widget_type="combo", items=SYMMETRY_OPTIONS)
        self.create_property("mesh_quality_min_jacobian", 0.1, widget_type="float")
        # Design variables, saved in the .study file
        self.create_property("design_variables", [], widget_type="design_variables")
        # Settings of the CalculiX analysis, taken over when the study was made from an FEA study
        self.create_property("large_deflection", False, widget_type="bool")
        self.create_property(
            "assembly_connection",
            "Automatic Bonded",
            widget_type="combo",
            items=[
                "Automatic Bonded",
                "Frictionless Contact",
                "Frictional Contact",
                "None (Disconnected)",
            ],
        )
        self.create_property("connection_tolerance_mm", 0.25, widget_type="float")
        self.create_property("contact_friction", 0.15, widget_type="float")
        self.create_property("contact_stiffness", 0.0, widget_type="float")
        declare_contact_options(self)
        self.create_property("contact_pairs", [], widget_type="contact_pairs")
        self.create_property("visualization", "Von Mises Stress", widget_type="combo", items=FEA_VISUALIZATIONS)
        self.create_property("deformation_scale", "Auto", widget_type="combo", items=DEFORMATION_SCALES)
        self.create_property("external_work_dir", "", widget_type="folder")
        self.create_property("external_timeout_s", 3600.0, widget_type="float")

    @property
    def is_modal(self) -> bool:
        return False

    def positive_limit(self, name: str) -> float:
        """A limit, or 0 when it is not set."""
        return max(0.0, float(self.get_property(name) or 0.0))

    def design_variables(self) -> list[dict[str, Any]]:
        raw_list = self.get_property("design_variables") or []
        return [
            normalize_design_variable(item)
            for item in raw_list
            if isinstance(item, Mapping)
        ]

    def enabled_variables(self) -> list[dict[str, Any]]:
        return [v for v in self.design_variables() if v.get("enabled", True)]

    def most_trials(self) -> int:
        """How many designs the search may analyze: the given number, or enough for the variables."""
        given = int(self.get_property("budget") or 0)
        if given > 0:
            return max(2, given)
        return min(MOST_TRIALS, TRIALS_PER_VARIABLE * max(1, len(self.enabled_variables())))

    def rename_contact_part(self, old: str, new: str) -> None:
        pairs = []
        for pair in self.get_property("contact_pairs") or []:
            pair = dict(pair)
            pair["parts"] = [new if name == old else name for name in pair.get("parts", [])]
            pairs.append(pair)
        self.set_property("contact_pairs", pairs)
        updated_vars = []
        changed = False
        for item in self.get_property("design_variables") or []:
            if isinstance(item, Mapping):
                entry = dict(item)
                if entry.get("part") == old:
                    entry["part"] = new
                    changed = True
                updated_vars.append(entry)
        if changed:
            self.set_property("design_variables", updated_vars)

    def remove_contact_part(self, name: str) -> None:
        self.set_property(
            "contact_pairs",
            [
                dict(pair)
                for pair in self.get_property("contact_pairs") or []
                if name not in pair.get("parts", [])
            ],
        )
        self.set_property(
            "design_variables",
            [
                dict(item)
                for item in self.get_property("design_variables") or []
                if isinstance(item, Mapping) and item.get("part") != name
            ],
        )

    def fea_solver_proxy(self) -> FEASolverSettings:
        """Return the CalculiX and assembly settings as ``FEASolverSettings``."""
        proxy = FEASolverSettings(self.name())
        proxy._project_dir = self._project_dir
        for key in (
            "large_deflection",
            "assembly_connection",
            "connection_tolerance_mm",
            "contact_friction",
            "contact_stiffness",
            *CONTACT_OPTION_NAMES,
            "contact_pairs",
            "visualization",
            "deformation_scale",
            "external_work_dir",
            "external_timeout_s",
        ):
            proxy.set_property(key, self.get_property(key), push_undo=False)
        return proxy
