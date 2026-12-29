# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Supports: where a part is held, moved, or kept at a temperature."""

from __future__ import annotations

from typing import Any

from ..settings import StudyError
from ..value_labels import value_label
from .base import ConditionSettings, declare_vector_frame, vector_rotation

# Translational degrees of freedom: 0=X, 1=Y, 2=Z. Symmetry restrains the
# translation normal to the symmetry plane; the two-axis ones are for 2D benchmarks and for the
# topology and crash solvers, which have no local coordinate systems.
SUPPORT_DOFS = {
    "Fixed": [0, 1, 2],
    "Symmetry X": [0],
    "Symmetry Y": [1],
    "Symmetry Z": [2],
    "Constrained XY": [0, 1],
    "Constrained YZ": [1, 2],
    "Constrained XZ": [0, 2],
}
LOCAL_FRAME_SUPPORT_TYPES = ("Roller / Frictionless", "Cylindrical", "Elastic Support", "Compression-Only")
# FEA can fix any combination of axes with Displacement. Topology optimization and crash support
# neither local coordinate systems nor prescribed displacements.
FEA_SUPPORT_TYPES = (
    "Fixed",
    "Displacement",
    "Roller / Frictionless",
    "Cylindrical",
    "Elastic Support",
    "Compression-Only",
    "Symmetry X",
    "Symmetry Y",
    "Symmetry Z",
    "Fixed Temperature",
    "Submodel",
)
TOPOPT_SUPPORT_TYPES = tuple(SUPPORT_DOFS)
# Crash shells also carry rotations: Fixed clamps them, Pinned leaves them free.
CRASH_SUPPORT_TYPES = ("Fixed", "Pinned") + TOPOPT_SUPPORT_TYPES[1:]
SUPPORT_DOFS["Pinned"] = [0, 1, 2]
SUPPORT_TYPES = FEA_SUPPORT_TYPES + tuple(
    t for t in CRASH_SUPPORT_TYPES if t not in FEA_SUPPORT_TYPES
)
SUPPORT_LABELS = {
    "Symmetry X": "Symmetry X (Ux = 0)",
    "Symmetry Y": "Symmetry Y (Uy = 0)",
    "Symmetry Z": "Symmetry Z (Uz = 0)",
    "Constrained XY": "Constrained XY (Ux = Uy = 0)",
    "Constrained YZ": "Constrained YZ (Uy = Uz = 0)",
    "Constrained XZ": "Constrained XZ (Ux = Uz = 0)",
    "Elastic Support": "Elastic support",
    "Compression-Only": "Compression-only",
    "Fixed Temperature": "Fixed temperature",
    "Submodel": "Submodel boundary",
}
CRASH_SUPPORT_LABELS = {
    **SUPPORT_LABELS,
    "Fixed": "Fixed (clamped)",
    "Pinned": "Pinned (rotations free)",
    "Symmetry X": "Symmetry X (Ux = 0, Ry = Rz = 0)",
    "Symmetry Y": "Symmetry Y (Uy = 0, Rx = Rz = 0)",
    "Symmetry Z": "Symmetry Z (Uz = 0, Rx = Ry = 0)",
}
# Name a new support gets for its type.
SUPPORT_DEFAULT_NAMES = {
    "Fixed": "Fixed support",
    "Pinned": "Pinned support",
    "Displacement": "Displacement",
    "Roller / Frictionless": "Frictionless support",
    "Cylindrical": "Cylindrical support",
    "Elastic Support": "Elastic support",
    "Compression-Only": "Compression-only support",
    "Fixed Temperature": "Fixed temperature",
    "Submodel": "Submodel boundary",
}


class SupportSettings(ConditionSettings):
    KIND = "support"
    TITLE = "Support"

    def declare(self) -> None:
        self.create_property("enabled", True, widget_type="bool")
        self.create_property("support_type", "Fixed", widget_type="combo", items=SUPPORT_TYPES)
        # Cylindrical support, in the cylinder's own directions, as in Ansys.
        self.create_property("cylindrical_radial_fixed", True, widget_type="bool")
        self.create_property("cylindrical_axial_fixed", False, widget_type="bool")
        self.create_property("cylindrical_tangential_fixed", False, widget_type="bool")
        # Elastic support, a Winkler foundation: N/mm³ per area, N/mm in total.
        self.create_property("stiffness_direction", "Normal to Face", widget_type="combo",
                             items=["Normal to Face", "Global Axes"])
        self.create_property("stiffness_mode", "Per Area", widget_type="combo", items=["Per Area", "Total"])
        # Normal to the face, or along X.
        self.create_property("foundation_stiffness", 100.0, widget_type="float")
        self.create_property("foundation_stiffness_y", 0.0, widget_type="float")
        self.create_property("foundation_stiffness_z", 0.0, widget_type="float")
        # Compression-only support (GAPUNI elements), stiffness in N/mm³
        self.create_property("gap_spring_stiffness", 1.0e7, widget_type="float")
        self.create_property("gap_clearance", 0.0, widget_type="float")
        # Fixed temperature support (DOF 11)
        self.create_property("temperature_c", 20.0, widget_type="float")
        # Submodel boundary (*BOUNDARY, SUBMODEL)
        self.create_property("submodel_global_frd", "", widget_type="string")
        self.create_property("submodel_step", 1, widget_type="int")
        self.create_property("csys_name", "", widget_type="string")
        self.create_property("time_curve", [], widget_type="curve")  # (time in the step, factor)
        self.create_property("step_name", "", widget_type="string")
        for motion, held in (("displacement", True), ("rotation", False)):
            for axis in "xyz":
                self.create_property(f"{motion}_{axis}", 0.0, widget_type="float")
                self.create_property(f"{motion}_{axis}_enabled", held, widget_type="bool")
        declare_vector_frame(self)

    def update(self, values: dict[str, Any]) -> list[str]:
        """Older files only have a stiffness along Y or Z if the support acts along the global axes."""
        if values.get("foundation_stiffness_y") or values.get("foundation_stiffness_z"):
            values = {"stiffness_direction": "Global Axes", **values}
        return super().update(values)

    def type_name(self) -> str:
        return str(self.get_property("support_type"))

    def default_name(self, type_name: str | None = None) -> str:
        kind = type_name or self.type_name()
        return SUPPORT_DEFAULT_NAMES.get(kind, value_label(kind))

    def payload(self, selection_payload: Any, mesh: Any = None) -> dict[str, Any]:
        """The record that CalculiX, OpenCourant and the topology optimization read."""
        kind = self.type_name()
        if kind in LOCAL_FRAME_SUPPORT_TYPES:
            if self.selection.is_condition():
                raise StudyError(f"{self.name()}: {kind} requires a CAD face selection, not a node expression.")
            if self.selection.entity() != "Face":
                raise StudyError(f"{self.name()}: {kind} applies to CAD faces only.")
        record = self.record_head(kind.lower().replace(" ", "_"), mesh)
        return {**record, "support_type": kind, **self.selected(selection_payload), **self.solver_values()}

    def solver_values(self, faces: list[Any] | None = None) -> dict[str, Any]:
        kind = self.type_name()
        if kind in SUPPORT_DOFS:
            return {"fixed_dofs": list(SUPPORT_DOFS[kind]), "displacement": None}
        if kind == "Displacement":
            return self._motion()
        free = {"fixed_dofs": [], "displacement": None}
        if kind == "Roller / Frictionless":
            return {**free, "fixed_dofs": [0]}
        if kind == "Cylindrical":
            return self._cylinder()
        if kind == "Elastic Support":
            return {**free, **self._elastic_stiffness(), "stiffness_mode": self.get_property("stiffness_mode")}
        if kind == "Compression-Only":
            return {**free, "gap_spring_stiffness": self.number("gap_spring_stiffness", "Gap stiffness", positive=True),
                    "gap_clearance": self.number("gap_clearance", "Initial clearance", minimum=0.0)}
        if kind == "Fixed Temperature":
            return {**free, "temperature": self.number("temperature_c", "Fixed temperature")}
        if kind == "Submodel":
            return {**free, "submodel_global_frd": str(self.get_property("submodel_global_frd") or "").strip(),
                    "submodel_step": int(self.get_property("submodel_step") or 1)}
        raise StudyError(f"Unknown support type {kind!r}.")

    def _motion(self) -> dict[str, Any]:
        """The held or moved directions, 0 to 2 for X, Y, Z and 3 to 5 for the rotations about them."""
        places = [(motion, axis) for motion in ("displacement", "rotation") for axis in "xyz"]
        dofs = [dof for dof, (motion, axis) in enumerate(places) if self.get_property(f"{motion}_{axis}_enabled")]
        if not dofs:
            raise StudyError(f"{self.name()}: enable at least one displacement or rotation axis.")
        values = [0.0] * (6 if max(dofs) > 2 else 3)
        for dof in dofs:
            motion, axis = places[dof]
            values[dof] = self.number(f"{motion}_{axis}", f"{motion.capitalize()} {axis.upper()}")
        record: dict[str, Any] = {"fixed_dofs": dofs, "displacement": values}
        if self.get_property("vector_frame") == "Rotated Cartesian":
            record["cartesian_axes"] = vector_rotation(self).T[:2].tolist()
        return record

    def _cylinder(self) -> dict[str, Any]:
        """The held directions of the cylinder: 0 radial, 1 tangential, 2 axial."""
        held = {name: bool(self.get_property(name)) for name in (
            "cylindrical_radial_fixed", "cylindrical_tangential_fixed", "cylindrical_axial_fixed")}
        if not any(held.values()):
            raise StudyError(f"{self.name()}: fix at least one of radial, tangential or axial.")
        return {"fixed_dofs": [dof for dof, is_held in enumerate(held.values()) if is_held], "displacement": None, **held}

    def _elastic_stiffness(self) -> dict[str, Any]:
        """The stiffness normal to the faces, or those along the global axes."""
        if self.get_property("stiffness_direction") != "Global Axes":
            return {"foundation_stiffness": self.number("foundation_stiffness", "Stiffness", positive=True)}
        along = [self.number(f"foundation_stiffness{suffix}", f"Stiffness {axis}", minimum=0.0)
                 for axis, suffix in (("X", ""), ("Y", "_y"), ("Z", "_z"))]
        if not any(along):
            raise StudyError(f"{self.name()}: enter a stiffness along X, Y or Z.")
        return {"foundation_stiffness_axes": along}
