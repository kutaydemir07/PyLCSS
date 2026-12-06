# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Supports, loads and the impact event, each applied to a selection."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.selection import normalize_geometries

from .selection import SelectionSettings
from .settings import SettingsBlock, StudyError, require_number

# Translational degrees of freedom: 0=X, 1=Y, 2=Z.
# Legacy "Block * Translation" keys remain supported for saved studies and tests.
SUPPORT_DOFS = {
    "Fixed": [0, 1, 2],
    "Symmetry X": [0],
    "Symmetry Y": [1],
    "Symmetry Z": [2],
    "Block X Translation": [0],
    "Block Y Translation": [1],
    "Block Z Translation": [2],
    "Block XY Translation": [0, 1],
    "Block YZ Translation": [1, 2],
    "Block XZ Translation": [0, 2],
}
LOCAL_FRAME_SUPPORT_TYPES = ("Roller / Frictionless", "Cylindrical")
FEA_SUPPORT_TYPES = (
    "Fixed",
    "Displacement",
    "Roller / Frictionless",
    "Cylindrical",
    "Symmetry X",
    "Symmetry Y",
    "Symmetry Z",
)
LEGACY_SUPPORT_LABELS = {
    "Block X Translation": "Symmetry X (Ux = 0)",
    "Block Y Translation": "Symmetry Y (Uy = 0)",
    "Block Z Translation": "Symmetry Z (Uz = 0)",
    "Block XY Translation": "Constrained XY (Ux = Uy = 0)",
    "Block YZ Translation": "Constrained YZ (Uy = Uz = 0)",
    "Block XZ Translation": "Constrained XZ (Ux = Uz = 0)",
}
TOPOPT_SUPPORT_TYPES = (
    "Fixed",
    "Symmetry X",
    "Symmetry Y",
    "Symmetry Z",
    "Block XY Translation",
    "Block YZ Translation",
    "Block XZ Translation",
)
SUPPORT_TYPES = (
    "Fixed",
    "Displacement",
    "Roller / Frictionless",
    "Cylindrical",
    "Symmetry X",
    "Symmetry Y",
    "Symmetry Z",
    "Block X Translation",
    "Block Y Translation",
    "Block Z Translation",
    "Block XY Translation",
    "Block YZ Translation",
    "Block XZ Translation",
)
LOAD_TYPES = ("Force", "Pressure", "Moment", "Bearing Load", "Gravity")
FACE_ONLY_LOAD_TYPES = frozenset({"Pressure", "Bearing Load", "Moment"})
GRAVITY_DIRECTIONS = ("-Y", "-Z", "-X", "+Y", "+Z", "+X")
CRASH_SCENARIOS = (
    "Fixed specimen + moving impactor",
    "Moving body + fixed wall",
    "Prescribed moving wall",
)


class ConditionSettings(SettingsBlock):
    """A boundary condition that owns the selection it is applied to."""

    def __init__(self, name: str = "", values: dict[str, Any] | None = None,
                 selection: SelectionSettings | None = None) -> None:
        super().__init__(name, values)
        self.selection = selection or SelectionSettings(self.TITLE)

    def copy(self) -> "ConditionSettings":
        return type(self)(self.name(), self.values(), self.selection.copy())

    def is_enabled(self) -> bool:
        if not self.has_property("enabled"):
            return True
        return bool(self.get_property("enabled"))

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["selection"] = self.selection.to_dict()["settings"]
        return data


def _geometries(selection_payload: Any) -> list[Any]:
    value = selection_payload.vals() if hasattr(selection_payload, "vals") else selection_payload
    return normalize_geometries(value)


def _bbox(item: Any) -> dict[str, float] | None:
    if isinstance(item, dict):
        return item.get("bbox")
    try:
        bb = item.BoundingBox()
    except Exception:
        return None
    return {"xmin": bb.xmin, "xmax": bb.xmax, "ymin": bb.ymin, "ymax": bb.ymax,
            "zmin": bb.zmin, "zmax": bb.zmax}


def _center(item: Any) -> list[float] | None:
    if isinstance(item, dict):
        if item.get("center") is not None:
            return [float(v) for v in item["center"][:3]]
        bbox = item.get("bbox") or {}
        try:
            return [(float(bbox[f"{a}min"]) + float(bbox[f"{a}max"])) / 2.0 for a in "xyz"]
        except Exception:
            return None
    bbox = _bbox(item)
    if bbox is None:
        return None
    return [(bbox[f"{a}min"] + bbox[f"{a}max"]) / 2.0 for a in "xyz"]


def _viz_faces(faces: list[Any], *, with_bbox: bool) -> list[dict[str, Any]]:
    result = []
    for face in faces:
        if face is None:
            continue
        center = _center(face)
        if center is None:
            continue
        entry = {"center": center, "points": face.get("points") if isinstance(face, dict) else None}
        if with_bbox:
            bbox = _bbox(face)
            if bbox is None:
                continue
            entry["bbox"] = bbox
        result.append(entry)
    return result


class SupportSettings(ConditionSettings):
    """A fixed, symmetry, roller/frictionless, cylindrical, or displacement support."""

    KIND = "support"
    TITLE = "Support"

    def declare(self) -> None:
        self.create_property("enabled", True, widget_type="bool")
        self.create_property("support_type", "Fixed", widget_type="combo", items=SUPPORT_TYPES)
        self.create_property("cylindrical_axial_fixed", False, widget_type="bool")
        for axis in "xyz":
            self.create_property(f"displacement_{axis}", 0.0, widget_type="float")
        for axis in "xyz":
            self.create_property(f"displacement_{axis}_enabled", True, widget_type="bool")

    def dofs_and_displacement(self) -> tuple[list[int], list[float] | None]:
        support_type = str(self.get_property("support_type") or "Fixed")
        if support_type in SUPPORT_DOFS:
            return list(SUPPORT_DOFS[support_type]), None
        if support_type == "Roller / Frictionless":
            return [0], None
        if support_type == "Cylindrical":
            axial = bool(self.get_property("cylindrical_axial_fixed"))
            return ([0, 2] if axial else [0]), None
        if support_type != "Displacement":
            raise StudyError(f"Unknown support type {support_type!r}.")
        dofs = [i for i, axis in enumerate("xyz") if self.get_property(f"displacement_{axis}_enabled")]
        if not dofs:
            raise StudyError(f"{self.name()}: enable at least one displacement axis.")
        displacement = [0.0, 0.0, 0.0]
        for index in dofs:
            axis = "xyz"[index]
            displacement[index] = require_number(
                self.get_property(f"displacement_{axis}"), f"Displacement {axis.upper()}"
            )
        return dofs, displacement

    def payload(self, selection_payload: Any, mesh: Any = None) -> dict[str, Any]:
        """Constraint dictionary shared by CalculiX, OpenCourant and TopOpt."""
        support_type = str(self.get_property("support_type") or "Fixed")
        dofs, displacement = self.dofs_and_displacement()
        color = "#FF9100" if displacement else ("#2979FF" if support_type == "Fixed" else "#00E5FF")
        record = {
            "type": support_type.lower().replace(" ", "_"),
            "support_type": support_type,
            "name": self.name(),
            "mesh": mesh,
            "fixed_dofs": dofs,
            "displacement": displacement,
            "cylindrical_axial_fixed": bool(self.get_property("cylindrical_axial_fixed")),
        }
        if support_type in LOCAL_FRAME_SUPPORT_TYPES:
            if self.selection.is_condition():
                raise StudyError(
                    f"{self.name()}: {support_type} requires a CAD face selection, not a node expression."
                )
            if str(self.selection.get_property("entity_type") or "Face").title() != "Face":
                raise StudyError(
                    f"{self.name()}: {support_type} applies to CAD faces only."
                )
        if self.selection.is_condition():
            record.update(condition=str(self.selection.get_property("condition") or ""), viz=None)
            return record
        faces = _geometries(selection_payload)
        if not faces:
            raise StudyError(f"{self.name()}: the selection is empty.")
        record.update(
            geometries=faces,
            selection_entity_type=str(self.selection.get_property("entity_type") or "Face"),
            viz={
                "constraint_type": support_type,
                "color": color,
                "fixed_dofs": list(dofs),
                "displacement": displacement,
                "faces": _viz_faces(faces, with_bbox=True),
            },
        )
        return record


class LoadSettings(ConditionSettings):
    """A force, pressure, moment, bearing load, or gravity body force."""

    KIND = "load"
    TITLE = "Load"

    def declare(self) -> None:
        self.create_property("enabled", True, widget_type="bool")
        self.create_property("load_type", "Force", widget_type="combo", items=LOAD_TYPES)
        self.create_property("force_x", 0.0, widget_type="float")
        self.create_property("force_y", -1000.0, widget_type="float")
        self.create_property("force_z", 0.0, widget_type="float")
        self.create_property("moment_x", 0.0, widget_type="float")
        self.create_property("moment_y", 0.0, widget_type="float")
        self.create_property("moment_z", 10000.0, widget_type="float")
        self.create_property("pressure", 1.0, widget_type="float")
        self.create_property("direction", "Inward", widget_type="combo", items=["Inward", "Outward"])
        self.create_property("gravity_accel", 9810.0, widget_type="float")
        self.create_property("gravity_direction", "-Y", widget_type="combo", items=GRAVITY_DIRECTIONS)

    @property
    def load_type(self) -> str:
        return str(self.get_property("load_type") or "Force")

    def needs_selection(self) -> bool:
        return self.load_type != "Gravity"

    def force_vector(self) -> list[float]:
        vector = np.asarray(
            [require_number(self.get_property(f"force_{a}"), f"Force {a.upper()}") for a in "xyz"]
        )
        if float(np.linalg.norm(vector)) <= 1e-12:
            raise StudyError(f"{self.name()}: enter at least one non-zero force component.")
        return vector.tolist()

    def moment_vector(self) -> list[float]:
        vector = np.asarray(
            [require_number(self.get_property(f"moment_{a}"), f"Moment {a.upper()}") for a in "xyz"]
        )
        if float(np.linalg.norm(vector)) <= 1e-12:
            raise StudyError(f"{self.name()}: enter at least one non-zero moment component.")
        return vector.tolist()

    def payload(self, selection_payload: Any, mesh: Any = None) -> dict[str, Any]:
        load_type = self.load_type
        base = {"name": self.name(), "mesh": mesh, "weight": 1.0}
        if load_type == "Gravity":
            accel = require_number(self.get_property("gravity_accel"), "Gravity acceleration", positive=True)
            direction = str(self.get_property("gravity_direction") or "-Y")
            return {**base, "type": "gravity", "accel": accel, "direction": direction,
                    "viz": {"load_type": "Gravity", "direction": direction}}
        if load_type == "Pressure":
            if str(self.selection.get_property("entity_type") or "Face").title() != "Face":
                raise StudyError(
                    f"{self.name()}: pressure needs a face selection; an edge or vertex has no area."
                )
            pressure = require_number(self.get_property("pressure"), "Pressure", positive=True)
            faces = _geometries(selection_payload)
            if not faces:
                raise StudyError(f"{self.name()}: the selection is empty.")
            # CalculiX pressure is positive in compression.
            sign = 1.0 if self.get_property("direction") == "Inward" else -1.0
            return {**base, "type": "pressure", "geometries": faces, "geometry": faces[0],
                    "pressure": pressure * sign,
                    "viz": {"load_type": "Pressure", "bbox": _bbox(faces[0]), "color": "#ff00ff"}}
        if load_type == "Moment":
            if not self.selection.is_condition() and str(self.selection.get_property("entity_type") or "Face").title() != "Face":
                raise StudyError(
                    f"{self.name()}: moment must be applied to a CAD face selection."
                )
            vector = self.moment_vector()
            record = {**base, "type": "moment", "vector": vector}
            if self.selection.is_condition():
                record.update(condition=str(self.selection.get_property("condition") or ""), viz=None)
                return record
            faces = _geometries(selection_payload)
            if not faces:
                raise StudyError(f"{self.name()}: the selection is empty.")
            record.update(
                geometries=faces,
                selection_entity_type="Face",
                viz={"load_type": "Moment", "vector": vector,
                     "magnitude_Nmm": float(np.linalg.norm(vector)),
                     "faces": _viz_faces(faces, with_bbox=False)},
            )
            return record
        if load_type not in ("Force", "Bearing Load"):
            raise StudyError(f"Unknown load type {load_type!r}.")
        vector = self.force_vector()
        record = {**base, "type": "bearing_load" if load_type == "Bearing Load" else "force",
                  "vector": vector}
        if self.selection.is_condition():
            record.update(condition=str(self.selection.get_property("condition") or ""), viz=None)
            return record
        faces = _geometries(selection_payload)
        if not faces:
            raise StudyError(f"{self.name()}: the selection is empty.")
        record.update(
            geometries=faces,
            selection_entity_type=str(self.selection.get_property("entity_type") or "Face"),
            viz={"load_type": load_type, "vector": vector,
                 "magnitude_N": float(np.linalg.norm(vector)),
                 "faces": _viz_faces(faces, with_bbox=False)},
        )
        return record


class ImpactSettings(ConditionSettings):
    """The impact event: velocity, wall scenario and contact.

    Velocity is in mm/ms (= m/s): 56 km/h is 15.556 mm/ms.
    """

    KIND = "impact"
    TITLE = "Impact"

    def declare(self) -> None:
        self.create_property("application_scope", CRASH_SCENARIOS[0], widget_type="combo", items=CRASH_SCENARIOS)
        self.create_property("velocity_x", 0.0, widget_type="float")
        self.create_property("velocity_y", 0.0, widget_type="float")
        self.create_property("velocity_z", -10.0, widget_type="float")
        # Positive impactor mass models a decelerating rigid sled; zero imposes velocity.
        self.create_property("impactor_mass_kg", 25.0, widget_type="float")
        self.create_property("node_tolerance", 2.0, widget_type="float")
        self.create_property("wall_friction", 0.0, widget_type="float")
        self.create_property("wall_gap_mm", 0.0, widget_type="float")
        self.create_property("self_contact_enabled", False, widget_type="bool")
        self.create_property("self_contact_friction", 0.0, widget_type="float")

    def needs_selection(self) -> bool:
        scope = str(self.get_property("application_scope") or "").lower()
        return not scope.startswith("moving body")

    def direction_issue(self, velocity: tuple[float, float, float]) -> str | None:
        """Check axis-aligned impact against an extremal face before meshing."""
        if not self.needs_selection() or self.selection.get_property("selector_type") != "Direction":
            return None
        direction = str(self.selection.get_property("direction") or "")
        if direction not in {">X", "<X", ">Y", "<Y", ">Z", "<Z"}:
            return None
        axis = "XYZ".index(direction[1])
        component = velocity[axis]
        if any(abs(value) > abs(component) * 1.0e-6 for i, value in enumerate(velocity) if i != axis):
            return None
        if component * (1 if direction[0] == ">" else -1) > 0.0:
            return "Impact velocity points away from the specimen. Reverse the velocity or select the opposite face."
        return None

    def payload(self, selection_payload: Any) -> dict[str, Any]:
        faces: list[Any] = []
        if selection_payload is not None:
            if str(self.selection.get_property("entity_type") or "Face").title() != "Face":
                raise StudyError("The impact wall needs a face selection to define its plane.")
            faces = _geometries(selection_payload)
        if not faces and self.needs_selection():
            raise StudyError("Select the impact face for a fixed-specimen or prescribed-wall crash.")
        velocity = np.asarray(
            [require_number(self.get_property(f"velocity_{a}"), f"Velocity {a.upper()}") for a in "xyz"]
        )
        if float(np.linalg.norm(velocity)) <= 1e-12:
            raise StudyError("Impact velocity must contain a non-zero component.")
        tolerance = require_number(self.get_property("node_tolerance"), "Surface search tolerance", positive=True)
        friction = require_number(self.get_property("wall_friction"), "Wall friction", minimum=0.0)
        gap = require_number(self.get_property("wall_gap_mm"), "Wall gap", minimum=0.0)
        mass = require_number(self.get_property("impactor_mass_kg"), "Impactor mass", minimum=0.0)
        self_friction = require_number(
            self.get_property("self_contact_friction"), "Self-contact friction", minimum=0.0
        )
        return {
            "face_list": faces,
            "velocity": velocity,
            "application_scope": str(self.get_property("application_scope") or CRASH_SCENARIOS[0]),
            "node_tolerance": tolerance,
            "wall_friction": friction,
            "wall_gap_mm": gap,
            "impactor_mass_kg": mass,
            "self_contact_enabled": bool(self.get_property("self_contact_enabled")),
            "self_contact_friction": self_friction,
        }
