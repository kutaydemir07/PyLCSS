# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Supports, loads and the impact event, each applied to a selection."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.selection import normalize_geometries

from .selection import SelectionSettings
from .settings import SettingsBlock, StudyError, require_number

# Translational degrees of freedom: 0=X, 1=Y, 2=Z. Symmetry restrains the
# translation normal to the symmetry plane; the two-axis constraints are the
# 2D-benchmark supports the TopOpt and crash solvers need without local frames.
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
# FEA prescribes any axis combination through Displacement; TopOpt and crash
# have no local-frame or prescribed-motion supports.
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
    "Compression-Only": "Compression-Only Support (Gap)",
    "Fixed Temperature": "Fixed Temperature (DOF 11)",
    "Submodel": "Submodel Boundary",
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
    "Fixed": "Fixed Support",
    "Pinned": "Pinned Support",
    "Displacement": "Displacement",
    "Roller / Frictionless": "Frictionless Support",
    "Cylindrical": "Cylindrical Support",
    "Elastic Support": "Elastic Support",
    "Compression-Only": "Compression-Only Support",
    "Fixed Temperature": "Fixed Temperature",
    "Submodel": "Submodel Boundary",
}
LOAD_TYPES = (
    "Force",
    "Pressure",
    "Hydrostatic Pressure",
    "Variable Pressure",
    "Mapped Pressure",
    "Shell Edge Load",
    "Moment",
    "Bearing Load",
    "Gravity",
    "Rotational Velocity",
    "Body Force",
    "Bolt Pre-Tension",
    "Body Temperature",
    "Heat Flux",
    "Concentrated Heat Flux",
    "Body Heat Generation",
    "Convection",
    "Radiation",
)
FACE_ONLY_LOAD_TYPES = frozenset({
    "Pressure",
    "Hydrostatic Pressure",
    "Variable Pressure",
    "Mapped Pressure",
    "Bearing Load",
    "Moment",
    "Heat Flux",
    "Convection",
    "Radiation",
})
# Body loads act on the whole part and need no selection.
BODY_LOAD_TYPES = frozenset({
    "Gravity",
    "Rotational Velocity",
    "Body Force",
    "Body Temperature",
    "Body Heat Generation",
})
GRAVITY_DIRECTIONS = ("-Y", "-Z", "-X", "+Y", "+Z", "+X")
AXIS_DIRECTIONS = {"+X": (1.0, 0.0, 0.0), "-X": (-1.0, 0.0, 0.0), "+Y": (0.0, 1.0, 0.0),
                   "-Y": (0.0, -1.0, 0.0), "+Z": (0.0, 0.0, 1.0), "-Z": (0.0, 0.0, -1.0)}
# A force given by magnitude points along an axis or along the face normal.
FORCE_DIRECTIONS = ("-Y", "-Z", "-X", "+Y", "+Z", "+X", "Normal to Face (Inward)", "Normal to Face (Outward)")
FORCE_DEFINITIONS = ("Components", "Magnitude and Direction")
MOMENT_BEHAVIORS = ("Deformable", "Rigid")
ROTATION_AXES = ("Z", "Y", "X")
CRASH_SCENARIOS = (
    "Fixed specimen + moving impactor",
    "Moving body + fixed wall",
    "Prescribed moving wall",
)
IMPACTOR_SHAPES = ("Flat wall", "Rigid pole")
# FMVSS 214 and Euro NCAP side-pole tests use a 254 mm rigid pole.
DEFAULT_POLE_DIAMETER_MM = 254.0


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

    def type_name(self) -> str:
        """The condition type as the user sees it, e.g. "Pressure"."""
        return ""

    def default_name(self, type_name: str | None = None) -> str:
        """Name a new condition of this type gets."""
        return type_name or self.type_name() or self.TITLE

    def has_default_name(self, type_name: str | None = None) -> bool:
        """Whether the name is the default one of the type, with or without a number."""
        base = self.default_name(type_name)
        name = self.name()
        if name == base:
            return True
        prefix, _, number = name.rpartition(" ")
        return prefix == base and number.isdigit()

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


def _declare_vector_frame(block: SettingsBlock) -> None:
    block.create_property("vector_frame", "Global", widget_type="combo", items=["Global", "Rotated Cartesian"])
    for axis in "xyz":
        block.create_property(f"vector_angle_{axis}", 0.0, widget_type="float")


def _vector_rotation(block: SettingsBlock) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    angles = [
        require_number(block.get_property(f"vector_angle_{axis}"), f"Rotation about {axis.upper()}")
        for axis in "xyz"
    ]
    return Rotation.from_euler("xyz", angles, degrees=True).as_matrix()


class SupportSettings(ConditionSettings):
    """A fixed, symmetry, roller/frictionless, cylindrical, or displacement support."""

    KIND = "support"
    TITLE = "Support"

    def declare(self) -> None:
        self.create_property("enabled", True, widget_type="bool")
        self.create_property("support_type", "Fixed", widget_type="combo", items=SUPPORT_TYPES)
        # Cylindrical support, in the cylinder's own directions, as in Ansys.
        self.create_property("cylindrical_radial_fixed", True, widget_type="bool")
        self.create_property("cylindrical_axial_fixed", False, widget_type="bool")
        self.create_property("cylindrical_tangential_fixed", False, widget_type="bool")
        # Elastic support: normal stiffness per unit area (N/mm³), a Winkler foundation.
        self.create_property("foundation_stiffness", 100.0, widget_type="float")
        self.create_property("foundation_stiffness_y", 0.0, widget_type="float")
        self.create_property("foundation_stiffness_z", 0.0, widget_type="float")
        self.create_property("stiffness_mode", "Per Area", widget_type="combo", items=["Per Area", "Total"])
        # Compression-only support (GAPUNI)
        self.create_property("gap_spring_stiffness", 1.0e7, widget_type="float")
        self.create_property("gap_clearance", 0.0, widget_type="float")
        # Fixed temperature support (DOF 11)
        self.create_property("temperature_c", 20.0, widget_type="float")
        # Submodel boundary (*BOUNDARY, SUBMODEL)
        self.create_property("submodel_global_frd", "", widget_type="string")
        self.create_property("submodel_step", 1, widget_type="int")
        # Coordinate system, amplitude, and step scoping
        self.create_property("csys_name", "", widget_type="string")
        self.create_property("amplitude_name", "", widget_type="string")
        self.create_property("step_name", "", widget_type="string")
        for axis in "xyz":
            self.create_property(f"displacement_{axis}", 0.0, widget_type="float")
        for axis in "xyz":
            self.create_property(f"displacement_{axis}_enabled", True, widget_type="bool")
        for axis in "xyz":
            self.create_property(f"rotation_{axis}", 0.0, widget_type="float")
        for axis in "xyz":
            self.create_property(f"rotation_{axis}_enabled", False, widget_type="bool")
        _declare_vector_frame(self)

    def type_name(self) -> str:
        return str(self.get_property("support_type") or "Fixed")

    def default_name(self, type_name: str | None = None) -> str:
        kind = type_name or self.type_name()
        return SUPPORT_DEFAULT_NAMES.get(kind, kind)

    def dofs_and_displacement(self) -> tuple[list[int], list[float] | None]:
        support_type = str(self.get_property("support_type") or "Fixed")
        if support_type in SUPPORT_DOFS:
            return list(SUPPORT_DOFS[support_type]), None
        if support_type == "Roller / Frictionless":
            return [0], None
        if support_type == "Cylindrical":
            # Local cylindrical DOFs: 0 radial, 1 tangential, 2 axial.
            dofs = [
                dof for dof, name in enumerate(("radial", "tangential", "axial"))
                if self.get_property(f"cylindrical_{name}_fixed")
            ]
            if not dofs:
                raise StudyError(f"{self.name()}: fix at least one of radial, tangential or axial.")
            return dofs, None
        if support_type in ("Elastic Support", "Compression-Only", "Fixed Temperature", "Submodel"):
            return [], None
        if support_type != "Displacement":
            raise StudyError(f"Unknown support type {support_type!r}.")
        dofs = [i for i, axis in enumerate("xyz") if self.get_property(f"displacement_{axis}_enabled")]
        rot_dofs = [3 + i for i, axis in enumerate("xyz") if self.get_property(f"rotation_{axis}_enabled")]
        all_dofs = dofs + rot_dofs
        if not all_dofs:
            raise StudyError(f"{self.name()}: enable at least one displacement or rotation axis.")
        displacement = [0.0, 0.0, 0.0]
        for index in dofs:
            axis = "xyz"[index]
            displacement[index] = require_number(
                self.get_property(f"displacement_{axis}"), f"Displacement {axis.upper()}"
            )
        if rot_dofs:
            displacement.extend([0.0, 0.0, 0.0])
            for index in rot_dofs:
                axis = "xyz"[index - 3]
                displacement[index] = require_number(
                    self.get_property(f"rotation_{axis}"), f"Rotation {axis.upper()}"
                )
        return all_dofs, displacement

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
            "cylindrical_radial_fixed": bool(self.get_property("cylindrical_radial_fixed")),
            "cylindrical_axial_fixed": bool(self.get_property("cylindrical_axial_fixed")),
            "cylindrical_tangential_fixed": bool(self.get_property("cylindrical_tangential_fixed")),
        }
        csys_name = str(self.get_property("csys_name") or "").strip()
        amp_name = str(self.get_property("amplitude_name") or "").strip()
        step_name = str(self.get_property("step_name") or "").strip()
        if csys_name:
            record["csys_name"] = csys_name
        if amp_name:
            record["amplitude_name"] = amp_name
        if step_name:
            record["step_name"] = step_name
        if support_type == "Elastic Support":
            record["foundation_stiffness"] = require_number(
                self.get_property("foundation_stiffness"), "Foundation stiffness", positive=True
            )
            ky = float(self.get_property("foundation_stiffness_y") or 0.0)
            kz = float(self.get_property("foundation_stiffness_z") or 0.0)
            if ky > 0.0:
                record["foundation_stiffness_y"] = ky
            if kz > 0.0:
                record["foundation_stiffness_z"] = kz
            record["stiffness_mode"] = str(self.get_property("stiffness_mode") or "Per Area")
        elif support_type == "Compression-Only":
            record["gap_spring_stiffness"] = require_number(
                self.get_property("gap_spring_stiffness"), "Gap spring stiffness", positive=True
            )
            record["gap_clearance"] = require_number(
                self.get_property("gap_clearance"), "Gap clearance", minimum=0.0
            )
        elif support_type == "Fixed Temperature":
            record["temperature"] = require_number(
                self.get_property("temperature_c"), "Fixed temperature"
            )
        elif support_type == "Submodel":
            record["submodel_global_frd"] = str(self.get_property("submodel_global_frd") or "").strip()
            record["submodel_step"] = int(self.get_property("submodel_step") or 1)
        if support_type == "Displacement" and self.get_property("vector_frame") == "Rotated Cartesian":
            record["cartesian_axes"] = _vector_rotation(self).T[:2].tolist()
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
        self.create_property("force_definition", "Components", widget_type="combo", items=FORCE_DEFINITIONS)
        self.create_property("force_x", 0.0, widget_type="float")
        self.create_property("force_y", -1000.0, widget_type="float")
        self.create_property("force_z", 0.0, widget_type="float")
        self.create_property("force_magnitude", 1000.0, widget_type="float")
        self.create_property("force_direction", "-Y", widget_type="combo", items=FORCE_DIRECTIONS)
        self.create_property("moment_x", 0.0, widget_type="float")
        self.create_property("moment_y", 0.0, widget_type="float")
        self.create_property("moment_z", 10000.0, widget_type="float")
        # Deformable spreads the moment over the face, which stays free to
        # deform; Rigid ties the face to a rigid body that carries it.
        self.create_property("moment_behavior", "Deformable", widget_type="combo", items=MOMENT_BEHAVIORS)
        self.create_property("rotational_speed_rpm", 3000.0, widget_type="float")
        self.create_property("rotation_axis", "Z", widget_type="combo", items=ROTATION_AXES)
        for axis in "xyz":
            self.create_property(f"rotation_origin_{axis}", 0.0, widget_type="float")
        _declare_vector_frame(self)
        self.create_property("pressure", 1.0, widget_type="float")
        self.create_property("direction", "Inward", widget_type="combo", items=["Inward", "Outward"])
        # Hydrostatic pressure: p(x) = rho_fluid * g * max(0, (x - p0) . d_hat)
        self.create_property("fluid_density", 1.0e-9, widget_type="float")
        self.create_property("hydrostatic_direction", "-Y", widget_type="combo", items=GRAVITY_DIRECTIONS)
        for axis in "xyz":
            self.create_property(f"zero_level_{axis}", 0.0, widget_type="float")
        # Variable pressure expression p(x, y, z)
        self.create_property("pressure_expression", "1.0", widget_type="string")
        # CSV mapped field pressure
        self.create_property("mapped_csv_path", "", widget_type="string")
        self.create_property("mapped_power", 2.0, widget_type="float")
        # Shell edge load (N/mm along edge)
        for axis in "xyz":
            self.create_property(f"edge_load_{axis}", 0.0, widget_type="float")
        # Body force (N/mm³)
        for axis in "xyz":
            self.create_property(f"body_force_{axis}", 0.0, widget_type="float")
        # Bolt Pre-Tension (*PRE-TENSION SECTION)
        self.create_property("pretension_force", 1000.0, widget_type="float")
        self.create_property("pretension_axis_x", 0.0, widget_type="float")
        self.create_property("pretension_axis_y", 0.0, widget_type="float")
        self.create_property("pretension_axis_z", 1.0, widget_type="float")
        self.create_property("pretension_lock_step", 2, widget_type="int")
        # Thermal loads
        self.create_property("temperature_c", 100.0, widget_type="float")
        self.create_property("heat_flux_w_mm2", 0.01, widget_type="float")
        self.create_property("heat_power_w", 10.0, widget_type="float")
        self.create_property("heat_generation_w_mm3", 0.001, widget_type="float")
        self.create_property("film_coefficient", 1.0e-5, widget_type="float")
        self.create_property("sink_temperature_c", 20.0, widget_type="float")
        self.create_property("emissivity", 0.8, widget_type="float")
        self.create_property("ambient_temperature_c", 20.0, widget_type="float")
        # Gravity
        self.create_property("gravity_accel", 9810.0, widget_type="float")
        self.create_property("gravity_direction", "-Y", widget_type="combo", items=GRAVITY_DIRECTIONS)
        # Amplitude, CSYS, Step, and Harmonic Phase linkage
        self.create_property("amplitude_name", "", widget_type="string")
        self.create_property("csys_name", "", widget_type="string")
        self.create_property("step_name", "", widget_type="string")
        self.create_property("phase_deg", 0.0, widget_type="float")

    @property
    def load_type(self) -> str:
        return str(self.get_property("load_type") or "Force")

    def type_name(self) -> str:
        return self.load_type

    def needs_selection(self) -> bool:
        return self.load_type not in BODY_LOAD_TYPES

    def force_vector(self, faces: list[Any] | None = None) -> list[float]:
        if str(self.get_property("force_definition") or "Components") == "Magnitude and Direction":
            magnitude = require_number(self.get_property("force_magnitude"), "Force magnitude", positive=True)
            direction = str(self.get_property("force_direction") or "-Y")
            if direction in AXIS_DIRECTIONS:
                unit = np.asarray(AXIS_DIRECTIONS[direction], dtype=float)
            else:
                unit = self._face_normal(faces or [])
                if "Inward" in direction:
                    unit = -unit
            return (magnitude * unit).tolist()
        vector = np.asarray(
            [require_number(self.get_property(f"force_{a}"), f"Force {a.upper()}") for a in "xyz"]
        )
        if float(np.linalg.norm(vector)) <= 1e-12:
            raise StudyError(f"{self.name()}: enter at least one non-zero force component.")
        return self._global_vector(vector)

    def _global_vector(self, vector: np.ndarray) -> list[float]:
        if self.get_property("vector_frame") != "Rotated Cartesian":
            return vector.tolist()
        return (_vector_rotation(self) @ vector).tolist()

    def _face_normal(self, faces: list[Any]) -> np.ndarray:
        """Area-weighted outward normal of the selected faces."""
        total = np.zeros(3)
        area_sum = 0.0
        for face in faces:
            if not hasattr(face, "normalAt"):
                raise StudyError(f"{self.name()}: a force normal to a face needs CAD faces.")
            normal = face.normalAt(face.Center())
            area = float(face.Area())
            total += area * np.array([normal.x, normal.y, normal.z], dtype=float)
            area_sum += area
        length = float(np.linalg.norm(total))
        if area_sum <= 0.0 or length < 0.5 * area_sum:
            raise StudyError(
                f"{self.name()}: the selected faces have no common normal. Pick flat faces "
                "that face the same way, or give the force by components."
            )
        return total / length

    def rotation_payload(self) -> dict[str, Any]:
        rpm = require_number(self.get_property("rotational_speed_rpm"), "Rotational speed", positive=True)
        axis = str(self.get_property("rotation_axis") or "Z")
        return {
            "omega": rpm * 2.0 * np.pi / 60.0,
            "rpm": rpm,
            "axis": list(AXIS_DIRECTIONS["+" + axis]),
            "origin": [
                require_number(self.get_property(f"rotation_origin_{a}"), f"Axis point {a.upper()}")
                for a in "xyz"
            ],
        }

    def moment_vector(self) -> list[float]:
        vector = np.asarray(
            [require_number(self.get_property(f"moment_{a}"), f"Moment {a.upper()}") for a in "xyz"]
        )
        if float(np.linalg.norm(vector)) <= 1e-12:
            raise StudyError(f"{self.name()}: enter at least one non-zero moment component.")
        return self._global_vector(vector)

    def payload(self, selection_payload: Any, mesh: Any = None, *, section_moment: bool = False) -> dict[str, Any]:
        load_type = self.load_type
        base: dict[str, Any] = {"name": self.name(), "mesh": mesh, "weight": 1.0}
        amp_name = str(self.get_property("amplitude_name") or "").strip()
        csys_name = str(self.get_property("csys_name") or "").strip()
        step_name = str(self.get_property("step_name") or "").strip()
        phase_deg = float(self.get_property("phase_deg") or 0.0)
        if amp_name:
            base["amplitude_name"] = amp_name
        if csys_name:
            base["csys_name"] = csys_name
        if step_name:
            base["step_name"] = step_name
        if abs(phase_deg) > 1e-12:
            base["phase_deg"] = phase_deg

        if load_type == "Gravity":
            accel = require_number(self.get_property("gravity_accel"), "Gravity acceleration", positive=True)
            direction = str(self.get_property("gravity_direction") or "-Y")
            return {**base, "type": "gravity", "accel": accel, "direction": direction,
                    "viz": {"load_type": "Gravity", "direction": direction}}
        if load_type == "Rotational Velocity":
            rotation = self.rotation_payload()
            return {**base, "type": "rotational_velocity", **rotation,
                    "viz": {"load_type": "Rotational Velocity", **rotation}}
        if load_type == "Body Force":
            vec = [require_number(self.get_property(f"body_force_{a}"), f"Body force {a.upper()}") for a in "xyz"]
            return {**base, "type": "body_force", "vector": vec,
                    "viz": {"load_type": "Body Force", "vector": vec}}
        if load_type == "Body Temperature":
            temp = require_number(self.get_property("temperature_c"), "Body temperature")
            faces = _geometries(selection_payload) if selection_payload is not None else []
            return {**base, "type": "body_temperature", "temperature": temp,
                    "geometries": faces, "viz": {"load_type": "Body Temperature", "temperature": temp}}
        if load_type == "Body Heat Generation":
            qgen = require_number(self.get_property("heat_generation_w_mm3"), "Heat generation")
            return {**base, "type": "heat_generation", "magnitude": qgen,
                    "viz": {"load_type": "Body Heat Generation", "magnitude": qgen}}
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
        if load_type == "Hydrostatic Pressure":
            faces = _geometries(selection_payload)
            if not faces:
                raise StudyError(f"{self.name()}: the selection is empty.")
            rho_f = require_number(self.get_property("fluid_density"), "Fluid density", positive=True)
            g_acc = require_number(self.get_property("gravity_accel"), "Gravity acceleration", positive=True)
            hdir = str(self.get_property("hydrostatic_direction") or "-Y")
            zero_pt = [require_number(self.get_property(f"zero_level_{a}"), f"Zero level {a.upper()}") for a in "xyz"]
            sign = 1.0 if self.get_property("direction") == "Inward" else -1.0
            return {
                **base, "type": "hydrostatic_pressure", "geometries": faces, "geometry": faces[0],
                "fluid_density": rho_f, "gravity_accel": g_acc, "direction": hdir,
                "gravity_dir": list(AXIS_DIRECTIONS.get(hdir, (0.0, -1.0, 0.0))),
                "zero_level": zero_pt, "sign": sign,
                "viz": {"load_type": "Hydrostatic Pressure", "bbox": _bbox(faces[0]), "color": "#00B0FF"},
            }
        if load_type == "Variable Pressure":
            faces = _geometries(selection_payload)
            if not faces:
                raise StudyError(f"{self.name()}: the selection is empty.")
            expr = str(self.get_property("pressure_expression") or "").strip()
            if not expr:
                raise StudyError(f"{self.name()}: enter a spatial pressure expression p(x, y, z).")
            sign = 1.0 if self.get_property("direction") == "Inward" else -1.0
            return {
                **base, "type": "variable_pressure", "geometries": faces, "geometry": faces[0],
                "expression": expr, "sign": sign,
                "viz": {"load_type": "Variable Pressure", "bbox": _bbox(faces[0]), "color": "#E040FB"},
            }
        if load_type == "Mapped Pressure":
            faces = _geometries(selection_payload)
            if not faces:
                raise StudyError(f"{self.name()}: the selection is empty.")
            csv_path = str(self.get_property("mapped_csv_path") or "").strip()
            power = require_number(self.get_property("mapped_power"), "IDW power", positive=True)
            sign = 1.0 if self.get_property("direction") == "Inward" else -1.0
            return {
                **base, "type": "mapped_pressure", "geometries": faces, "geometry": faces[0],
                "csv_path": csv_path, "power": power, "sign": sign,
                "viz": {"load_type": "Mapped Pressure", "bbox": _bbox(faces[0]), "color": "#AA00FF"},
            }
        if load_type == "Shell Edge Load":
            vec = [require_number(self.get_property(f"edge_load_{a}"), f"Edge load {a.upper()}") for a in "xyz"]
            ents = _geometries(selection_payload)
            if not ents and not self.selection.is_condition():
                raise StudyError(f"{self.name()}: the selection is empty.")
            rec = {**base, "type": "shell_edge_load", "vector": vec, "geometries": ents}
            if self.selection.is_condition():
                rec["condition"] = str(self.selection.get_property("condition") or "")
            return rec
        if load_type == "Bolt Pre-Tension":
            force_val = require_number(self.get_property("pretension_force"), "Pre-tension force", positive=True)
            axis = [
                require_number(self.get_property(f"pretension_axis_{a}"), f"Pre-tension axis {a.upper()}")
                for a in "xyz"
            ]
            if float(np.linalg.norm(axis)) <= 1e-12:
                raise StudyError(f"{self.name()}: enter a non-zero bolt pre-tension axis.")
            faces = _geometries(selection_payload)
            if not faces and not self.selection.is_condition():
                raise StudyError(f"{self.name()}: select the bolt shank cross-section or surface.")
            rec = {
                **base, "type": "bolt_pretension", "force": force_val, "axis": axis,
                "lock_step": int(self.get_property("pretension_lock_step") or 2),
                "geometries": faces,
            }
            if self.selection.is_condition():
                rec["condition"] = str(self.selection.get_property("condition") or "")
            return rec
        if load_type in ("Heat Flux", "Convection", "Radiation", "Concentrated Heat Flux"):
            faces = _geometries(selection_payload) if not self.selection.is_condition() else []
            if not faces and not self.selection.is_condition():
                raise StudyError(f"{self.name()}: the selection is empty.")
            rec: dict[str, Any] = {
                **base,
                "geometries": faces,
                "selection_entity_type": str(self.selection.get_property("entity_type") or "Face"),
            }
            if self.selection.is_condition():
                rec["condition"] = str(self.selection.get_property("condition") or "")
            if load_type == "Heat Flux":
                rec.update(
                    type="heat_flux",
                    magnitude=require_number(self.get_property("heat_flux_w_mm2"), "Heat flux"),
                )
            elif load_type == "Concentrated Heat Flux":
                rec.update(
                    type="concentrated_heat_flux",
                    magnitude=require_number(self.get_property("heat_power_w"), "Heat power"),
                )
            elif load_type == "Convection":
                rec.update(
                    type="convection",
                    film_coefficient=require_number(self.get_property("film_coefficient"), "Film coefficient", positive=True),
                    sink_temperature=require_number(self.get_property("sink_temperature_c"), "Sink temperature"),
                )
            else:
                rec.update(
                    type="radiation",
                    emissivity=require_number(self.get_property("emissivity"), "Emissivity", positive=True),
                    ambient_temperature=require_number(self.get_property("ambient_temperature_c"), "Ambient temperature"),
                )
            return rec
        if load_type == "Moment":
            entity = str(self.selection.get_property("entity_type") or "Face").title()
            if not section_moment and not self.selection.is_condition() and entity != "Face":
                raise StudyError(
                    f"{self.name()}: moment must be applied to a CAD face selection."
                )
            vector = self.moment_vector()
            behavior = str(self.get_property("moment_behavior") or "Deformable")
            record = {**base, "type": "moment", "vector": vector, "behavior": behavior}
            if behavior == "Rigid" and self.selection.is_condition():
                raise StudyError(f"{self.name()}: a rigid moment needs CAD faces.")
            if self.selection.is_condition():
                record.update(condition=str(self.selection.get_property("condition") or ""), viz=None)
                return record
            faces = _geometries(selection_payload)
            if not faces:
                raise StudyError(f"{self.name()}: the selection is empty.")
            record.update(
                geometries=faces,
                selection_entity_type=entity,
                viz={"load_type": "Moment", "vector": vector,
                     "magnitude_Nmm": float(np.linalg.norm(vector)),
                     "faces": _viz_faces(faces, with_bbox=False)},
            )
            return record
        if load_type not in ("Force", "Bearing Load"):
            raise StudyError(f"Unknown load type {load_type!r}.")
        if self.selection.is_condition():
            vector = self.force_vector()
            record = {**base, "type": "bearing_load" if load_type == "Bearing Load" else "force",
                      "vector": vector}
            record.update(condition=str(self.selection.get_property("condition") or ""), viz=None)
            return record
        faces = _geometries(selection_payload)
        if not faces:
            raise StudyError(f"{self.name()}: the selection is empty.")
        vector = self.force_vector(faces)
        record = {**base, "type": "bearing_load" if load_type == "Bearing Load" else "force",
                  "vector": vector}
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
        # Folding walls touch themselves, and steel on steel slides with friction;
        # 0.1 is the usual starting coefficient in crash models.
        self.create_property("wall_friction", 0.1, widget_type="float")
        self.create_property("wall_gap_mm", 0.0, widget_type="float")
        self.create_property("impactor_shape", IMPACTOR_SHAPES[0], widget_type="combo", items=IMPACTOR_SHAPES)
        self.create_property("pole_diameter_mm", DEFAULT_POLE_DIAMETER_MM, widget_type="float")
        self.create_property("pole_axis", "Z", widget_type="combo", items=("X", "Y", "Z"))
        self.create_property("self_contact_enabled", True, widget_type="bool")
        self.create_property("self_contact_friction", 0.1, widget_type="float")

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
        shape = str(self.get_property("impactor_shape") or IMPACTOR_SHAPES[0])
        pole = shape == "Rigid pole"
        diameter = (
            require_number(self.get_property("pole_diameter_mm"), "Pole diameter", positive=True)
            if pole else DEFAULT_POLE_DIAMETER_MM
        )
        scope = str(self.get_property("application_scope") or CRASH_SCENARIOS[0])
        axis_name = str(self.get_property("pole_axis") or "Z").strip().upper()
        if axis_name not in ("X", "Y", "Z"):
            raise StudyError("Pole axis must be X, Y or Z.")
        if pole and abs(float(velocity["XYZ".index(axis_name)])) > 0.9 * float(np.linalg.norm(velocity)):
            raise StudyError(
                "The pole axis is nearly parallel to the impact velocity. "
                "Choose a pole axis across the direction of travel."
            )
        if pole and scope == CRASH_SCENARIOS[0] and mass > 0.0:
            raise StudyError(
                "A rigid pole moves on a prescribed path and cannot carry impactor mass. "
                "Set Impactor mass to 0 to press the pole at constant speed, or choose "
                "Moving body to drive the part into a fixed pole."
            )
        return {
            "impactor_shape": shape,
            "pole_diameter_mm": diameter,
            "pole_axis": str(self.get_property("pole_axis") or "Z"),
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
