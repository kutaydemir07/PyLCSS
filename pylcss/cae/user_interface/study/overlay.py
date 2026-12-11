# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Support, load and impact symbols for the 3D view.

The study's conditions are resolved against the part geometry and turned
into the entries the viewer's boundary-condition overlay draws: anchors and
DOF stops on supports, arrows on forces, hatching on pressure faces, a
gravity arrow and the impact velocity. A condition whose selection cannot
be resolved is skipped and reported, so one unfinished item never hides
the others.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pylcss.cae.studies.conditions import ImpactSettings, LoadSettings, SupportSettings
from pylcss.cae.studies.runner import _resolve, _selection_target
from pylcss.cae.studies.settings import StudyError

_GRAVITY_COLOR = "#B875FF"
_PRESSURE_COLOR = "#ff3dbb"
_VELOCITY_COLOR = "#00e5ff"
_MOMENT_COLOR = "#f59e0b"


@dataclass
class ConditionOverlay:
    """Viewer entries for every condition of a study."""

    constraints: list[dict[str, Any]] = field(default_factory=list)
    load_faces: list[Any] = field(default_factory=list)
    load_vectors: list[dict[str, Any]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    def empty(self) -> bool:
        return not (self.constraints or self.load_faces or self.load_vectors)


def _format_force(value: float) -> str:
    value = abs(float(value))
    for scale, unit in ((1e6, "MN"), (1e3, "kN")):
        if value >= scale:
            return f"{value / scale:.3g} {unit}"
    return f"{value:.3g} N"


def _format_moment(value: float) -> str:
    value = abs(float(value))
    if value >= 1e6:
        return f"{value / 1e6:.3g} kN*m"
    if value >= 1e3:
        return f"{value / 1e3:.3g} N*m"
    return f"{value:.3g} N*mm"


def _face_center(face: Any) -> list[float] | None:
    if isinstance(face, dict):
        center = face.get("center")
        return [float(v) for v in center[:3]] if center is not None else None
    try:
        import cadquery as cq

        shape = face if hasattr(face, "Center") else cq.Shape.cast(face)
        point = shape.Center()
        return [float(point.x), float(point.y), float(point.z)]
    except Exception:
        return None


def _faces(selection: Any) -> list[Any]:
    from pylcss.cae.studies.conditions import _geometries

    return [face for face in _geometries(selection) if face is not None] if selection is not None else []


def _body_center(study, cache) -> list[float]:
    lows, highs = [], []
    for part in study.parts:
        try:
            shape = cache.shape(part, study.mesh) if part.geometry.is_mesh_source() else cache.shape(part)
            box = shape.val().BoundingBox() if hasattr(shape, "val") else shape.BoundingBox()
        except Exception:
            continue
        lows.append((box.xmin, box.ymin, box.zmin))
        highs.append((box.xmax, box.ymax, box.zmax))
    if not lows:
        return [0.0, 0.0, 0.0]
    return ((np.min(lows, axis=0) + np.max(highs, axis=0)) / 2.0).tolist()


def _first_case(study, load_name: str) -> str | None:
    for case in study.load_case_list():
        if load_name in case.loads:
            return case.name
    return None


def load_entry_for_case(entry: dict[str, Any], case) -> dict[str, Any] | None:
    """Apply the solved case's inclusion and scale to one load symbol."""
    name = entry.get("load_name")
    if name not in case.loads:
        return None
    factor = case.factor_for(name)
    if abs(factor) <= 1e-15:
        return None
    scoped = {**entry, "load_case": case.name}
    if "pressure_mpa" in scoped:
        scoped["pressure_mpa"] *= abs(factor)
        if factor < 0:
            scoped["direction"] = "Outward" if scoped["direction"] == "Inward" else "Inward"
    if "vector" in scoped:
        scoped["vector"] = [value * factor for value in scoped["vector"]]
        magnitude = scoped["magnitude_N"] * abs(factor)
        scoped["magnitude_N"] = magnitude
        if scoped.get("label"):
            quantity = scoped.get("quantity_type")
            if quantity == "rotation":
                # A case factor scales the centrifugal load, which goes with speed squared.
                rpm = float(scoped.get("rpm") or 0.0) * abs(factor) ** 0.5
                scoped["label"] = f"ω {rpm:.4g} rpm"
            elif quantity == "gravity":
                scoped["label"] = f"g {magnitude / 1000.0:.4g} m/s²"
            elif quantity == "moment":
                scoped["label"] = f"M {_format_moment(magnitude)}"
            else:
                scoped["label"] = f"F {_format_force(magnitude)}"
    return scoped


def collect_overlay(study, cache) -> ConditionOverlay:
    """Resolve every condition of *study* into viewer overlay entries."""
    overlay = ConditionOverlay()
    if study is None or not study.parts:
        return overlay
    # A free-flying body has no supports in the solver model; do not draw them.
    moving_body = study.impact is not None and not study.impact.needs_selection()
    for support in study.supports:
        if moving_body:
            break
        if not getattr(support, "is_enabled", lambda: True)():
            continue
        try:
            part, target, _mesh = _selection_target(study, support, cache, use_mesh=False)
            record = support.payload(_resolve(support, target))
        except (StudyError, ValueError) as exc:
            overlay.problems.append(str(exc))
            continue
        for face in record.get("geometries") or []:
            overlay.constraints.append({"face": face, "viz": record.get("viz") or {}, "part": part.name})
    # A modal analysis has no loads unless it is prestressed by them.
    modal = (study.kind == "fea" and getattr(study.solver, "is_modal", False)
             and not study.solver.get_property("prestressed_modal"))
    for load in study.loads if (study.uses_loads and not modal) else []:
        if not getattr(load, "is_enabled", lambda: True)():
            continue
        try:
            part, target, _mesh = _selection_target(study, load, cache, use_mesh=False)
            selection = _resolve(load, target) if load.needs_selection() else None
            if study.kind == "fea" and study.mesh.get_property("mesh_type") in {"Shell", "Beam"}:
                record = load.payload(selection, section_moment=True)
            else:
                record = load.payload(selection)
        except (StudyError, ValueError) as exc:
            overlay.problems.append(str(exc))
            continue
        case = _first_case(study, load.name()) if study.kind == "fea" else None
        kind = record.get("type")
        if kind == "gravity":
            from pylcss.cae.user_interface.cad.boundary_visuals import direction_from_label

            accel = float(record["accel"])
            direction = np.asarray(direction_from_label(str(record["direction"])), dtype=float)
            overlay.load_vectors.append({
                "centroid": _body_center(study, cache),
                "vector": (direction * accel).tolist(),
                "magnitude_N": accel,
                "quantity_type": "gravity",
                "label": f"g {accel / 1000.0:.4g} m/s²",
                "color": _GRAVITY_COLOR,
                "part": None,
                "load_name": load.name(),
            })
        elif kind == "rotational_velocity":
            axis = np.asarray(record["axis"], dtype=float)
            origin = np.asarray(record["origin"], dtype=float)
            center = np.asarray(_body_center(study, cache), dtype=float)
            # Draw the axis where it passes the part.
            on_axis = origin + float((center - origin) @ axis) * axis
            overlay.load_vectors.append({
                "centroid": on_axis.tolist(),
                "vector": axis.tolist(),
                "magnitude_N": float(record["rpm"]),
                "rpm": float(record["rpm"]),
                "quantity_type": "rotation",
                "label": f"ω {float(record['rpm']):.4g} rpm",
                "color": _MOMENT_COLOR,
                "part": None,
                "load_case": case,
                "load_name": load.name(),
            })
        elif kind == "pressure":
            for face in record.get("geometries") or []:
                overlay.load_faces.append({
                    "face": face,
                    "load_type": "Pressure",
                    "pressure_mpa": abs(float(record["pressure"])),
                    "direction": str(load.get_property("direction") or "Inward"),
                    "color": _PRESSURE_COLOR,
                    "part": part.name,
                    "load_name": load.name(),
                })
        elif kind == "moment":
            vector = [float(v) for v in record["vector"]]
            magnitude = float(np.linalg.norm(vector))
            for index, face in enumerate(record.get("geometries") or []):
                overlay.load_faces.append({"face": face, "part": part.name, "color": _MOMENT_COLOR,
                                           "load_name": load.name()})
                overlay.load_vectors.append({
                    "centroid": _face_center(face),
                    "face": face,
                    "vector": vector,
                    "magnitude_N": magnitude,
                    "quantity_type": "moment",
                    "color": _MOMENT_COLOR,
                    "label": f"M {_format_moment(magnitude)}" if index == 0 else None,
                    "_suppress_label": index > 0,
                    "load_case": case,
                    "load_name": load.name(),
                    "part": part.name,
                })
        else:
            vector = [float(v) for v in record["vector"]]
            magnitude = float(np.linalg.norm(vector))
            for index, face in enumerate(record.get("geometries") or []):
                overlay.load_faces.append({"face": face, "part": part.name, "load_name": load.name()})
                overlay.load_vectors.append({
                    "centroid": _face_center(face),
                    "face": face,
                    "vector": vector,
                    "magnitude_N": magnitude,
                    "quantity_type": "force",
                    "load_kind": kind,
                    # One label per load, not one per selected face.
                    "label": f"F {_format_force(magnitude)}" if index == 0 else None,
                    "_suppress_label": index > 0,
                    "load_case": case,
                    "load_name": load.name(),
                    "part": part.name,
                })
    impact = study.impact
    if impact is not None:
        try:
            _part, target, _mesh = _selection_target(study, impact, cache, use_mesh=False)
            record = impact.payload(_resolve(impact, target))
        except (StudyError, ValueError) as exc:
            overlay.problems.append(str(exc))
        else:
            velocity = [float(v) for v in record["velocity"]]
            speed = float(np.linalg.norm(velocity))
            faces = list(record.get("face_list") or [])
            anchors = [(face, _face_center(face)) for face in faces] or [(None, _body_center(study, cache))]
            for index, (face, center) in enumerate(anchors):
                overlay.load_faces.append({
                    "face": face,
                    "load_type": "Impact",
                    "centroid": center,
                    "vector": velocity,
                    "application_scope": record["application_scope"],
                    "wall_gap_mm": record["wall_gap_mm"],
                    "impactor_shape": record.get("impactor_shape"),
                    "pole_diameter_mm": record.get("pole_diameter_mm"),
                    "pole_axis": record.get("pole_axis"),
                })
                overlay.load_vectors.append({
                    "centroid": center,
                    "face": face,
                    "vector": velocity,
                    "magnitude_N": speed,
                    "quantity_type": "velocity",
                    "label": f"v {speed:.3g} m/s" if index == 0 else None,
                    "_suppress_label": index > 0,
                    "color": _VELOCITY_COLOR,
                })
    return overlay


__all__ = ["ConditionOverlay", "collect_overlay"]
