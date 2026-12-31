# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Support, load and impact symbols for the 3D view.

The conditions of the study become entries that the viewer draws. An entry holds the values and
directions of the solver input, so a symbol shows what is solved. A condition whose selection is
missing is left out and reported.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.studies.coordinate_systems import apply_to_support
from pylcss.cae.solver_backends.calculix_step_cards import parse_step_targets
from pylcss.cae.solver_backends.plane_section import AXISYMMETRIC
from pylcss.cae.studies.mesh_selection import mesh_points, mesh_triangles
from pylcss.cae.studies.condition_payloads import load_record, resolve_selection, selection_target
from pylcss.cae.studies.settings import StudyError
from pylcss.cae.studies.time_curves import add_time_behavior
from pylcss.cae.user_interface.cad.boundary_visuals import direction_from_label, format_number
from pylcss.cae.user_interface.cad.condition_marks import field_pressures, load_label, support_label
from pylcss.cae.user_interface.cad.condition_moment import curve_peak
from pylcss.cae.user_interface.cad.condition_patches import BodySurface, Patch, patch_of, with_line_normals
from pylcss.translation import tr, tr_message, tr_name

logger = logging.getLogger(__name__)

_FIELD_PRESSURES = ("hydrostatic_pressure", "variable_pressure", "mapped_pressure")
# Tessellated CAD faces of earlier overlays, so an edited value costs no new meshing.
_CAD_PATCHES: OrderedDict[int, list[tuple[Any, Patch]]] = OrderedDict()
_MOST_CACHED_FACES = 4000


@dataclass
class ConditionOverlay:
    """Viewer entries for every condition of a study."""

    constraints: list[dict[str, Any]] = field(default_factory=list)
    load_faces: list[Any] = field(default_factory=list)
    load_vectors: list[dict[str, Any]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    turning_axis: tuple[float, float] | None = None  # ends of the drawn axis of a body of revolution, along Y

    def empty(self) -> bool:
        return not (self.constraints or self.load_faces or self.load_vectors)


def _cad_patch(face: Any) -> Patch:
    """The triangles of a CAD entity, kept while the same face is asked for again."""
    try:
        key = face.hashCode()
        for other, patch in _CAD_PATCHES.get(key, ()):
            if other.wrapped.IsEqual(face.wrapped):
                _CAD_PATCHES.move_to_end(key)
                return patch
    except Exception:
        return patch_of(face)
    patch = patch_of(face)
    _CAD_PATCHES.setdefault(key, []).append((face, patch))
    while len(_CAD_PATCHES) > _MOST_CACHED_FACES:
        _CAD_PATCHES.popitem(last=False)
    return patch


class _Collector:
    """Turns the conditions of one study into entries."""

    def __init__(self, study: Any, cache: Any) -> None:
        self.study = study
        self.cache = cache
        self.overlay = ConditionOverlay()
        self._mesh_patches: dict[Any, Patch] = {}
        self._mesh_surfaces: dict[str, BodySurface | None] = {}
        self._issues: list[str] | None = None
        self._edges: dict[int, Patch] = {}  # Edges of a 2D model, by the patch without normals.
        self._half = np.zeros(3)  # half the size of the box around every part
        self._center, self._size = self._body()

    # -- geometry ----------------------------------------------------------------
    def _body(self) -> tuple[list[float], float]:
        """Center and diagonal of the box around every part."""
        lows, highs = [], []
        for part in self.study.parts:
            try:
                shape = (self.cache.shape(part, self.study.mesh) if part.geometry.is_mesh_source()
                         else self.cache.shape(part))
                if part.geometry.is_mesh_source():
                    points = mesh_points(shape)
                    lows.append(points.min(axis=1))
                    highs.append(points.max(axis=1))
                    continue
                box = shape.val().BoundingBox() if hasattr(shape, "val") else shape.BoundingBox()
            except Exception:
                continue
            lows.append((box.xmin, box.ymin, box.zmin))
            highs.append((box.xmax, box.ymax, box.zmax))
        if not lows:
            return [0.0, 0.0, 0.0], 1.0
        low, high = np.min(lows, axis=0), np.max(highs, axis=0)
        self._half = 0.5 * (high - low)
        if self.study.is_plane and self.study.mesh.get_property("mesh_type") == AXISYMMETRIC:
            beyond = 0.1 * float(max(high[:2] - low[:2]))
            self.overlay.turning_axis = (float(low[1]) - beyond, float(high[1]) + beyond)
        return ((low + high) / 2.0).tolist(), max(float(np.linalg.norm(high - low)), 1e-9)

    def _patches(self, faces: list[Any], part: Any, target: Any) -> list[Patch]:
        patches = []
        for face in faces:
            if not isinstance(face, dict):
                patches.append(_cad_patch(face))
                continue
            if part.name not in self._mesh_surfaces:
                self._mesh_surfaces[part.name] = BodySurface.of(target)
            key = (part.name, tuple(face["node_ids"]))
            if key not in self._mesh_patches:
                self._mesh_patches[key] = patch_of(face, self._mesh_surfaces[part.name])
            patches.append(self._mesh_patches[key])
        if self.study.is_plane:
            patches = [self._edge(patch, part, target) if len(patch.lines) else patch for patch in patches]
        return [patch for patch in patches if len(patch.vertices)]

    def _edge(self, patch: Patch, part: Any, target: Any) -> Patch:
        """An edge of a 2D model, which has a direction as a face has."""
        if id(patch) not in self._edges:
            if part.geometry.is_mesh_source():
                sheets = [Patch(mesh_points(target).T, mesh_triangles(target))]
            else:
                sheets = [_cad_patch(face) for face in target.faces().vals()]
            first = np.cumsum([0, *(len(sheet.vertices) for sheet in sheets)])
            sheet = Patch(np.concatenate([sheet.vertices for sheet in sheets]),
                          np.concatenate([sheet.triangles + start for sheet, start in zip(sheets, first)]))
            self._edges[id(patch)] = with_line_normals(patch, sheet)
        return self._edges[id(patch)]

    def _entry(self, condition: Any, part: Any, target: Any, record: dict[str, Any]) -> dict[str, Any]:
        """What every entry holds; a selection of mesh nodes has no face to draw on."""
        faces = [face for face in record.get("geometries") or [] if face is not None]
        entry = {
            "name": condition.name(),
            "part": part.name,
            "part_is_mesh": part.geometry.is_mesh_source(),
            "patches": self._patches(faces, part, target),
            "body_center": self._center,
            "body_size": self._size,
        }
        if record.get("condition"):
            self._note(tr("{name} acts on mesh nodes ({condition}) and has no symbol",
                          name=tr_name(condition.name()), condition=record['condition']))
        return entry

    def _note(self, text: str) -> None:
        self.overlay.load_faces.append({"kind": "note", "text": text, "part": None})

    # -- conditions ----------------------------------------------------------------
    def collect(self) -> ConditionOverlay:
        study = self.study
        # A free-flying body has no supports in the solver model; do not draw them.
        if study.impact is None or not study.impact.moving_body:
            for support in study.acting_supports():
                self._try(self._add_support, support)
        for load in study.acting_loads():
            self._try(self._add_load, load)
        if study.impact is not None:
            self._try(self._add_impact, study.impact)
        if study.kind == "cfd":
            self._add_stream()
            for item in study.boundaries:
                if item.is_enabled() and not item.selection.lacks_picks():
                    self._try(self._add_boundary, item)
        self._finish()
        return self.overlay

    def _try(self, add: Any, condition: Any) -> None:
        """Add one condition; its failure never hides the others."""
        try:
            add(condition)
        except (StudyError, ValueError, SolverBackendError) as exc:
            # The solver refuses this condition too, for the same reason.
            name = condition.name()
            if not self._is_listed(name):
                reason = f"{name}: {str(exc).removeprefix(name + ': ')}"
                self.overlay.problems.append(reason)
                self._note(tr_message(reason))
        except Exception as exc:
            logger.warning("No symbol for %s.", condition.type_name() or "a condition", exc_info=True)
            self.overlay.problems.append(f"{condition.name()}: {exc}")
            self._note(tr("{name} could not be drawn", name=tr_name(condition.name())))

    def _is_listed(self, name: str) -> bool:
        """Whether the study already asks for a missing input of this condition."""
        if self._issues is None:
            self._issues = self.study.issues()
        return any(issue.startswith(f"{name}:") for issue in self._issues)

    def _course(self, condition: Any) -> dict[str, Any]:
        """When a support or load acts: its time curve, its phase and the steps that it is limited to."""
        study = self.study
        if study.kind != "fea":
            return {}
        try:
            behavior = add_time_behavior(study, condition, {})
        except StudyError:
            behavior = {}  # An unfinished curve is listed among the missing inputs.
        course = {
            "acts": (f"{condition.KIND}s", condition.name()),
            "time_curve": behavior.get("time_curve"),
            "phase": behavior.get("phase_deg"),
        }
        if study.solver.get_property("analysis_type") == "Multi-Step":
            course["steps"] = parse_step_targets(condition.get_property("step_name"))
        if condition.type_name() in ("Fixed Temperature", "Body Temperature"):
            course["start"] = study.solver.initial_temperature()
        return course

    def _add_support(self, support: Any) -> None:
        from pylcss.cae.solver_backends.calculix_supports import constraint_transform_spec

        part, target = selection_target(self.study, support, self.cache)
        record = apply_to_support(self.study, support, support.payload(resolve_selection(support, target)))
        kind = record["support_type"]
        entry = {**self._entry(support, part, target, record), **self._course(support), "kind": kind}
        if not entry["patches"]:
            return
        entry["fixed_dofs"] = list(record.get("fixed_dofs") or [])
        entry["displacement"] = record.get("displacement")
        entry["temperature"] = record.get("temperature")
        local_axes = record.get("cartesian_axes") is not None or record.get("cylindrical_axes") is not None
        if local_axes or kind in ("Roller / Frictionless", "Cylindrical"):
            entry["fixed_dofs"], entry["frame"] = constraint_transform_spec(
                record, record["geometries"], support.name())
        if kind == "Roller / Frictionless":
            entry["stop"] = "roller"
        entry["label"] = support_label(entry)
        self.overlay.constraints.append(entry)

    def _load_record(self, load: Any) -> tuple[Any, Any, dict[str, Any]]:
        study = self.study
        part, target = selection_target(study, load, self.cache)
        selection = resolve_selection(load, target) if load.needs_selection() else None
        return part, target, load_record(study, load, selection)

    def _add_load(self, load: Any) -> None:
        part, target, record = self._load_record(load)
        entry = {**self._entry(load, part, target, record), **self._course(load), "load_name": load.name()}
        entry.update(self._load_values(load, record, entry))
        body = entry["kind"] in ("gravity", "body_force", "rotation") or not load.needs_selection()
        if body:
            entry["part"] = part.name if load.can_act_on_one_part() and load.selection.get_property("part") else None
        elif not entry["patches"]:
            return
        entry["load_cases"], entry["case_values"] = self._case_values(load, entry)
        entry["label"] = load_label(entry)
        self.overlay.load_vectors.append(entry)

    def _load_values(self, load: Any, record: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
        """The kind of symbol, the direction and the value of a load."""
        kind = record["type"]
        if kind == "gravity":
            return {"kind": "gravity", "vector": direction_from_label(str(record["direction"])).tolist(),
                    "magnitude": float(record["accel"])}
        if kind == "rotational_velocity":
            axis, origin = (np.asarray(record[key], dtype=float) for key in ("axis", "origin"))
            # Draw the axis where it passes the part.
            origin = origin + float((np.asarray(self._center) - origin) @ axis) * axis
            return {"kind": "rotation", "vector": axis.tolist(), "origin": origin.tolist(),
                    "magnitude": float(record["rpm"])}
        if kind == "pressure":
            # CalculiX pressure is positive into the part.
            return {"kind": "pressure", "magnitude": float(record["pressure"])}
        if kind in _FIELD_PRESSURES:
            return self._pressure_field(load, record, entry)
        if kind == "heat_flux":
            return {"kind": "heat", "quantity": kind, "magnitude": float(record["magnitude"])}
        if kind == "concentrated_heat_flux":
            return {"kind": "heat", "quantity": kind, "magnitude": float(record["magnitude"])}
        if kind == "convection":
            return {"kind": "exchange", "quantity": kind, "magnitude": float(record["sink_temperature"])}
        if kind == "radiation":
            return {"kind": "exchange", "quantity": kind, "magnitude": float(record["ambient_temperature"])}
        if kind == "body_temperature":
            return {"kind": "temperature", "quantity": kind, "magnitude": float(record["temperature"])}
        if kind == "heat_generation":
            return {"kind": "temperature", "quantity": kind, "magnitude": float(record["magnitude"])}
        if kind == "bolt_pretension":
            return {"kind": "pretension", "magnitude": float(record["force"])}
        vector = [float(value) for value in record["vector"]]
        kinds = {"force": "force", "bearing_load": "bearing", "moment": "moment",
                 "shell_edge_load": "edge", "body_force": "body_force"}
        return {"kind": kinds[kind], "vector": vector, "magnitude": float(np.linalg.norm(vector))}

    def _pressure_field(self, load: Any, record: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
        """A pressure that varies over the faces, with its range for the name."""
        values = {"kind": "pressure", "field": dict(record), "magnitude": 0.0}
        if record["type"] == "mapped_pressure":
            from pylcss.cae.solver_backends.calculix_loads import load_mapped_csv

            values["field"]["samples"] = load_mapped_csv(record["csv_path"])
        points = np.concatenate([patch.vertices for patch in entry["patches"]])
        pressures = field_pressures(values, points)
        values["range"] = (float(pressures.min()), float(pressures.max()))
        values["largest"] = values["magnitude"] = float(np.abs(pressures).max())
        if values["largest"] <= 0.0:
            self._note(tr("{name} is zero on every selected face", name=tr_name(load.name())))
        return values

    def _case_values(self, load: Any, entry: dict[str, Any]) -> tuple[list[str], list[float]]:
        """Cases that use the load and its value in each; notes the factors on the entry."""
        cases = [case for case in self.study.load_case_list() if load.name() in case.loads]
        try:
            factors = [case.factor_for(load.name()) for case in cases]
        except StudyError:
            entry["case_note"] = " " + tr("(load case factor unreadable)")
            return [], []
        acting = [(case.name, factor) for case, factor in zip(cases, factors) if abs(factor) > 1e-15]
        if not acting:
            entry["case_note"] = " " + tr("(in no load case)") if self.study.load_cases else ""
            return [], []
        low, high = min(factor for _, factor in acting), max(factor for _, factor in acting)
        if high - low > 1e-9 * max(abs(low), abs(high)):
            entry["case_note"] = " " + tr("×{low} to ×{high}", low=format_number(low), high=format_number(high))
        elif abs(low - 1.0) > 1e-9:
            entry["case_note"] = f" ×{format_number(low)}"
        # Turning the speed round leaves the centrifugal load as it is.
        entry["reversed"] = high < 0.0 and entry["kind"] != "rotation"
        return [name for name, _ in acting], [factor * float(entry.get("magnitude") or 0.0) for _, factor in acting]

    def _add_impact(self, impact: Any) -> None:
        part, target, record = self.study.parts[0], None, impact.payload()
        if impact.needs_selection():
            part, target = selection_target(self.study, impact, self.cache)
            record = impact.payload(resolve_selection(impact, target))
        velocity = [float(value) for value in record["velocity"]]
        entry = self._entry(impact, part, target, {"geometries": record.get("face_list")})
        entry.update(
            kind="velocity", part=None, vector=velocity, magnitude=float(np.linalg.norm(velocity)),
            wall={key: record[key] for key in ("application_scope", "impactor_shape", "pole_diameter_mm", "pole_axis")},
        )
        entry["label"] = load_label(entry)
        self.overlay.load_vectors.append(entry)

    def _add_stream(self) -> None:
        """An arrow that meets the front of a body in a stream."""
        solver = self.study.solver
        if not solver.is_external:
            return
        try:
            stream = solver.stream()
        except StudyError:
            return  # listed among the missing inputs
        speed = float(np.linalg.norm(stream))
        along = stream / speed
        self.overlay.load_vectors.append({
            "kind": "stream", "name": "Stream", "part": None, "part_is_mesh": False, "patches": [],
            "body_center": self._center, "body_size": self._size, "vector": stream.tolist(),
            "origin": np.asarray(self._center) - along * float(np.abs(along) @ self._half),
            "label": f"{format_number(speed)} m/s"})

    def _add_boundary(self, item: Any) -> None:
        """A boundary condition of a flow."""
        from pylcss.cae.user_interface.flow.steps import boundary_value

        part, target = selection_target(self.study, item, self.cache)
        found = resolve_selection(item, target)
        values = item.solver_values(heat=self.study.solver.has_heat)
        kind = values["kind"]
        entry = self._entry(item, part, target, {"geometries": found["entities"] if found else []})
        if not entry["patches"]:
            return
        warm = kind == "wall" and values.get("heat", "adiabatic") != "adiabatic"
        entry["kind"] = "warm_wall" if warm else kind
        if values.get("vector") is not None:
            entry["vector"] = values["vector"]
        elif values.get("axis") is not None:
            axis = np.asarray(values["axis"]) * (1.0 if values["omega"] >= 0.0 else -1.0)
            origin = 1000.0 * np.asarray(values["origin"])
            entry["axis"] = axis.tolist()
            entry["origin"] = origin + float((np.asarray(self._center) - origin) @ axis) * axis
        entry["label"] = " ".join(text for text in (tr_name(item.name()), boundary_value(item)) if text)
        self.overlay.load_vectors.append(entry)

    # -- what depends on all conditions ----------------------------------------------
    def _finish(self) -> None:
        """Let conditions on one face take turns and size the forces against each other."""
        entries = [*self.overlay.constraints, *self.overlay.load_vectors]
        users: dict[int, int] = {}
        for entry in entries:
            for patch in entry["patches"]:
                users[id(patch)] = users.get(id(patch), 0) + 1
        seen: dict[int, int] = {}
        for entry in entries:
            entry["turns"] = []
            for patch in entry["patches"]:
                turn = seen.get(id(patch), 0)
                seen[id(patch)] = turn + 1
                entry["turns"].append((turn, users[id(patch)]))
        on_body = [entry for entry in self.overlay.load_vectors if not entry["patches"]]
        for index, entry in enumerate(on_body):
            entry["body_turn"] = (index, len(on_body))
        forces = [entry for entry in self.overlay.load_vectors if entry["kind"] in ("force", "bearing")]
        peaks = [entry["magnitude"] * abs(curve_peak(entry.get("time_curve"))) for entry in forces]
        largest = max(peaks, default=0.0)
        for entry, peak in zip(forces, peaks):
            # Three decades span the lengths: a ten times larger force is one step longer.
            entry["ratio"] = 1.0 + 0.15 * max(np.log10(max(peak / largest, 1e-3)), -3.0) if largest else 1.0


def load_entry_for_case(entry: dict[str, Any], case) -> dict[str, Any] | None:
    """Scale the symbol of a load by its factor in the load case, or leave it out."""
    if entry.get("kind") in ("note", "velocity"):
        return entry
    name = entry.get("load_name")
    if name not in case.loads:
        return None
    factor = case.factor_for(name)
    if abs(factor) <= 1e-15:
        return None
    scoped = {**entry, "case_note": "", "reversed": factor < 0.0, "load_cases": [case.name]}
    if entry["kind"] in ("heat", "exchange", "temperature"):
        if abs(factor - 1.0) > 1e-9:
            scoped["case_note"] = f" ×{format_number(factor)}"
    else:
        # A case factor scales the centrifugal load, which goes with speed squared.
        scale = abs(factor) ** 0.5 if entry["kind"] == "rotation" else abs(factor)
        scoped["magnitude"] = entry["magnitude"] * scale
        if entry.get("range"):
            scoped["range"] = tuple(sorted(value * factor for value in entry["range"]))
    if entry["kind"] == "rotation":
        scoped["reversed"] = False
    scoped["case_values"] = [scoped.get("magnitude") or 0.0]
    scoped["label"] = load_label(scoped)
    return scoped


def collect_overlay(study, cache) -> ConditionOverlay:
    """Return the entries of all conditions of *study*."""
    if study is None or not study.parts:
        return ConditionOverlay()
    return _Collector(study, cache).collect()


__all__ = ["ConditionOverlay", "collect_overlay", "load_entry_for_case"]
