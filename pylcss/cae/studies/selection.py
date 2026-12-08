# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.


"""Face, edge and vertex selections on a part's CAD shape or mesh.

A selection is either the entity indices picked in the 3D viewer or a rule
(direction, nearest point, box, coordinate range, tag, index, largest area)
that stays valid when parametric geometry changes.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import cadquery as cq
import numpy as np

from .geometry import is_cad_shape
from .settings import SettingsBlock, StudyError

from .mesh_selection import (
    _MESH_COMPONENT_INDEX_BASE,
    _MESH_FACE_DIRECTIONS,
    _mesh_axis_tolerance,
    _mesh_boundary_face_data,
    _mesh_component_selection,
    _mesh_direction_selection,
    _mesh_points,
    _mesh_selection_payload,
    _surface_component_metrics,
)
from .selection_payloads import _selection_payload

logger = logging.getLogger(__name__)

_SELECTOR_TYPE_ALIASES = {
    "direction": "Direction",
    "nearesttopoint": "NearestToPoint",
    "nearest point": "NearestToPoint",
    "nearest_point": "NearestToPoint",
    "index": "Index",
    "face index": "Index",
    "face_index": "Index",
    "largest area": "Largest Area",
    "largest_area": "Largest Area",
    "tag": "Tag",
    "box": "Box",
    "bounding box": "Box",
    "bounding_box": "Box",
    "coordinate range": "Coordinate Range",
    "range expression": "Coordinate Range",
    "range_expression": "Coordinate Range",
}


_DIRECTION_ALIASES = {
    "+X": ">X",
    "-X": "<X",
    "+Y": ">Y",
    "-Y": "<Y",
    "+Z": ">Z",
    "-Z": "<Z",
    "X+": ">X",
    "X-": "<X",
    "Y+": ">Y",
    "Y-": "<Y",
    "Z+": ">Z",
    "Z-": "<Z",
}


def _canonical_selector_type(value: object) -> str:
    text = str(value or "Direction").strip()
    return _SELECTOR_TYPE_ALIASES.get(text.lower(), text)


def _canonical_face_direction(value: object) -> str:
    text = str(value or ">Z").strip().upper()
    return _DIRECTION_ALIASES.get(text, text)


_STOCK_DIRECTIONS = ("<X", ">X", "<Y", ">Y", "<Z", ">Z")


def _invalid_direction_message(selector: str, *, mesh: bool) -> str:
    stock = "<X, >X, <Y, >Y, <Z or >Z"
    if mesh:
        return f"'{selector}' is not a direction. A mesh part accepts {stock}."
    return (f"'{selector}' is not a valid direction. Use {stock}, or a CadQuery "
            "selector such as |Z or >Z[-2].")


SELECTOR_TYPES = (
    "Picked",
    "Direction",
    "NearestToPoint",
    "Box",
    "Coordinate Range",
    "Tag",
    "Index",
    "Largest Area",
    "Mesh Condition",
)


class SelectionSettings(SettingsBlock):
    """Which entities of which part a support, load or region applies to."""

    KIND = "selection"
    TITLE = "Selection"
    NODE_NAME = "Selection"

    def declare(self) -> None:
        self.create_property("part", "", widget_type="text")
        self.create_property(
            "entity_type", "Face", widget_type="combo", items=["Face", "Edge", "Vertex"]
        )
        self.create_property(
            "selector_type", "Picked", widget_type="combo", items=SELECTOR_TYPES
        )
        # Comma-separated entity indices stored by the 3D picker.
        self.create_property("picked_entity_indices", "", widget_type="string")
        self.create_property("direction", ">Z", widget_type="string")
        self.create_property("near_x", 0.0, widget_type="float")
        self.create_property("near_y", 0.0, widget_type="float")
        self.create_property("near_z", 0.0, widget_type="float")
        self.create_property("box_min_x", -10.0, widget_type="float")
        self.create_property("box_max_x", 10.0, widget_type="float")
        self.create_property("box_min_y", -10.0, widget_type="float")
        self.create_property("box_max_y", 10.0, widget_type="float")
        self.create_property("box_min_z", -10.0, widget_type="float")
        self.create_property("box_max_z", 10.0, widget_type="float")
        self.create_property("range_expr", "(x > 0) & (y < 20)", widget_type="string")
        self.create_property("face_index", 0, widget_type="int")
        self.create_property("tag", "top", widget_type="string")
        # Mesh-node expression such as "x < 0.001" evaluated by the solver.
        self.create_property("condition", "", widget_type="string")

    def picked_indices(self) -> list[int]:
        raw = str(self.get_property("picked_entity_indices") or "")
        return [int(token) for token in raw.split(",") if token.strip().isdigit()]

    def set_picked_entities(self, entity_indices) -> None:
        self.set_property(
            "picked_entity_indices", ",".join(str(int(i)) for i in entity_indices)
        )

    def summary(self) -> str:
        """One line describing what is selected, for outlines and tooltips."""
        method = _canonical_selector_type(self.get_property("selector_type"))
        entity = str(self.get_property("entity_type") or "Face").lower()
        if method == "Picked":
            count = len(self.picked_indices())
            if count == 0:
                return f"no {entity} picked"
            return f"{count} {entity}{'s' if count != 1 else ''} picked"
        if method == "Mesh Condition":
            return f"mesh nodes where {self.get_property('condition')}"
        detail = {
            "Direction": self.get_property("direction"),
            "Tag": self.get_property("tag"),
            "Coordinate Range": self.get_property("range_expr"),
            "Index": self.get_property("face_index"),
        }.get(method, "")
        return f"{entity}: {method} {detail}".strip()

    def is_condition(self) -> bool:
        return _canonical_selector_type(self.get_property("selector_type")) == "Mesh Condition"

    def resolve(self, target: Any) -> dict[str, Any]:
        """Return the selection payload on ``target`` or raise StudyError."""
        self.clear_error()
        method = _canonical_selector_type(self.get_property("selector_type"))
        if method == "Picked":
            payload = self._run_picked(target)
        else:
            payload = self.run(target)
        if payload is None:
            raise StudyError(self.get_error() or "The selection matched nothing.")
        return payload

    def run(self, target: Any) -> dict[str, Any] | None:
        raw_input = target
        method = _canonical_selector_type(self.get_property("selector_type"))
        entity_type = str(self.get_property("entity_type") or "Face").title()
        if entity_type not in {"Face", "Edge", "Vertex"}:
            entity_type = "Face"

        mesh_points = _mesh_points(raw_input)
        if mesh_points is not None:
            return self._run_mesh_selection(
                raw_input,
                mesh_points,
                method,
                entity_type,
            )
        return self._run_cad_selection(raw_input, method, entity_type)

    def _run_mesh_selection(
        self,
        raw_input: Any,
        mesh_points: np.ndarray,
        method: str,
        entity_type: str,
    ) -> dict[str, Any] | None:
        try:
            import numpy as np

            p = mesh_points
            tol = _mesh_axis_tolerance(p)
            ids = np.array([], dtype=int)
            label = method
            surface_faces = None

            if entity_type == "Edge":
                raise ValueError(
                    "A volume mesh has no stable CAD-edge identity. Select "
                    "the edge on the upstream CAD shape, then connect that "
                    "selection to the mesh-based boundary condition."
                )

            if entity_type == "Vertex":
                if method == "Direction":
                    selector = _canonical_face_direction(self.get_property("direction"))
                    axis = {"X": 0, "Y": 1, "Z": 2}.get(selector[-1:])
                    if axis is None or selector[:1] not in {"<", ">"}:
                        raise ValueError(
                            "Vertex direction must be one of <X, >X, <Y, >Y, <Z, >Z."
                        )
                    target = (
                        float(np.max(p[axis]))
                        if selector.startswith(">")
                        else float(np.min(p[axis]))
                    )
                    ids = np.where(np.abs(p[axis] - target) <= tol)[0]
                    label = selector
                elif method == "NearestToPoint":
                    pt = np.asarray(
                        [
                            float(self.get_property("near_x") or 0.0),
                            float(self.get_property("near_y") or 0.0),
                            float(self.get_property("near_z") or 0.0),
                        ]
                    )
                    ids = np.asarray(
                        [int(np.argmin(np.linalg.norm(p.T - pt, axis=1)))],
                        dtype=int,
                    )
                    label = f"nearest {pt.tolist()}"
                elif method == "Index":
                    idx = int(self.get_property("face_index") or 0)
                    if not 0 <= idx < p.shape[1]:
                        raise ValueError(
                            f"Mesh vertex index {idx} is out of range "
                            f"(0..{p.shape[1] - 1})."
                        )
                    ids = np.asarray([idx], dtype=int)
                    label = f"vertex {idx}"
                elif method == "Box":
                    lo = np.minimum(
                        np.asarray(
                            [
                                float(self.get_property("box_min_x") or 0.0),
                                float(self.get_property("box_min_y") or 0.0),
                                float(self.get_property("box_min_z") or 0.0),
                            ]
                        ),
                        np.asarray(
                            [
                                float(self.get_property("box_max_x") or 0.0),
                                float(self.get_property("box_max_y") or 0.0),
                                float(self.get_property("box_max_z") or 0.0),
                            ]
                        ),
                    )
                    hi = np.maximum(
                        np.asarray(
                            [
                                float(self.get_property("box_min_x") or 0.0),
                                float(self.get_property("box_min_y") or 0.0),
                                float(self.get_property("box_min_z") or 0.0),
                            ]
                        ),
                        np.asarray(
                            [
                                float(self.get_property("box_max_x") or 0.0),
                                float(self.get_property("box_max_y") or 0.0),
                                float(self.get_property("box_max_z") or 0.0),
                            ]
                        ),
                    )
                    ids = np.where(np.all((p.T >= lo) & (p.T <= hi), axis=1))[0]
                    label = "box"
                elif method == "Coordinate Range":
                    from pylcss.cae.solver_backends.selection import (
                        nodes_matching_condition,
                    )

                    label = str(self.get_property("range_expr") or "").strip()
                    ids = nodes_matching_condition(
                        raw_input,
                        label,
                        label="Select Vertex mesh range",
                    )
                else:
                    raise ValueError(
                        f"{method} is not meaningful for mesh vertices. "
                        "Use Direction, Nearest Point, Index, Bounding Box, "
                        "or Coordinate Range."
                    )

                payload = _mesh_selection_payload(
                    raw_input,
                    ids,
                    method,
                    label,
                    entity_type="Vertex",
                )
                if payload is None:
                    self.set_error("No mesh vertices matched the selector.")
                return payload

            if method == "Direction":
                selector = _canonical_face_direction(self.get_property("direction"))
                if selector not in _STOCK_DIRECTIONS:
                    self.set_error(_invalid_direction_message(selector, mesh=True))
                    return None
                ids, surface_faces = _mesh_direction_selection(raw_input, selector)
                label = selector

            elif method == "NearestToPoint":
                pt = np.asarray(
                    [
                        float(self.get_property("near_x") or 0.0),
                        float(self.get_property("near_y") or 0.0),
                        float(self.get_property("near_z") or 0.0),
                    ]
                )
                boundary = _mesh_boundary_face_data(raw_input)
                if boundary is None:
                    raise ValueError("The mesh has no resolvable exterior surface.")
                distances = np.linalg.norm(boundary["centers"] - pt, axis=1)
                nearest = int(np.argmin(distances))
                surface_faces = boundary["faces"][[nearest]]
                ids = np.unique(surface_faces.reshape(-1))
                label = f"nearest {pt.tolist()}"

            elif method == "Index":
                idx = int(self.get_property("face_index") or 0)
                if not 0 <= idx < len(_MESH_FACE_DIRECTIONS):
                    raise ValueError(
                        f"Mesh face index {idx} is out of range; use 0..{len(_MESH_FACE_DIRECTIONS) - 1}."
                    )
                selector = _MESH_FACE_DIRECTIONS[idx]
                ids, surface_faces = _mesh_direction_selection(raw_input, selector)
                label = selector

            elif method == "Largest Area":
                best = None
                for selector in _MESH_FACE_DIRECTIONS:
                    current, current_faces = _mesh_direction_selection(
                        raw_input, selector
                    )
                    area = _surface_component_metrics(raw_input, current_faces)[0]
                    if best is None or area > best[0]:
                        best = (area, selector, current, current_faces)
                if best is not None:
                    _area, label, ids, surface_faces = best

            elif method == "Box":
                min_pt = np.asarray(
                    [
                        float(self.get_property("box_min_x") or 0.0),
                        float(self.get_property("box_min_y") or 0.0),
                        float(self.get_property("box_min_z") or 0.0),
                    ]
                )
                max_pt = np.asarray(
                    [
                        float(self.get_property("box_max_x") or 0.0),
                        float(self.get_property("box_max_y") or 0.0),
                        float(self.get_property("box_max_z") or 0.0),
                    ]
                )
                lo = np.minimum(min_pt, max_pt)
                hi = np.maximum(min_pt, max_pt)
                boundary = _mesh_boundary_face_data(raw_input)
                if boundary is None:
                    raise ValueError("The mesh has no resolvable exterior surface.")
                mask = np.all(
                    (boundary["centers"] >= lo) & (boundary["centers"] <= hi),
                    axis=1,
                )
                surface_faces = boundary["faces"][mask]
                ids = (
                    np.unique(surface_faces.reshape(-1))
                    if surface_faces.size
                    else np.array([], dtype=int)
                )
                label = "box"

            elif method == "Coordinate Range":
                expr = str(self.get_property("range_expr") or "").strip()
                from pylcss.cae.solver_backends.selection import (
                    nodes_matching_condition,
                )
                from types import SimpleNamespace

                boundary = _mesh_boundary_face_data(raw_input)
                if boundary is None:
                    raise ValueError("The mesh has no resolvable exterior surface.")
                proxy = SimpleNamespace(p=boundary["centers"].T)
                face_ids = nodes_matching_condition(
                    proxy, expr, label="Select Face mesh range"
                )
                surface_faces = boundary["faces"][np.asarray(face_ids, dtype=int)]
                ids = (
                    np.unique(surface_faces.reshape(-1))
                    if surface_faces.size
                    else np.array([], dtype=int)
                )
                label = expr

            payload = _mesh_selection_payload(
                raw_input,
                ids,
                method,
                label,
                surface_faces=surface_faces,
                entity_type="Face",
            )
            if payload is None:
                self.set_error("No mesh nodes matched the selector")
                return None
            return payload
        except Exception as e:
            logger.error(
                "Selection (%s): mesh selection failed: %s", self.NODE_NAME, e
            )
            self.set_error(f"Mesh {entity_type.lower()} selection failed: {e}")
            return None

    def _run_cad_selection(
        self,
        raw_input: Any,
        method: str,
        entity_type: str,
    ) -> dict[str, Any] | None:
        if raw_input is not None and any(
            hasattr(raw_input, attr)
            for attr in (
                "val",
                "tessellate",
                "faces",
                "extrude",
                "edges",
                "toCompound",
                "add",
            )
        ):
            shape_input = raw_input
        else:
            shape_input = raw_input if is_cad_shape(raw_input) else None
        if not shape_input:
            self.set_error(f"The part has no CAD shape or mesh to select a {entity_type.lower()} on.")
            return None

        # Convert Assembly to Compound if needed
        if hasattr(shape_input, "toCompound"):
            try:
                shape_val = shape_input.toCompound()
            except Exception:
                shape_val = shape_input
        else:
            shape_val = shape_input

        # Wrap in a Workplane to ensure .faces() returns a Workplane object with .vals()
        if isinstance(shape_val, cq.Workplane):
            obj = shape_val
        else:
            obj = cq.Workplane("XY").newObject([shape_val])

        collection = {
            "Face": obj.faces,
            "Edge": obj.edges,
            "Vertex": obj.vertices,
        }[entity_type]

        def _workplane(
            selection: Any,
            entities: Sequence[Any],
        ) -> Any:
            if entity_type != "Face":
                return None
            try:
                return selection.workplane()
            except Exception:
                try:
                    return obj.newObject(entities).workplane()
                except Exception:
                    return None

        try:
            if method == "Direction":
                selector = _canonical_face_direction(self.get_property("direction"))
                if selector in {"<X", ">X", "<Y", ">Y", "<Z", ">Z"}:
                    # The stock directions can run in both preview and solve
                    # workers without entering CadQuery's shared string parser.
                    vector = cq.Vector(*(float(axis == selector[1]) for axis in "XYZ"))
                    selection = collection(cq.selectors.DirectionMinMaxSelector(vector, selector[0] == ">"))
                else:
                    try:
                        selection = collection(selector)
                    except Exception as exc:
                        # CadQuery's string grammar raises a pyparsing error
                        # whose text means nothing to a user.
                        if "parse" not in type(exc).__name__.lower():
                            raise
                        self.set_error(_invalid_direction_message(selector, mesh=False))
                        return None
                entities = selection.vals()
                logger.debug(
                    "Selection (%s): Direction %s found %d %s(s)",
                    self.NODE_NAME,
                    selector,
                    len(entities),
                    entity_type,
                )
                if not entities:
                    self.set_error(f"No {entity_type.lower()}s found with selector.")
                    return None
                return _selection_payload(
                    _workplane(selection, entities),
                    entities,
                    method,
                    entity_type,
                )

            elif method == "NearestToPoint":
                pt = (
                    self.get_property("near_x"),
                    self.get_property("near_y"),
                    self.get_property("near_z"),
                )
                selection = collection(cq.NearestToPointSelector(pt))
                entities = selection.vals()
                if not entities:
                    self.set_error(f"No {entity_type.lower()} found near the point.")
                    return None
                return _selection_payload(
                    _workplane(selection, entities),
                    entities,
                    method,
                    entity_type,
                )

            elif method == "Index":
                idx = int(self.get_property("face_index"))
                all_entities = collection().vals()
                if 0 <= idx < len(all_entities):
                    entities = [all_entities[idx]]
                    return _selection_payload(
                        _workplane(obj.newObject(entities), entities),
                        entities,
                        method,
                        entity_type,
                    )
                else:
                    self.set_error(
                        f"{entity_type} index {idx} is out of range "
                        f"(0..{len(all_entities) - 1})."
                    )
                    return None

            elif method == "Largest Area":
                if entity_type == "Vertex":
                    self.set_error(
                        "Largest Area is not meaningful for a vertex. "
                        "Use Nearest Point, Index, Direction, or a spatial range."
                    )
                    return None
                all_entities = collection().vals()
                if not all_entities:
                    self.set_error(
                        f"The connected shape has no {entity_type.lower()}s."
                    )
                    return None
                metric = (
                    (lambda entity: entity.Area())
                    if entity_type == "Face"
                    else (lambda entity: entity.Length())
                )
                selected = [max(all_entities, key=metric)]
                return _selection_payload(
                    _workplane(obj.newObject(selected), selected),
                    selected,
                    method,
                    entity_type,
                )

            elif method == "Tag":
                tag_name = self.get_property("tag")
                selection = collection(tag=tag_name)
                entities = selection.vals()
                if not entities:
                    self.set_error(
                        f"No {entity_type.lower()}s found with tag {tag_name!r}."
                    )
                    return None
                return _selection_payload(
                    _workplane(selection, entities),
                    entities,
                    method,
                    entity_type,
                )

            elif method == "Box":
                # Custom Box Selector
                a = np.asarray(
                    (
                        self.get_property("box_min_x"),
                        self.get_property("box_min_y"),
                        self.get_property("box_min_z"),
                    ),
                    dtype=float,
                )
                b = np.asarray(
                    (
                        self.get_property("box_max_x"),
                        self.get_property("box_max_y"),
                        self.get_property("box_max_z"),
                    ),
                    dtype=float,
                )
                min_pt = np.minimum(a, b)
                max_pt = np.maximum(a, b)

                def in_box(entity: Any) -> bool:
                    c = entity.Center()
                    return (
                        min_pt[0] <= c.x <= max_pt[0]
                        and min_pt[1] <= c.y <= max_pt[1]
                        and min_pt[2] <= c.z <= max_pt[2]
                    )

                entities = [entity for entity in collection().vals() if in_box(entity)]
                if not entities:
                    self.set_error(
                        f"No {entity_type.lower()} centers lie inside the specified box."
                    )
                    return None

                selection = obj.newObject(entities)
                return _selection_payload(
                    _workplane(selection, entities),
                    entities,
                    method,
                    entity_type,
                )

            elif method == "Coordinate Range":
                expr = self.get_property("range_expr")
                entities = []

                try:
                    from simpleeval import SimpleEval
                except ImportError:
                    self.set_error(
                        "Coordinate Range requires the simpleeval dependency."
                    )
                    return None

                evaluator = SimpleEval()
                parsed = evaluator.parse(expr)
                for entity in collection().vals():
                    c = entity.Center()
                    evaluator.names = {"x": c.x, "y": c.y, "z": c.z}
                    if evaluator.eval(expr, previously_parsed=parsed):
                        entities.append(entity)

                if not entities:
                    self.set_error(
                        f"No {entity_type.lower()} centers matched coordinate "
                        f"expression {expr!r}."
                    )
                    return None

                selection = obj.newObject(entities)
                return _selection_payload(
                    _workplane(selection, entities),
                    entities,
                    method,
                    entity_type,
                )

        except Exception as e:
            logger.error("Selection (%s): %s", self.NODE_NAME, e)
            self.set_error(f"{entity_type} selection failed: {e}")
            return None

    def _run_picked(self, target: Any) -> dict[str, Any] | None:
        entity_type = str(self.get_property("entity_type") or "Face").title()
        if entity_type not in {"Face", "Edge", "Vertex"}:
            entity_type = "Face"
        raw = self.get_property("picked_entity_indices") or ""
        face_indices = [
            int(token) for token in raw.split(",") if token.strip().isdigit()
        ]
        if not face_indices:
            self.set_error(f"No {entity_type.lower()}s picked yet; use the 3D picker.")
            return None

        raw_input = target
        if _mesh_points(raw_input) is not None:
            return self._run_picked_mesh(raw_input, face_indices, entity_type)
        return self._run_picked_cad(raw_input, face_indices, entity_type)

    def _run_picked_mesh(
        self,
        raw_input: Any,
        face_indices: Sequence[int],
        entity_type: str,
    ) -> dict[str, Any] | None:
        if entity_type == "Vertex":
            payload = _mesh_selection_payload(
                raw_input,
                face_indices,
                "Interactive",
                "picked mesh vertices",
                entity_type="Vertex",
            )
            if payload is None:
                self.set_error(
                    "None of the stored mesh vertex indices exist on this mesh."
                )
            return payload
        if entity_type == "Edge":
            self.set_error(
                "Mesh edges do not retain stable CAD-edge identity after "
                "remeshing. Pick the edge on the upstream CAD shape."
            )
            return None
        selected = []
        for idx in face_indices:
            if idx >= _MESH_COMPONENT_INDEX_BASE:
                selector, ids, surface_faces = _mesh_component_selection(raw_input, idx)
                if selector is None or ids.size == 0:
                    logger.warning(
                        "Picked selection: mesh patch index %s could not "
                        "be resolved on this mesh - skipped",
                        idx,
                    )
                    continue
                label = f"patch {idx} / {selector}"

            elif 0 <= idx < len(_MESH_FACE_DIRECTIONS):
                selector = _MESH_FACE_DIRECTIONS[idx]
                label = f"idx {idx} / {selector}"
                # Legacy saved projects used 0..5 to mean whole virtual
                # directional faces.  Keep that behavior for old examples,
                # while new GUI picks store connected patch ids >= 1000.
                ids, surface_faces = _mesh_direction_selection(raw_input, selector)
            else:
                logger.warning(
                    "Picked selection: mesh face index %s out of range "
                    "(valid 0..%s or connected patch ids >= %s) - skipped",
                    idx,
                    len(_MESH_FACE_DIRECTIONS) - 1,
                    _MESH_COMPONENT_INDEX_BASE,
                )
                continue

            payload = _mesh_selection_payload(
                raw_input,
                ids,
                "Interactive",
                label,
                surface_faces=surface_faces,
                entity_type="Face",
            )
            if isinstance(payload, dict):
                selected.extend(
                    [f for f in payload.get("entities") or [] if f is not None]
                )

        if not selected:
            self.set_error("None of the stored mesh face indices matched this mesh")
            return None
        return _selection_payload(None, selected, "Interactive", entity_type="Face")

    def _run_picked_cad(
        self,
        shape_input: Any,
        face_indices: Sequence[int],
        entity_type: str,
    ) -> dict[str, Any] | None:
        if not is_cad_shape(shape_input):
            self.set_error("The part has no CAD shape to pick entities on.")
            return None

        # Resolve shape
        if hasattr(shape_input, "toCompound"):
            try:
                shape_val = shape_input.toCompound()
            except Exception:
                shape_val = shape_input
        else:
            shape_val = shape_input

        if isinstance(shape_val, cq.Workplane):
            obj = shape_val
        else:
            obj = cq.Workplane("XY").newObject([shape_val])

        collection = {
            "Face": obj.faces,
            "Edge": obj.edges,
            "Vertex": obj.vertices,
        }[entity_type]
        try:
            all_faces = collection().vals()
        except Exception as e:
            self.set_error(f"Cannot enumerate {entity_type.lower()}s: {e}")
            return None

        selected = []
        for idx in face_indices:
            if 0 <= idx < len(all_faces):
                selected.append(all_faces[idx])
            else:
                logger.warning(
                    f"Picked selection: face index {idx} out of range "
                    f"({len(all_faces)} faces total) — skipped"
                )

        if not selected:
            self.set_error(
                f"None of the stored {entity_type.lower()} indices are valid "
                f"(shape has {len(all_faces)} {entity_type.lower()}s)."
            )
            return None

        wp = None
        if entity_type == "Face":
            try:
                wp = obj.newObject(selected).workplane()
            except Exception:
                pass

        return _selection_payload(wp, selected, "Interactive", entity_type=entity_type)
