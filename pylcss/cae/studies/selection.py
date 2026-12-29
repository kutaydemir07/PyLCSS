# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.


"""Face, edge and vertex selections on a part's CAD shape or mesh.

A selection is either the entity indices picked in the 3D viewer or a rule
(direction, nearest point, box, coordinate range, tag, index, largest area)
that stays valid when parametric geometry changes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from .cad_selection import cad_entities, plural, select_on_cad
from .geometry import is_cad_shape
from .mesh_selection import mesh_points, picked_on_mesh, select_on_mesh
from .settings import SettingsBlock, StudyError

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


def canonical_selector_type(value: object) -> str:
    text = str(value or "Direction").strip()
    return _SELECTOR_TYPE_ALIASES.get(text.lower(), text)


def _canonical_direction(value: object) -> str:
    text = str(value or ">Z").strip().upper()
    return _DIRECTION_ALIASES.get(text, text)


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


@dataclass(frozen=True)
class SelectionRule:
    """The settings of a selection, ready for ``select_on_cad`` and ``select_on_mesh``."""

    method: str
    entity: str
    direction: str
    point: tuple[float, float, float]
    low: tuple[float, ...]
    high: tuple[float, ...]
    expression: str
    number: int
    tag: str


class SelectionSettings(SettingsBlock):
    """Which entities of which part a support, load or region applies to."""

    KIND = "selection"
    TITLE = "Selection"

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

    def lacks_picks(self) -> bool:
        """Whether the entities are to be picked in the viewer and none is."""
        method = canonical_selector_type(self.get_property("selector_type"))
        return method == "Picked" and not self.picked_indices()

    def summary(self) -> str:
        """One line describing what is selected, for outlines and tooltips."""
        method = canonical_selector_type(self.get_property("selector_type"))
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
        return canonical_selector_type(self.get_property("selector_type")) == "Mesh Condition"

    def entity(self) -> str:
        """Face, Edge or Vertex."""
        entity = str(self.get_property("entity_type") or "Face").title()
        return entity if entity in {"Face", "Edge", "Vertex"} else "Face"

    def rule(self) -> SelectionRule:
        def place(prefix: str) -> tuple[float, float, float]:
            x, y, z = (float(self.get_property(f"{prefix}_{axis}") or 0.0) for axis in "xyz")
            return x, y, z

        corners = list(zip(place("box_min"), place("box_max")))
        return SelectionRule(
            method=canonical_selector_type(self.get_property("selector_type")),
            entity=self.entity(),
            direction=_canonical_direction(self.get_property("direction")),
            point=place("near"),
            low=tuple(map(min, corners)),
            high=tuple(map(max, corners)),
            expression=str(self.get_property("range_expr") or "").strip(),
            number=int(self.get_property("face_index") or 0),
            tag=str(self.get_property("tag") or ""),
        )

    def resolve(self, target: Any) -> dict[str, Any]:
        """The selected ``entities`` of *target*, a CAD shape or a mesh; raises StudyError if there are none."""
        rule = self.rule()
        on_mesh = mesh_points(target) is not None
        if not on_mesh and not is_cad_shape(target):
            raise StudyError(f"The part has no CAD shape or mesh to select a {rule.entity.lower()} on.")
        try:
            if rule.method == "Picked":
                return {"entities": self._picked(target, rule.entity, on_mesh=on_mesh)}
            return {"entities": (select_on_mesh if on_mesh else select_on_cad)(target, rule)}
        except StudyError:
            raise
        except Exception as exc:
            logger.error("Selection (%s): %s", self.name(), exc)
            raise StudyError(f"{rule.entity} selection failed: {exc}") from exc

    def _picked(self, target: Any, entity: str, *, on_mesh: bool) -> list[Any]:
        what = entity.lower()
        tokens = [token.strip() for token in str(self.get_property("picked_entity_indices") or "").split(",")]
        unreadable = [token for token in tokens if token and not token.isdigit()]
        if unreadable:
            raise StudyError(f"The picked {what} list has an unreadable entry: {', '.join(unreadable)}.")
        numbers = [int(token) for token in tokens if token]
        if not numbers:
            raise StudyError(f"No {plural(what)} picked yet; use the 3D picker.")
        if on_mesh:
            found, what = picked_on_mesh(target, entity, numbers), f"mesh {what}"
        else:
            entities = cad_entities(target, entity)
            found = [entities[number] if number < len(entities) else None for number in numbers]
        missing = [str(number) for number, one in zip(numbers, found) if one is None]
        if missing:
            # A load on the rest of the pick would be a different load.
            message = (f"{len(missing)} of {len(numbers)} picked {plural(what)} no longer exist on this geometry "
                       f"({', '.join(missing)}). Pick the {plural(what)} again.")
            if not on_mesh:
                message += f" The shape now has {len(entities)}."
            raise StudyError(message)
        return found
