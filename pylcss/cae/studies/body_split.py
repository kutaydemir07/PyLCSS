# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Give every body of a CAD file a part of its own, with the supports, loads and mesh sizes that act on it."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

from .cad_selection import cad_entities
from .geometry import body_names, cad_solids
from .selection import SelectionSettings, canonical_selector_type
from .settings import StudyError
from .study_items import MeshControl, Part

if TYPE_CHECKING:
    from .model import Study

# The place of a selection in the study, such as ("load", 2), and for each body the numbers that
# the selected entities have on it.
Places = dict[tuple[str, int], dict[int, list[int]]]
_USES = {"control": "face sizing", "selection_set": "named selection", "support": "support", "load": "load"}


def _is_picked(selection: SelectionSettings) -> bool:
    return canonical_selector_type(selection.get_property("selector_type")) == "Picked"


def _acts_on(study: Study, part: Part) -> Callable[[SelectionSettings], bool]:
    """Whether a selection belongs to *part*; one without a part belongs to the first."""
    names = {part.name, ""} if study.parts[0] is part else {part.name}
    return lambda selection: str(selection.get_property("part") or "") in names


def selections_to_split(study: Study, part: Part) -> list[dict[str, Any]]:
    """The selections on *part* as plain data, for a separate process."""
    acts_on_part = _acts_on(study, part)

    def found() -> Iterator[tuple[str, int, SelectionSettings]]:
        for index, control in enumerate(study.mesh_controls):
            if (control.part or part.name) == part.name and _is_picked(control.selection):
                yield "control", index, control.selection
        for index, scope in enumerate(study.selection_sets.values()):
            if scope.get_property("part") == part.name:
                yield "selection_set", index, scope
        for kind, conditions in (("support", study.supports), ("load", study.loads)):
            for index, condition in enumerate(conditions):
                if condition.needs_selection() and acts_on_part(condition.selection):
                    yield kind, index, condition.selection

    return [{"kind": kind, "index": index, "selection": selection.values()} for kind, index, selection in found()
            if not selection.is_condition() and not selection.lacks_picks()]


def places_on_bodies(shape: Any, selections: list[dict[str, Any]]) -> Places:
    """Find the selected entities of the whole CAD shape on its bodies.

    Runs in a separate process, because OpenCASCADE would block the window.
    """
    bodies = cad_solids(shape)
    if len(bodies) <= 1:
        return {}
    numbered: dict[str, dict[int, list[tuple[Any, int, int]]]] = {}

    def entities_of(entity: str) -> dict[int, list[tuple[Any, int, int]]]:
        if entity not in numbered:
            table = numbered[entity] = {}
            for body, solid in enumerate(bodies):
                for number, one in enumerate(cad_entities(solid, entity)):
                    table.setdefault(one.hashCode(), []).append((one, body, number))
        return numbered[entity]

    places: Places = {}
    for entry in selections:
        selection = SelectionSettings("Body split", entry["selection"])
        table = entities_of(selection.entity())
        found = places[entry["kind"], entry["index"]] = {}
        for one in selection.resolve(shape)["entities"]:
            place = next(((body, number) for other, body, number in table.get(one.hashCode(), ())
                          if one.isSame(other)), None)
            if place is None:
                raise StudyError(
                    f"The body split cannot place every {selection.entity().lower()} selected for {_USES[entry['kind']]} "
                    f"{entry['index'] + 1} on one of the bodies. Select them again, then split.")
            found.setdefault(place[0], []).append(place[1])
    return places


def split_part(
    study: Study, part: Part, count: int, *, names: list[str] | None = None, places: Places | None = None,
) -> list[Part]:
    """Split *part* with names and places that were already found; no CAD call."""
    number = part.geometry.get_property("solid_index")
    is_whole = part.geometry.source == "CAD File" and int(-1 if number is None else number) < 0
    if study.single_part or part not in study.parts or count <= 1 or not is_whole:
        return []
    if not names or len(names) != count:
        names = body_names(part.geometry, count)
    split = _Split(study, part, places or {})
    split.make_parts(names)
    split.divide_mesh_sizes()
    split.divide_selection_sets()
    split.divide_conditions("support", study.supports)
    split.divide_conditions("load", study.loads)
    if study.impact is not None and split.acts_on_part(study.impact.selection):
        study.impact.selection.set_property("part", split.bodies[0].name)
    if hasattr(study.solver, "rename_contact_part"):
        study.solver.rename_contact_part(split.old_name, split.bodies[0].name)
    study.set_project_dir(study.project_dir)
    return split.bodies


class _Split:
    def __init__(self, study: Study, part: Part, places: Places) -> None:
        self.study, self.places = study, places
        self.old_name = part.name
        self.acts_on_part = _acts_on(study, part)
        self.bodies = [part]

    def make_parts(self, names: list[str]) -> None:
        study, part = self.study, self.bodies[0]
        at = study.parts.index(part)
        geometry = part.geometry.values()
        part.name = study.unique_name(names[0], (other.name for other in study.parts if other is not part))
        part.geometry.set_name(part.name)
        part.geometry.set_property("solid_index", 0, push_undo=False)
        for number, name in enumerate(names[1:], start=1):
            body = study.add_part(name)
            study.parts.insert(at + number, study.parts.pop())
            body.geometry.update({**geometry, "solid_index": number})
            body.material.update(part.material.values())
            body.section.update(part.section.values())
            body.beam_section.update(part.beam_section.values())
            self.bodies.append(body)

    def divide_mesh_sizes(self) -> None:
        controls: list[MeshControl] = []
        for index, control in enumerate(self.study.mesh_controls):
            if (control.part or self.old_name) != self.old_name:
                controls.append(control)
                continue
            groups = self.places.get(("control", index)) or {0: None}
            for body, picks in sorted(groups.items()):
                selection = control.selection.copy()
                selection.set_property("part", self.bodies[body].name)
                if picks is not None:
                    selection.set_picked_entities(picks)
                name = self.study.unique_name(control.name, (other.name for other in controls))
                controls.append(MeshControl(name, self.bodies[body].name, control.size_mm, selection))
        self.study.mesh_controls = controls

    def divide_selection_sets(self) -> None:
        """A set lies on one part, so a set on several bodies has to be picked again."""
        for index, scope in enumerate(self.study.selection_sets.values()):
            if scope.get_property("part") != self.old_name:
                continue
            if scope.is_condition():
                scope.set_property("part", self.bodies[0].name)
                continue
            groups = self.places.get(("selection_set", index), {})
            body, picks = next(iter(groups.items())) if len(groups) == 1 else (0, [])
            scope.set_property("part", self.bodies[body].name)
            if len(groups) != 1 or scope.get_property("selector_type") in {"Picked", "Index"}:
                scope.set_property("selector_type", "Picked")
                scope.set_picked_entities(picks)

    def divide_conditions(self, kind: str, conditions: list[Any]) -> None:
        """A support or load on several bodies becomes one for each of them."""
        divided = []
        names = {condition.name() for condition in conditions}
        for index, condition in enumerate(conditions):
            divided.append(condition)
            selection = condition.selection
            if not self.acts_on_part(selection):
                continue
            selection.set_property("part", self.bodies[0].name)
            if not condition.needs_selection() or selection.is_condition():
                continue
            groups = sorted(self.places.get((kind, index), {}).items())
            if not groups and _is_picked(selection):
                selection.set_picked_entities([])
            for position, (body, picks) in enumerate(groups):
                target = condition
                if position:
                    target = condition.copy()
                    target.set_name(self.study.unique_name(condition.name(), names))
                    names.add(target.name())
                    if kind == "load":
                        self._add_to_load_cases(condition.name(), target.name())
                    divided.append(target)
                self._place(target.selection, self.bodies[body].name, picks)
        conditions[:] = divided

    @staticmethod
    def _place(selection: SelectionSettings, part: str, picks: list[int]) -> None:
        selection.set_property("part", part)
        if _is_picked(selection):
            selection.set_picked_entities(picks)
        elif canonical_selector_type(selection.get_property("selector_type")) == "Index":
            selection.set_property("face_index", picks[0])

    def _add_to_load_cases(self, load: str, copy: str) -> None:
        for case in self.study.load_cases:
            if load in case.loads:
                case.loads.append(copy)
                if load in case.factors:
                    case.factors[copy] = case.factors[load]
