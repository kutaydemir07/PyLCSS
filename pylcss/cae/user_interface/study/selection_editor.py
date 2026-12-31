# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Where a support, a load or a mesh size applies."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.model import Study
from pylcss.cae.studies.selection import SELECTOR_TYPES, SelectionSettings
from pylcss.cae.studies.study_items import OBSTACLE
from pylcss.cae.user_interface.entities import entity_count, entity_name
from pylcss.translation import tr, tr_message, tr_name
from pylcss.user_interface.common.theme_manager import set_look
from pylcss.user_interface.common.ui_kit import SegmentedControl, field_hint

from .form_rows import SectionPanel
from .forms import Field, SettingsForm
from .page_base import Page

_RULES = tuple(name for name in SELECTOR_TYPES if name != "Picked")


def _selection_fields(study: Study, faces_only: bool = False) -> list:
    method = lambda *values: (lambda block: str(block.get_property("selector_type")) in values)  # noqa: E731
    generative = study.kind == "generative"
    # An obstacle is empty space, so nothing acts on it.
    names = [part.name for part in study.parts if not generative or part.role != OBSTACLE]
    fields = []
    if len(study.parts) > 1:
        fields.append(Field(
            "part", tr("Body") if generative else tr("Part"), items=["", *names],
            labels={"": tr("Choose body") if generative else tr("Choose part"), **{name: tr_name(name) for name in names}}))
    if not faces_only:
        fields.append(Field("entity_type", tr("Entity")))
    hide_mesh_condition = faces_only or study.kind in {"topopt", "generative"}
    # A face index changes whenever the CAD model is rebuilt, so new selections
    # use a geometric rule; a saved Index rule still shows as the current value.
    rules = [rule for rule in _RULES
             if rule != "Index" and (not hide_mesh_condition or rule != "Mesh Condition")]
    fields += [
        Field("selector_type", tr("Rule"), lambda block: str(block.get_property("selector_type")) != "Picked",
              items=rules, labels={"NearestToPoint": tr("Nearest to point")},
              tooltip=tr("A rule follows the geometry when dimensions change. Direction/Box/Point/"
                         "Range/Largest Area select by position; Tag uses faces named in a "
                         "CadQuery part; Mesh Condition is a solver-side node expression such as x < 0.001.")),
        Field("direction", tr("Direction"), method("Direction"),
              tooltip=tr("CadQuery selector: >Z top, <Z bottom, >X, <X, >Y, <Y, |Z parallel to Z.")),
        Field("near_x", tr("Point X (mm)"), method("NearestToPoint")),
        Field("near_y", tr("Point Y (mm)"), method("NearestToPoint")),
        Field("near_z", tr("Point Z (mm)"), method("NearestToPoint")),
        Field("box_min_x", tr("Box min X (mm)"), method("Box")),
        Field("box_max_x", tr("Box max X (mm)"), method("Box")),
        Field("box_min_y", tr("Box min Y (mm)"), method("Box")),
        Field("box_max_y", tr("Box max Y (mm)"), method("Box")),
        Field("box_min_z", tr("Box min Z (mm)"), method("Box")),
        Field("box_max_z", tr("Box max Z (mm)"), method("Box")),
        Field("range_expr", tr("Range"), method("Coordinate Range"),
              tooltip=tr("Condition on the center of the entity, e.g. (x > 0) & (y < 20).")),
        Field("tag", tr("Tag"), method("Tag"), tooltip=tr("Face tag of the CadQuery script.")),
        Field("face_index", tr("Index"), method("Index"), minimum=0,
              tooltip=tr("Counted from 0. It can change when the CAD model is rebuilt.")),
        Field("condition", tr("Node condition"), method("Mesh Condition"),
              tooltip=tr("Condition on the mesh node coordinates in mm, e.g. x < 0.001.")),
    ]
    return fields


class SelectionEditor(SectionPanel):
    """Where a condition applies: entities picked in the viewer or a selection rule."""

    def __init__(self, workbench, selection: SelectionSettings, *, title: str = "Applies to",
                 optional_text: str | None = None, faces_only: bool = False) -> None:
        super().__init__(title)
        self.workbench = workbench
        self.selection = selection
        self.faces_only = faces_only
        self._picking = False
        current = str(selection.get_property("selector_type") or "Picked")
        self._last_rule = current if current in _RULES else "Direction"
        study = workbench.study
        if not selection.get_property("part") and len(study.parts) == 1:
            selection.set_property("part", study.parts[0].name)
        layout = self.body_layout
        if optional_text:
            layout.addWidget(field_hint(optional_text))
        # Picked entities that a rule now overrides; they come back with Picked.
        self._replaced_picks = 0
        self.scope = SegmentedControl([tr("Picked"), tr("Rule")])
        self.scope.setToolTip(tr("Picked: entities clicked in the 3D view.\n"
                                 "Rule: select by direction, position, tag or a mesh expression."))
        self.scope.index_changed.connect(self._scope_changed)
        layout.addWidget(self.scope)
        self.form = SettingsForm(selection, _selection_fields(study, faces_only))
        rule_box = self.form.widgets["selector_type"]
        if rule_box.findData("Picked") >= 0:
            with QtCore.QSignalBlocker(rule_box):
                rule_box.removeItem(rule_box.findData("Picked"))
        self.form.changed.connect(self._changed)
        layout.addWidget(self.form)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        self.pick_row = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self.pick_row)
        row.setContentsMargins(0, 0, 0, 0)
        self.pick_button = QtWidgets.QPushButton()
        self.pick_button.clicked.connect(self._pick_clicked)
        self.clear_button = QtWidgets.QPushButton(tr("Clear"))
        self.clear_button.clicked.connect(self.clear)
        row.addWidget(self.pick_button, 1)
        row.addWidget(self.clear_button)
        layout.addWidget(self.pick_row)
        # The selection count below the buttons: its text changes as the
        # selection resolves and must not move the buttons.
        layout.addWidget(self.status)
        sets = QtWidgets.QPushButton(tr("Named selections"))
        menu = QtWidgets.QMenu(sets)
        sets.setMenu(menu)
        menu.aboutToShow.connect(lambda: self._selection_set_menu(menu))
        layout.addWidget(sets)
        workbench.selection_resolved.connect(self._resolved)
        self.set_picking(False)
        self.refresh()

    def _selection_set_menu(self, menu) -> None:
        menu.clear()
        save = menu.addAction(tr("Save current selection…"))
        save.triggered.connect(self._save_selection_set)
        for name, selection in self.workbench.study.selection_sets.items():
            if self.faces_only and (selection.is_condition() or selection.get_property("entity_type") != "Face"):
                continue
            action = menu.addAction(tr("Use {name}", name=tr_name(name)))
            action.triggered.connect(lambda _checked=False, scope=selection: self._apply_selection_set(scope))

    def _save_selection_set(self) -> None:
        name, ok = QtWidgets.QInputDialog.getText(self, tr("Name the selection"), tr("Name"))
        name = name.strip()
        if not ok or not name:
            return
        study = self.workbench.study
        name = study.unique_name(name, study.selection_sets)
        study.selection_sets[name] = self.selection.copy()
        self.workbench.mark_dirty("selection_sets")

    def _apply_selection_set(self, scope) -> None:
        self.workbench.cancel_pick()
        for item, value in scope.execution_properties().items():
            if self.selection.has_property(item):
                self.selection.set_property(item, value)
        for control in self.workbench.study.mesh_controls:
            if control.selection is self.selection:
                control.part = str(self.selection.get_property("part") or "")
        self.form.refresh_values()
        self.form.refresh_visibility()
        self.refresh()
        self.workbench.mark_dirty("selection")
        self.workbench.show_selection(self.selection)

    # -- state ---------------------------------------------------------------------
    def is_pick_mode(self) -> bool:
        return str(self.selection.get_property("selector_type")) == "Picked"

    def _entity(self) -> str:
        return str(self.selection.get_property("entity_type") or "Face").lower()

    def _set_status(self, text: str, tone: str = "") -> None:
        """Show ``text``; ``tone`` is good, warning, bad or empty."""
        self.status.setText(text)
        set_look(self.status, tone=tone, strong=tone in ("good", "warning"))

    # -- user actions ----------------------------------------------------------------
    def _scope_changed(self, index: int) -> None:
        target = "Picked" if index == 0 else self._last_rule
        if str(self.selection.get_property("selector_type")) == target:
            return
        self.workbench.cancel_pick()
        self._replaced_picks = 0
        if index == 1 and self.selection.picked_indices():
            # Start the rule from the picked faces when one direction selects
            # exactly them; otherwise say that the rule replaces the pick.
            direction = self.workbench.rule_from_picked(self.selection)
            if direction is not None:
                target = "Direction"
                self.selection.set_property("direction", direction)
            else:
                self._replaced_picks = len(self.selection.picked_indices())
        self.selection.set_property("selector_type", target)
        self.form.refresh_values()
        self.form.refresh_visibility()
        self._changed("selector_type", target)

    def _pick_clicked(self) -> None:
        if self._picking:
            self.workbench.finish_pick()
        else:
            self.workbench.start_pick(self)

    def _changed(self, name: str, value) -> None:
        if name == "selector_type" and str(value) in _RULES:
            self._last_rule = str(value)
        if name in {"part", "entity_type"}:
            self.workbench.cancel_pick()
            if self.selection.picked_indices():
                # Indices of another part or entity type would select the wrong entities.
                self.selection.set_picked_entities([])
        self.refresh()
        self.workbench.mark_dirty("selection")
        if not self._picking:
            self.workbench.show_selection(self.selection, focus_part=name == "part")

    def allow_entities(self, entities: Sequence[str]) -> None:
        """Offer only the *entities* that the condition can act on."""
        box = self.form.widgets["entity_type"]
        for index in range(box.count()):
            box.model().item(index).setEnabled(box.itemData(index) in entities)
        if self._entity().title() not in entities:
            self.workbench.cancel_pick()
            self.selection.set_picked_entities([])
            self.selection.set_property("entity_type", entities[0])
            self.form.refresh_values()
            self.refresh()

    def select_part(self, name: str) -> None:
        if self.selection.get_property("part") != name:
            self.selection.set_property("part", name)
            self.form.refresh_values()
            self._changed("part", name)
        else:
            self.workbench.show_selection(self.selection)

    def clear(self) -> None:
        self.workbench.cancel_pick()
        self.selection.set_picked_entities([])
        self.refresh()
        self.workbench.mark_dirty("selection")
        self.workbench.show_selection(self.selection)

    # -- called by the workbench -------------------------------------------------
    def set_picked(self, indices, *, part_name: str | None = None) -> None:
        if part_name is not None and part_name != self.selection.get_property("part"):
            self.selection.set_property("part", part_name)
            self.form.refresh_values()
        self.selection.set_picked_entities(sorted(set(int(i) for i in indices)))
        self.refresh()
        self.workbench.mark_dirty("selection")

    def set_picking(self, active: bool) -> None:
        self._picking = bool(active)
        # While picking, the bar above the 3D view holds Done and Cancel.
        self.pick_button.setVisible(not active)
        if not active:
            self.pick_button.setText(tr("Select in viewer"))
            self.refresh()

    def show_live_count(self, indices) -> None:
        count = len(indices)
        self._set_status(
            tr("{entities} selected. Click selects, Ctrl+click adds or removes, Shift+click removes.",
               entities=entity_count(count, self._entity())),
            "good" if count else "warning",
        )

    def _resolved(self, selection, count: int, noun: str, problem: str) -> None:
        if selection is not self.selection or self.is_pick_mode():
            return
        noun = noun or self._entity()
        try:
            if problem:
                self._set_status(tr_message(problem), "bad")
            elif self.selection.is_condition():
                self._set_status(tr("Acts on the mesh nodes where {get_property}.",
                                    get_property=self.selection.get_property('condition')))
            elif count == 0:
                self._set_status(tr("The rule matches no {entity}.", entity=entity_name(noun)), "bad")
            elif self._replaced_picks:
                self._set_status(
                    tr("Rule matches {entities}. It replaces the {picked} picked before. Switch to Picked "
                       "to get them back.", entities=entity_count(count, noun),
                       picked=entity_count(self._replaced_picks, self._entity())), "warning")
            else:
                self._set_status(tr("Rule matches {entities}.", entities=entity_count(count, noun)), "good")
        except RuntimeError:
            pass  # the page was closed while the selection was resolved

    def refresh(self) -> None:
        picked = self.is_pick_mode()
        self.scope.set_index(0 if picked else 1)
        self.pick_row.setVisible(picked)
        if self._picking:
            return
        if picked:
            count = len(self.selection.picked_indices())
            entity = self._entity()
            if count:
                self._set_status(tr("{entities} selected.", entities=entity_count(count, entity)), "good")
            else:
                self._set_status(tr("No {entity} selected yet. Click Select in viewer.",
                                    entity=entity_name(entity)), "warning")
        elif self.selection.is_condition():
            self._set_status(tr("Acts on the mesh nodes where {get_property}.",
                                get_property=self.selection.get_property('condition')))
        else:
            self._set_status("")


class SelectionSetPage(Page):
    def __init__(self, workbench, name: str) -> None:
        super().__init__(workbench, tr_name(name))
        self.selection_editor = SelectionEditor(
            workbench, workbench.study.selection_sets[name], title=tr("Geometry"),
        )
        if len(self.study.parts) > 1:
            choose_part = QtWidgets.QPushButton(tr("Choose part in viewer"))
            choose_part.clicked.connect(lambda: workbench.pick_selection_part(self.selection_editor))
            self.body.addWidget(choose_part)
        self.body.addWidget(self.selection_editor)
        actions = QtWidgets.QHBoxLayout()
        for label, callback in (
            (tr("Rename…"), workbench.rename_selection_set),
            (tr("Delete"), workbench.remove_selection_set),
        ):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(lambda _checked=False, action=callback: action(name))
            actions.addWidget(button)
        self.body.addLayout(actions)

    def shown(self) -> None:
        self.workbench.show_selection(self.selection_editor.selection)
