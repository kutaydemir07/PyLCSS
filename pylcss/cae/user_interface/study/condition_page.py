# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""A support, a load or the impact, with its selection."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.acting_conditions import acts, entities_for
from pylcss.cae.studies.conditions import LoadSettings
from pylcss.cae.studies.coordinate_systems import takes_axes
from pylcss.cae.studies.crash_impact import ImpactSettings
from pylcss.translation import tr, tr_name
from pylcss.user_interface.common.ui_kit import field_hint

from . import layouts
from .forms import Field
from .page_base import Page
from .selection_editor import SelectionEditor


class ConditionPage(Page):
    def __init__(self, workbench, condition) -> None:
        self.condition = condition
        self._is_impact = isinstance(condition, ImpactSettings)
        self._is_load = isinstance(condition, LoadSettings)
        study = workbench.study
        if self._is_impact:
            title, sections = tr("Impact"), layouts.impact_layout()
        elif self._is_load:
            title, sections = tr("Load"), layouts.load_layout(study)
        else:
            title, sections = tr("Support"), layouts.support_layout(study)
        super().__init__(workbench, title)
        self._type_name = condition.type_name()
        if not self._is_impact:
            self.name_edit(tr_name(condition.name()), self._rename)
        self._no_effect = field_hint(tr("Has no effect in this analysis."))
        self._no_effect.setObjectName("EntryNotice")
        self.body.addWidget(self._no_effect)
        self.settings_form = self.form(condition, sections)
        self.settings_form.changed.connect(self._settings_changed)
        self._part_form = self._add_part_form() if self._is_load and len(study.parts) > 1 else None
        self.selection_editor = SelectionEditor(
            workbench, condition.selection,
            title=tr("Impact face") if self._is_impact else tr("Applies to"),
            optional_text=tr("Without a face, the pole hits the middle of the part.") if self._is_impact else None,
        )
        self.body.addWidget(self.selection_editor)
        if len(study.parts) > 1 and study.uses_calculix:
            self._add_button(tr("Show assembly, supports and loads"),
                             lambda: workbench.show_all_parts(include_conditions=True))
        self._update_selection_visibility()
        if not self._is_impact:
            self._add_button(tr("Remove load") if self._is_load else tr("Remove support"),
                             lambda: workbench.remove_item(condition))

    def _add_part_form(self):
        """The part of a load that needs no faces, such as gravity."""
        names = [part.name for part in self.study.parts]
        form = self.form(self.condition.selection, [Field("part", tr("Part"), items=["", *names], labels={"": tr("All parts"), **{name: tr_name(name) for name in names}})])
        form.changed.connect(lambda *_change: self.workbench.mark_dirty("selection"))
        return form

    def _add_button(self, text: str, action) -> None:
        button = QtWidgets.QPushButton(text)
        button.clicked.connect(lambda _checked=False: action())
        self.body.addWidget(button)

    def _rename(self, edit: QtWidgets.QLineEdit) -> None:
        self.workbench.rename_condition(self.condition, edit.text())
        edit.setText(tr_name(self.condition.name()))

    def _settings_changed(self, name, _value) -> None:
        if name == "load_type" and self._part_form is not None and not self.condition.needs_selection() \
                and not self.condition.selection.picked_indices():
            self.condition.selection.set_property("part", "")  # nobody chose the part of the new load
            self._part_form.refresh_values()
        if name in {"support_type", "load_type", "force_definition", "force_direction"} \
                and self.condition.get_property("csys_name") and not takes_axes(self.study, self.condition):
            self.condition.set_property("csys_name", "")
            self.settings_form.refresh_values()
            self.settings_form.refresh_visibility()
        self._update_selection_visibility()
        self.workbench.mark_dirty("condition")
        if name in {"support_type", "load_type"}:
            old, self._type_name = self._type_name, self.condition.type_name()
            # "Force 2" becomes "Pressure" when its type changes; a name the
            # user typed is kept.
            if old and old != self._type_name and self.condition.has_default_name(old):
                QtCore.QTimer.singleShot(0, lambda: self.workbench.rename_condition(
                    self.condition, self.condition.default_name()))

    def _update_selection_visibility(self) -> None:
        condition = self.condition
        needs = condition.takes_selection() if self._is_impact else condition.needs_selection()
        if not needs:
            self.workbench.cancel_pick()
        self.selection_editor.setVisible(needs)
        self._no_effect.setVisible(not self._is_impact and not acts(self.study, condition))
        if self._part_form is not None:
            self._part_form.setVisible(condition.can_act_on_one_part())
        if needs:
            self.selection_editor.allow_entities(("Face",) if self._is_impact else entities_for(self.study, condition))

    def shown(self) -> None:
        if self.selection_editor.isVisible():
            self.workbench.show_selection(self.condition.selection)
