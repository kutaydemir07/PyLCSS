# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The settings of the whole model: its name, its systems and what needs fixing."""

from __future__ import annotations

from html import escape

from PySide6 import QtCore, QtWidgets

from pylcss.mdao.system_modeling.findings import Finding, ValidationReport
from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.ui_kit import (
    CollapsibleSection,
    FlowLayout,
    FormRows,
    Notice,
    SettingsColumn,
    field_hint,
)

from .design_panel import DesignPanel
from .system_manager import SystemManager

__all__ = ["ModelSettings", "finding_text"]


def finding_text(finding: Finding) -> str:
    """A point of the checks in the chosen language, behind the name of its system."""
    text = str(tr_message(finding.text))
    return f"{finding.system}: {text}" if finding.system else text


class ModelSettings(SettingsColumn):
    """Shown while no block is selected."""

    connections_requested = QtCore.Signal()
    block_requested = QtCore.Signal(str, str)  # the system, or "" for the only one, and the id

    def __init__(self, manager: SystemManager) -> None:
        super().__init__(tr("Model"))
        form = FormRows()
        form.addRow(tr("Name"), manager.product_name)
        self.body.addLayout(form)

        systems = self.add_section(tr("Systems"))
        systems.body_layout.addWidget(manager.systems_list)
        buttons = FlowLayout(6)
        for button in (manager.btn_add_system, manager.btn_rename_system, manager.btn_remove_system):
            buttons.addWidget(button)
        systems.body_layout.addLayout(buttons)
        self._for_a_system = (manager.systems_list, manager.btn_rename_system, manager.btn_remove_system)
        self.btn_connections = QtWidgets.QPushButton(tr("How they connect\u2026"))
        self.btn_connections.setToolTip(tr("Which system provides a variable and which ones use it"))
        self.btn_connections.clicked.connect(self.connections_requested)
        systems.body_layout.addWidget(self.btn_connections)
        self._sharing = field_hint(tr("Variables with the same name are connected."))
        systems.body_layout.addWidget(self._sharing)
        self._manager = manager
        manager.systems_changed.connect(self._show_system_tools)
        self._show_system_tools()

        self.checks = self.add_section(tr("Checks"))
        self.problems = Notice()
        self.problems.linkActivated.connect(lambda place: self.block_requested.emit(*place.split("/", 1)[::-1]))
        self.checks.body_layout.addWidget(self.problems)
        self.summary = field_hint("")
        self.checks.body_layout.addWidget(self.summary)
        self.notes_section = self.add_section(tr("Notes"), expanded=False)
        self.notes = field_hint("")
        self.notes.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.notes_section.body_layout.addWidget(self.notes)

        self.single_design = self.add_section(tr("Single design"))
        self.design = DesignPanel()
        self.design.changed.connect(lambda: self.single_design.setVisible(self.design.has_model()))
        self.single_design.hide()
        self.single_design.body_layout.addWidget(self.design)

    def _show_system_tools(self) -> None:
        count = len(self._manager.systems)
        for widget in self._for_a_system:
            widget.setVisible(count > 0)
        self.btn_connections.setVisible(count > 1)
        self._sharing.setVisible(count > 1)

    def reveal(self, *sections: CollapsibleSection) -> None:
        """Open some sections and scroll to the first."""
        for section in sections:
            section.set_expanded(True)
        QtCore.QTimer.singleShot(0, self, lambda: self.ensureWidgetVisible(sections[0]))

    def show_report(self, report: ValidationReport | None) -> None:
        """List what stops an analysis first, then what looks like a mistake."""
        items = [] if report is None else [*report.errors, *report.warnings]
        self.problems.setVisible(bool(items))
        self.problems.setText("<br><br>".join(map(_with_link, items)))
        self.summary.setText(tr("No blocks yet.") if report is None else tr("No problems found."))
        self.summary.setVisible(not items)
        notes = report.notes if report is not None and not report.errors else ()
        self.notes.setText("\n\n".join(map(finding_text, notes)))
        self.notes_section.setVisible(bool(notes))


def _with_link(finding: Finding) -> str:
    """The point as rich text, with a link to its block."""
    text = escape(finding_text(finding))
    if not finding.block:
        return text
    return f'{text} <a href="{finding.block}/{escape(finding.system)}">{tr("Show")}</a>'
