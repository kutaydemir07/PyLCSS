# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The window that edits a function: its code, its inputs and outputs, and a CAE study."""

from __future__ import annotations

from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.mdao.system_modeling.function_code import rename_in_code, syntax_problem, unassigned_outputs
from pylcss.mdao.system_modeling.study_call import find_study_call
from pylcss.translation import tr, tr_name
from pylcss.user_interface.common.code_editor import CodeEditor, FindBar
from pylcss.user_interface.common.ui_kit import PageTabs, field_hint

from .port_list import PortList
from .ports import one_step, set_ports
from .study_page import StudyPage

__all__ = ["FunctionEditor"]

_CHECK_PAUSE = 400  # ms after the last key


class FunctionEditor(QtWidgets.QDialog):
    """Edits one function; OK applies everything as one step to undo."""

    def __init__(self, node: Any, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.node = node
        self.setWindowTitle(tr("Function {name}", name=tr_name(node.name())))
        self.resize(1040, 660)

        self.editor = CodeEditor()
        self.editor.setAccessibleName(tr("Code"))
        self.editor.setPlainText(str(node.get_property("code_content")).rstrip("\n"))
        self.editor.moveCursor(QtGui.QTextCursor.End)
        self.inputs = PortList(tr("Inputs"), "in", node.input_ports(), self._names)
        self.outputs = PortList(tr("Outputs"), "out", node.output_ports(), self._names)
        self.study = StudyPage(self._studies_of_project(), self._units())
        self.study.code_ready.connect(self._write_study_call)

        ports = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(ports)
        column.setContentsMargins(8, 10, 8, 8)
        column.setSpacing(12)
        column.addWidget(self.inputs)
        column.addWidget(self.outputs)
        column.addWidget(field_hint(tr("The code reads the inputs and assigns the outputs by name. "
                                       "np (NumPy), math and cad (CAE studies) are imported.")))
        column.addStretch()
        self.pages = PageTabs()
        self.pages.addTab(ports, tr("Inputs and outputs"))
        self.pages.addTab(self.study, tr("CAE study"))
        self.pages.setMinimumWidth(330)

        self._state = field_hint("")
        self._state.setObjectName("EntryNotice")
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        QtGui.QShortcut(QtGui.QKeySequence("Ctrl+Return"), self, self.accept)
        bottom = QtWidgets.QHBoxLayout()
        bottom.addWidget(self._state, 1)
        bottom.addWidget(buttons)
        left = QtWidgets.QWidget()
        code = QtWidgets.QVBoxLayout(left)
        code.setContentsMargins(0, 0, 0, 0)
        code.addWidget(self.editor, 1)
        code.addWidget(FindBar(self.editor))
        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(self.pages)
        splitter.setStretchFactor(0, 1)
        splitter.setSizes([700, 340])
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(splitter, 1)
        layout.addLayout(bottom)

        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(_CHECK_PAUSE)
        self._timer.timeout.connect(self._check)
        self.editor.textChanged.connect(self._timer.start)
        for ports in (self.inputs, self.outputs):
            ports.renamed.connect(self._rename)
            ports.changed.connect(self._show_ports)
        self._show_ports()
        self.study.read(self.code())
        if self.study.is_used():
            self.pages.setCurrentWidget(self.study)
        self._before = self._draft()
        self.editor.setFocus()

    # -- what is edited ----------------------------------------------------------
    def code(self) -> str:
        text = self.editor.toPlainText().rstrip()
        return f"{text}\n" if text else ""

    def _names(self) -> list[str]:
        return [*self.inputs.names(), *self.outputs.names()]

    def _draft(self) -> tuple[Any, ...]:
        return self.code(), self.inputs.ports(), self.outputs.ports()

    def _units(self) -> dict[str, str]:
        """The units of the variables at the wires."""
        return {
            port.name(): str(other.node().get_property("unit"))
            for port in (*self.node.input_ports(), *self.node.output_ports())
            for other in port.connected_ports() if other.node().variable_name()
        }

    def _studies_of_project(self) -> list[tuple[str, str]]:
        window = self.parentWidget().window() if self.parentWidget() is not None else None
        project = getattr(window, "project", None)
        return list(project.studies()) if project is not None else []

    # -- changes -----------------------------------------------------------------
    def _rename(self, old: str, new: str) -> None:
        self._write(rename_in_code(self.editor.toPlainText(), old, new))

    def _write_study_call(self, call: str) -> None:
        """Put the lines that run the study in place of the present ones, or at the end."""
        lines = self.editor.toPlainText().rstrip().splitlines()
        found = find_study_call("\n".join(lines))
        first, end = found[1:] if found else (len(lines), len(lines))
        self._write("\n".join([*lines[:first], *call.splitlines(), *lines[end:]]))
        self._check()

    def _write(self, code: str | None) -> None:
        """Replace the code as one step to undo in the editor."""
        if code is not None and code != self.editor.toPlainText():
            place = self.editor.textCursor().position()
            cursor = self.editor.textCursor()
            cursor.select(QtGui.QTextCursor.Document)
            cursor.insertText(code)
            cursor.setPosition(min(place, len(code)))
            self.editor.setTextCursor(cursor)

    def _show_ports(self) -> None:
        inputs, outputs = self.inputs.names(), self.outputs.names()
        self.editor.update_variables([*inputs, *outputs])
        self.editor.setPlaceholderText(f"{outputs[0]} = 2 * {inputs[0]}" if inputs and outputs else "")
        self.study.set_ports(inputs, outputs)
        self._check()

    def _check(self) -> None:
        """Say what is still wrong, while the code is written."""
        self._timer.stop()
        code = self.code()
        self.study.read(code)
        problem = syntax_problem(code)
        if problem:
            self._state.setText(tr("Line {line}: {problem}", line=problem[0], problem=problem[1]))
            return
        missing = unassigned_outputs(code, self.inputs.names(), self.outputs.names())
        self._state.setText(tr("No value yet for {names}", names=", ".join(missing)) if missing else "")

    # -- end ---------------------------------------------------------------------
    def accept(self) -> None:
        if self._draft() != self._before:
            with one_step(self.node.graph, tr("Edit {name}", name=tr_name(self.node.name()))):
                set_ports(self.node, self.inputs.ports(), self.outputs.ports())
                self.node.set_property("code_content", self.code())
        super().accept()

    def reject(self) -> None:
        """Close without the changes, but not by accident."""
        if self._draft() != self._before:
            box = QtWidgets.QMessageBox
            if box.question(self, self.windowTitle(), tr("Discard the changes?"), box.Discard | box.Cancel,
                            box.Cancel) != box.Discard:
                return
        super().reject()
