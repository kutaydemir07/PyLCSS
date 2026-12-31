# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Solver program paths of this installation, shared by every study."""

from __future__ import annotations

import os

from PySide6 import QtWidgets

from pylcss.translation import tr, tr_message

# Name in solver_paths.json and the program it locates.
SOLVER_PROGRAMS = (
    ("PYLCSS_CALCULIX_CCX", "CalculiX"),
    ("PYLCSS_OPENCOURANT_STARTER", tr("OpenCourant starter")),
    ("PYLCSS_OPENCOURANT_ENGINE", tr("OpenCourant engine")),
    ("PYLCSS_OPENFOAM", "OpenFOAM (blockMesh)"),
)
_PROGRAM_FILTER = tr("Programs (*.exe);;All files (*)") if os.name == "nt" else tr("All files (*)")


def _resolved_programs() -> dict[str, str | None]:
    from pylcss.cae.solver_backends.calculix import resolve_calculix_executable
    from pylcss.cae.solver_backends.openfoam.runtime import native_program
    from pylcss.cae.solver_backends.opencourant_runtime import resolve_opencourant_executables

    starter, engine = resolve_opencourant_executables(None, None)
    return {
        "PYLCSS_CALCULIX_CCX": resolve_calculix_executable(None),
        "PYLCSS_OPENCOURANT_STARTER": starter,
        "PYLCSS_OPENCOURANT_ENGINE": engine,
        "PYLCSS_OPENFOAM": native_program(),
    }


class SolverProgramsDialog(QtWidgets.QDialog):
    """Edit the external solver paths of this installation."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        from pylcss.cae.solver_backends.execution import configured_solver_path

        super().__init__(parent)
        self.setWindowTitle(tr("Solver programs"))
        self.setMinimumWidth(620)
        layout = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            tr("These programs serve every study on this computer. An empty field uses "
               "the environment variable of the same name, then the bundled solvers and PATH.")
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QtWidgets.QFormLayout()
        layout.addLayout(form)
        self.edits: dict[str, QtWidgets.QLineEdit] = {}
        self.found: dict[str, QtWidgets.QLabel] = {}
        for name, label in SOLVER_PROGRAMS:
            edit = QtWidgets.QLineEdit(configured_solver_path(name))
            edit.setPlaceholderText(tr("Automatic"))
            edit.setToolTip(tr("Stored as {name}.", name=name))
            browse = QtWidgets.QPushButton(tr("Browse…"))
            browse.clicked.connect(lambda _checked=False, e=edit, t=label: self._browse(e, t))
            row = QtWidgets.QHBoxLayout()
            row.addWidget(edit, 1)
            row.addWidget(browse)
            form.addRow(label, row)
            found = QtWidgets.QLabel()
            found.setWordWrap(True)
            found.setProperty("hint", True)
            form.addRow("", found)
            self.edits[name] = edit
            self.found[name] = found
        self._show_found()
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse(self, edit: QtWidgets.QLineEdit, title: str) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, tr("{title} Program", title=title), edit.text(), _PROGRAM_FILTER)
        if path:
            edit.setText(path)

    def _show_found(self) -> None:
        resolved = _resolved_programs()
        for name, label in self.found.items():
            path = resolved.get(name)
            label.setText(tr("In use: {path}", path=path) if path else tr("Not found."))

    def _save(self) -> None:
        from pylcss.cae.solver_backends.execution import save_solver_paths

        try:
            save_solver_paths({name: edit.text() for name, edit in self.edits.items()})
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, tr("Solver programs"), tr("The paths could not be saved:\n{exc}",
                exc=tr_message(exc)))
            return
        self.accept()
