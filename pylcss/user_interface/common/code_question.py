# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The question asked before a file from another computer may run its Python code."""

from __future__ import annotations

from collections.abc import Iterable

from PySide6 import QtWidgets

from pylcss.translation import tr, tr_message

__all__ = ["ask_to_run_code", "bullets"]


def bullets(lines: Iterable[str]) -> str:
    return "\n".join(f"\u2022 {tr_message(line)}" for line in lines)


def ask_to_run_code(
    parent: QtWidgets.QWidget,
    kind: str,
    name: str,
    code: Iterable[str],
    *,
    without: str,
    cancel: bool = True,
) -> bool | None:
    """Ask before opening ``name``, a ``kind`` such as "project", that contains code.

    ``code`` lists where the code is and ``without`` says what is possible without
    running it. Returns ``True`` to allow the code, ``False`` to only look, else
    ``None``.
    """
    box = QtWidgets.QMessageBox(
        QtWidgets.QMessageBox.Icon.Warning,
        tr("Run code from this project?") if kind == "project" else tr("Run code from this file?"),
        tr("{name} was not saved on this computer. It contains Python code, which has the "
           "same access to this computer as you:", name=name) + "\n\n" + bullets(code),
        parent=parent,
    )
    box.setInformativeText(tr("Allow it only if you trust its author.") + f" {without}")
    roles = QtWidgets.QMessageBox.ButtonRole
    box.addButton(tr("Open and run"), roles.AcceptRole)
    look = box.addButton(tr("Open without running"), roles.ActionRole)
    box.setDefaultButton(look)
    box.setEscapeButton(
        box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel) if cancel else look
    )
    box.exec()
    role = box.buttonRole(box.clickedButton())
    return {roles.AcceptRole: True, roles.ActionRole: False}.get(role)
