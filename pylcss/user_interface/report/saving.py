# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The steps that every report button shares: ask for the file and write it."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6 import QtWidgets

from pylcss.translation import tr
from pylcss.user_interface.common.file_saving import save_file, with_ending

from .content import Report
from .pdf import write_report

__all__ = ["ask_pdf_path", "save_pdf"]


def ask_pdf_path(parent: QtWidgets.QWidget, name: str) -> Path | None:
    """Ask where to save a PDF file that is named after *name*; None if the user cancels."""
    stem = "".join(sign if sign.isalnum() or sign in "-_" else "_" for sign in name).strip("_") or "report"
    chosen, _filter = QtWidgets.QFileDialog.getSaveFileName(
        parent, tr("Export report (PDF)"), f"{stem}.pdf", tr("PDF file (*.pdf)"))
    return with_ending(chosen, ".pdf") if chosen else None


def save_pdf(parent: QtWidgets.QWidget, path: Path, report: Report | Callable[[Path], object]) -> bool:
    """Write *report* to *path*, or call it with the path. Returns False if it fails."""
    return save_file(parent, path, (lambda path: write_report(path, report)) if isinstance(report, Report) else report)
