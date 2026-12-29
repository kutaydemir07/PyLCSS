# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""PDF reports with one layout for all parts of PyLCSS.

A page of the program describes its report with the classes of ``content``, and
``write_report`` puts it on A4 pages. The charts of ``charts`` belong to it, and the
buttons use ``ask_pdf_path`` and ``save_pdf``.
"""

from .content import (
    Card,
    ColorScale,
    Facts,
    Figure,
    Html,
    Legend,
    Painting,
    Report,
    Section,
    Table,
    printed_number,
    typeset,
)
from .pdf import write_report
from .saving import ask_pdf_path, save_pdf

__all__ = [
    "Card",
    "ColorScale",
    "Facts",
    "Figure",
    "Html",
    "Legend",
    "Painting",
    "Report",
    "Section",
    "Table",
    "ask_pdf_path",
    "printed_number",
    "save_pdf",
    "typeset",
    "write_report",
]
