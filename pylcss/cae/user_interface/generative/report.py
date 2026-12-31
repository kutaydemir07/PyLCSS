# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The designs of a generative study in the PDF report."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from PySide6 import QtCore, QtGui

from pylcss.cae.user_interface.cad.result_presentation import metric_value
from pylcss.translation import tr, tr_message
from pylcss.user_interface.report import Card, Facts, Figure, Section, Table, typeset

from .pictures import DesignPainter
from .scene import SHAPE, design_actor
from .values import (
    BY_KEY, STATE_NAMES, cost_rows, design_name, known_quantities, material_name, method_text, target_text, value_rows_of,
)

_COLUMNS, _GAP, _TITLE = 4, 24, 44  # of the picture with all designs, in pixels
_TABLE_KEYS = ("mass_g", "safety_factor", "stress_mpa", "displacement_mm", "cost")


def design_cards(row: Mapping[str, Any]) -> list[Card]:
    """The main values of the reported design with their limits."""
    limits = row["requirements"]
    notes = {
        "mass_g": tr("{value} of the design space", value=BY_KEY["share_of_space"].text(row)),
        "safety_factor": tr("Required {value}", value=f"{limits['safety_factor']:g}") if limits["safety_factor"] else "",
        "displacement_mm": tr("Allowed {value}", value=metric_value(limits["displacement_mm"], "mm"))
        if limits["displacement_mm"] else "",
        "stress_mpa": tr("Von Mises stress used for the yield check"),
    }
    shown = [BY_KEY[key] for key in ("mass_g", "safety_factor", "stress_mpa", "displacement_mm")]
    return [Card(quantity.name, typeset(quantity.text(row)), notes[quantity.key]) for quantity in shown if quantity.text(row)]


def design_facts(row: Mapping[str, Any]) -> list[Facts]:
    """What the reported design is, with all of its values."""
    rows = [(tr("State"), STATE_NAMES[row["state"]]), (tr("Material"), material_name(row["material"])),
            (tr("Manufacturing"), method_text(row["method"], row["directions"]))]
    if row["target"] is not None:
        rows.append((tr("Allowed mass"), target_text(row["target"], row["target_unit"])))
    rows += [(name, typeset(text)) for name, text, _meaning in value_rows_of(row)]
    rows += [(tr("Reason"), tr_message(reason)) for reason in row.get("reasons", ())]
    blocks = [Facts(design_name(row["name"]), rows)]
    if cost_rows(row):
        blocks.append(Facts(tr("Cost per part"), cost_rows(row)))
    if len(row.get("case_values", ())) > 1:
        blocks.append(Facts(tr("Load cases"), [
            (case["name"], " · ".join(f"{BY_KEY[key].name} {BY_KEY[key].text(case)}"
                                      for key in ("stress_mpa", "peak_mpa", "displacement_mm", "safety_factor")
                                      if case.get(key) is not None)) for case in row["case_values"]]))
    return blocks


def designs_picture(results: Mapping[str, Any], bounds: Mapping[str, Any]) -> list[Figure]:
    """All designs from the same side in one picture. It has to be drawn on the thread of the window."""
    painter = DesignPainter()
    try:
        pictures = [(output["design"], painter.draw(design_actor(output, SHAPE, 0.0), bounds)) for output in results.values()]
    finally:
        painter.close()
    pictures = [(row, picture) for row, picture in pictures if picture is not None]
    if not pictures:
        return []
    columns = min(_COLUMNS, max(len(pictures), 2))
    lines = -(-len(pictures) // columns)
    width, height = pictures[0][1].width(), pictures[0][1].height()
    sheet = QtGui.QImage(columns * width + (columns - 1) * _GAP, lines * (height + _TITLE) + (lines - 1) * _GAP,
                         QtGui.QImage.Format.Format_RGB32)
    sheet.fill(QtCore.Qt.GlobalColor.white)
    brush = QtGui.QPainter(sheet)
    font = brush.font()
    font.setPixelSize(26)
    brush.setFont(font)
    brush.setPen(QtGui.QColor("#1f2328"))
    for number, (row, picture) in enumerate(pictures):
        line, column = divmod(number, columns)
        place = QtCore.QRect(column * (width + _GAP), line * (height + _TITLE + _GAP), width, height)
        picture.setDevicePixelRatio(1.0)
        brush.drawImage(place.topLeft(), picture)
        brush.drawText(place.x(), place.bottom() + 1, width, _TITLE, QtCore.Qt.AlignmentFlag.AlignCenter,
                       f"{design_name(row['name'])}, {BY_KEY['mass_g'].text(row)}")
    brush.end()
    data = QtCore.QBuffer()
    data.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
    sheet.save(data, "PNG")
    return [Figure(tr("All designs"), bytes(data.data()), tr("The same view and the same scale for every design"))]


def designs_section(study_result: Any, reported: str, pictures: list[Figure]) -> list[Section]:
    """All designs of the study with their values, and why one of them is missing."""
    rows = [output["design"] for output in study_result.results.values()]
    quantities = [quantity for quantity in known_quantities(rows) if quantity.key in _TABLE_KEYS]
    several_targets = any(row["target"] is not None for row in rows)
    headers = [tr("Design"), tr("Material"), tr("Manufacturing"), *([tr("Allowed mass")] if several_targets else []),
               *(quantity.name for quantity in quantities), tr("State")]
    lines = [[
        design_name(row["name"]) + (" ★" if row["name"] == reported else ""), material_name(row["material"]),
        method_text(row["method"], row["directions"]),
        *([target_text(row["target"], row["target_unit"])] if several_targets else []),
        *(typeset(quantity.text(row)) or "—" for quantity in quantities), STATE_NAMES[row["state"]],
    ] for row in rows]
    blocks = [*pictures, Table(tr("Values of the designs"), headers, lines, note=tr("★ marks the design of this report."))]
    missing = study_result.primary.get("missing_designs") or ()
    if missing:
        blocks.append(Table(tr("Designs without a result"), [tr("Design"), tr("Material"), tr("Manufacturing"), tr("Reason")], [
            [design_name(row["name"]), material_name(row["material"]), method_text(row["method"], row["directions"]),
             tr_message(row["error"]) or STATE_NAMES[row["state"]]] for row in missing]))
    return [Section(tr("Designs"), blocks)]


__all__ = ["design_cards", "design_facts", "designs_picture", "designs_section"]
