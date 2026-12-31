# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The kinds of studies, named without loading the CAE libraries."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6 import QtWidgets

from pylcss.translation import tr, tr_c
from pylcss.user_interface.shell.command_palette import add_heading

__all__ = ["STUDY_GROUPS", "STUDY_NAMES", "StudyKind", "add_study_kinds"]


@dataclass(frozen=True)
class StudyKind:
    """``name`` stands alone, ``short`` below the title of its group."""

    key: str
    name: str
    short: str
    tip: str


STUDY_GROUPS = (
    (tr("Analysis"), (
        StudyKind("fea", tr("FEA"), tr("FEA"),
                  tr("Stresses, displacements and safety factor, or natural frequencies.")),
        StudyKind("crash", tr("Crash"), tr("Crash"),
                  tr("A part hits a rigid wall, or an impactor hits a fixed part.")),
        StudyKind("cfd", tr("CFD"), tr("CFD"),
                  tr("Flow through or around a part: pressure loss, drag, lift and heat transfer.")),
    )),
    (tr("Optimization"), (
        StudyKind("topopt", tr("Topology optimization"), tr_c("optimization", "Topology"),
                  tr("The stiffest material layout in a design space for a given volume.")),
        StudyKind("generative", tr("Generative design"), tr("Generative design"),
                  tr("Several designs of one part, for different materials and ways to make it.")),
        StudyKind("shape_opt", tr("Shape optimization"), tr_c("optimization", "Shape"),
                  tr("A part reshaped to lower its stress or mass.")),
        StudyKind("size_opt", tr("Size optimization"), tr_c("optimization", "Size"),
                  tr("The best thicknesses, cross sections or dimensions of a part.")),
        StudyKind("lattice", tr("Lattice infill"), tr_c("optimization", "Lattice"),
                  tr("A body filled with lattice cells for 3D printing.")),
    )),
)
STUDY_NAMES = {kind.key: kind.name for _title, kinds in STUDY_GROUPS for kind in kinds}


def add_study_kinds(menu: QtWidgets.QMenu, choose: Callable[[str], object]) -> None:
    """Offer every kind of study in *menu*, below the title of its group."""
    menu.setToolTipsVisible(True)
    for title, kinds in STUDY_GROUPS:
        add_heading(menu, title)
        for kind in kinds:
            menu.addAction(kind.short, lambda key=kind.key: choose(key)).setToolTip(kind.tip)
