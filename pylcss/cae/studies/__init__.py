# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Mode-based CAE studies: FEA, crash, topology optimization, lattice infill.

``model``     the study definition and its JSON project file
``runner``    the fixed pipeline of each study type
``runtime``   headless evaluation for system-modeling function blocks
"""

from __future__ import annotations

from pylcss.cae.design_studio._lazy_imports import load_attribute, public_names

__all__ = ["GeometryCache", "Study", "StudyError", "StudyResult", "run_study"]

_LAZY_EXPORTS = {
    "GeometryCache": ("pylcss.cae.studies.runner", "GeometryCache"),
    "Study": ("pylcss.cae.studies.model", "Study"),
    "StudyError": ("pylcss.cae.studies.settings", "StudyError"),
    "StudyResult": ("pylcss.cae.studies.runner", "StudyResult"),
    "run_study": ("pylcss.cae.studies.runner", "run_study"),
}


def __getattr__(name: str) -> object:
    return load_attribute(name, _LAZY_EXPORTS, globals())


def __dir__() -> list[str]:
    return public_names(_LAZY_EXPORTS, globals())
