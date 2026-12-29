# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""CAE studies: FEA, crash, topology optimization, shape and size optimization, lattice infill.

``model``     the study definition and its JSON project file
``runner``    the fixed pipeline of each study type
``runtime``   studies run from the functions of an MDAO model
"""

from __future__ import annotations

from pylcss.cae.design_studio._lazy_imports import load_attribute, public_names

__all__ = ["GeometryCache", "Study", "StudyError", "StudyResult", "run_study"]

_LAZY_EXPORTS = {
    "GeometryCache": ("pylcss.cae.studies.geometry_cache", "GeometryCache"),
    "Study": ("pylcss.cae.studies.model", "Study"),
    "StudyError": ("pylcss.cae.studies.settings", "StudyError"),
    "StudyResult": ("pylcss.cae.studies.study_result", "StudyResult"),
    "run_study": ("pylcss.cae.studies.runner", "run_study"),
}


def __getattr__(name: str) -> object:
    return load_attribute(name, _LAZY_EXPORTS, globals())


def __dir__() -> list[str]:
    return public_names(_LAZY_EXPORTS, globals())
