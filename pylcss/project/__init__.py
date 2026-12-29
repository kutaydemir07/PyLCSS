# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""One PyLCSS project: the CAE studies, the MDAO model, and all their results.

A project is a folder with one ``<name>.pylcss`` file, which is the file users open::

    Bracket/
        Bracket.pylcss          what the project contains
        studies/plate.study     one file per CAE study, results included
        studies/files/          the CAD and mesh files of the studies
        mdao/                   systems, settings, results, trained surrogates

All paths inside are relative, so the folder can be moved or sent as a whole. This
package needs neither Qt nor the CAE and MDAO libraries: a project keeps the parts
that are not open, or not installed, exactly as they are.
"""

from .layout import (
    OPEN_FILTER,
    PROJECT_FILTER,
    PROJECT_SUFFIX,
    Manifest,
    ProjectError,
    ProjectSource,
    StudyEntry,
    is_project_file,
    project_file_for,
    read_source,
    sanitize_project_name,
)
from .writer import ProjectWriter

__all__ = [
    "OPEN_FILTER",
    "PROJECT_FILTER",
    "PROJECT_SUFFIX",
    "Manifest",
    "ProjectError",
    "ProjectSource",
    "ProjectWriter",
    "StudyEntry",
    "is_project_file",
    "project_file_for",
    "read_source",
    "sanitize_project_name",
]
