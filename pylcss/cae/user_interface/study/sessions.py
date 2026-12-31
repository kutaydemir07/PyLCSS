# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The studies that are open in the CAE window, and reading them from files."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pylcss.cae.studies.geometry import resolve_data_path
from pylcss.cae.studies.mesh_convergence import FinerRun
from pylcss.cae.studies.model import Study, read_study_file
from pylcss.cae.studies.geometry_cache import GeometryCache
from pylcss.cae.studies.study_result import StudyResult
from pylcss.cae.studies.settings import StudyError
from pylcss.translation import tr, tr_message, tr_name

if TYPE_CHECKING:
    from pylcss.project import StudyEntry

logger = logging.getLogger(__name__)

__all__ = ["StudySession", "is_bundled", "make_paths_absolute", "read_session", "unapproved_scripts"]


@dataclass(frozen=True)
class _Revision:
    setup: str
    solution: int | None


@dataclass(eq=False)
class StudySession:
    """One open study of the project and what the workbench holds for it."""

    study: Study
    result: StudyResult | None = None
    active_case: str | None = None
    modified: bool = False
    entry: StudyEntry | None = None  # its place in the saved project
    source: Path | None = None  # the older file outside the project that it comes from
    has_unreadable_result: bool = False  # still in the project, until the study changes
    cache: GeometryCache = field(default_factory=GeometryCache)
    key: tuple | None = None
    finer_runs: list[FinerRun] = field(default_factory=list)  # of the last mesh convergence check
    suggested_size: float | None = None  # element size of a new study, until the user sets another
    verification_report: dict[str, Any] | None = None
    hidden_geometry_parts: set[str] = field(default_factory=set)
    shown_field: str = ""  # the result field that the user chose
    flow_view: dict[str, Any] = field(default_factory=dict)  # how the last flow was drawn
    undo_stack: list[_Revision] = field(default_factory=list)
    redo_stack: list[_Revision] = field(default_factory=list)
    revision: _Revision = field(init=False)
    saved_revision: _Revision | None = field(init=False)
    saved_result: StudyResult | None = field(init=False)
    solution_number: int = field(init=False, default=0)
    last_solution: StudyResult | None = field(init=False)
    last_case: str | None = field(init=False)

    def __post_init__(self):
        self.last_solution = self.result
        self.last_case = self.active_case
        self.revision = self.snapshot(self.result)
        self.saved_revision = None if self.modified else self.revision
        self.saved_result = None if self.modified else self.result

    @property
    def was_opened(self) -> bool:
        """Whether the study comes from a file, so that it was set up before."""
        return self.entry is not None or self.source is not None

    def snapshot(self, result: StudyResult | None) -> _Revision:
        # Undo stores the setup only. Just one result is kept per study, because a crash result can be large.
        return _Revision(json.dumps(self.study.to_dict()), self.solution_number if result is not None else None)

    def record_edit(self, result: StudyResult | None) -> None:
        revision = self.snapshot(result)
        if revision != self.revision:
            self.undo_stack.append(self.revision)
            del self.undo_stack[:-50]
            self.redo_stack.clear()
            self.revision = revision

    def solved(self, result: StudyResult, case: str | None) -> None:
        self.solution_number += 1
        self.last_solution = self.result = result
        self.last_case = self.active_case = case
        # A run can resolve automatic solver settings. These are part of
        # the current setup, not another user edit.
        self.revision = self.snapshot(result)
        self.redo_stack.clear()

    def mark_saved(self) -> None:
        self.modified = False
        self.saved_revision = self.revision
        self.saved_result = self.result


def is_bundled(path: str | Path) -> bool:
    """Return whether *path* belongs to the examples that PyLCSS installs."""
    from pylcss.user_interface.example_browser import _REPO_ROOT

    return Path(path).resolve().is_relative_to(_REPO_ROOT / "data")


def unapproved_scripts(study: Study, path: Path) -> list[str]:
    """Parts that a Python script builds, if the file was not saved on this computer."""
    from pylcss.mdao.trust import is_trusted

    scripts = [part.name for part in study.parts if part.geometry.source == "CadQuery Script"]
    return [] if not scripts or is_bundled(path) or is_trusted(path) else scripts


def make_paths_absolute(study: Study, project_studies: Path | None = None) -> None:
    """Name the files of a study in full, except those in the project itself."""
    for settings, name in study.file_settings():
        value = str(settings.get_property(name) or "")
        path = resolve_data_path(value, study.project_dir) if value else None
        if path is None or project_studies is not None and path.is_relative_to(project_studies):
            continue
        settings.set_property(name, str(path), push_undo=False)


def read_session(path: Path, entry: StudyEntry | None = None) -> tuple[StudySession, list[str]]:
    """Read a study, which runs no code; returns it with remarks for the user.

    ``entry`` is its place in a project. Any other file is read as a copy that
    becomes part of the project with the next save.
    """
    data = read_study_file(path)
    try:
        study = Study.from_dict(data, str(path.parent))
    except (AttributeError, KeyError, TypeError) as exc:
        raise StudyError(f"The file is damaged or was edited by hand: {exc}") from exc
    if entry is None:
        make_paths_absolute(study)
    notes = [f"{study.name}: {note}" for note in getattr(study, "load_notes", None) or []]
    result = case = key = None
    unreadable = False
    if "result" in data:
        from pylcss.cae.studies.result_storage import decode_result

        try:
            result, case = decode_result(data["result"], study.kind)
            key = ("results", None)
        except Exception as exc:
            logger.warning("Cannot restore results from %s", path, exc_info=True)
            unreadable = True
            notes.append(tr("{name} was opened without its results: {exc}",
                            name=tr_name(study.name), exc=tr_message(exc)))
    session = StudySession(
        study, result, case, entry=entry, key=key, has_unreadable_result=unreadable,
        source=None if entry is not None or is_bundled(path) else path,
    )
    return session, notes
