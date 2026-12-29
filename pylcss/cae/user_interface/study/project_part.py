# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""What the CAE window saves in a project, and how it shows an opened one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6 import QtWidgets

from pylcss.cae.studies.geometry import freecad_document_path
from pylcss.cae.studies.result_storage import encode_result
from pylcss.cae.studies.settings import StudyError
from pylcss.project import ProjectSource, ProjectWriter, StudyEntry
from pylcss.project.files import content_digest
from pylcss.translation import tr, tr_message, tr_name
from pylcss.user_interface.project_session import CAE, ProjectItem, results_item

from .entries import flush_pending_edits
from .sessions import StudySession, make_paths_absolute, read_session, unapproved_scripts

if TYPE_CHECKING:
    from .workbench import StudyWorkbench

__all__ = ["CaePart"]


class CaePart:
    """The studies of the CAE window with their results."""

    def __init__(self, window: Any) -> None:
        self._bench: StudyWorkbench = getattr(window, "cad_widget", window)
        # Studies of the project that are not open: unreadable, or with a script that
        # was not approved. Saving keeps them.
        self._closed: list[StudyEntry] = []
        self._read: list[tuple[StudySession, Path]] = []
        self._notes: list[str] = []
        self._source = None
        self._written: list[tuple[StudySession, StudyEntry]] = []

    # --- unsaved changes ----------------------------------------------------------------

    def is_modified(self) -> bool:
        bench = self._bench
        return bench.removed_study or any(map(bench.is_study_modified, bench.sessions))

    def mark_saved(self) -> None:
        """Studies report their own changes, so there is nothing to compare with."""

    def status(self) -> list[ProjectItem]:
        bench, items = self._bench, []
        for session in bench.sessions:
            name, result = session.study.name, bench.study_result(session)
            stored = session.was_opened and not bench.is_study_modified(session)
            items.append(ProjectItem(CAE, name, "saved" if stored else "unsaved"))
            state = "saved" if stored and result is session.saved_result else "unsaved"
            items.append(ProjectItem(CAE, results_item(name), state if result else "none"))
        return items

    # --- open ---------------------------------------------------------------------------

    def read(self, source: ProjectSource) -> list[str]:
        self._source, self._read, self._closed, self._notes = source, [], [], []
        scripts = []
        entries = source.manifest.studies or [None] * len(source.study_paths)
        for path, entry in zip(source.study_paths, entries):
            try:
                session, notes = read_session(path, entry)
            except (OSError, StudyError, ValueError) as exc:
                if entry is None:
                    self._notes.append(tr("{study} was not opened: {reason}", study=path.name, reason=tr_message(exc)))
                else:
                    self._closed.append(entry)
                    self._notes.append(tr("{study} was not opened: {reason} It stays in the project.",
                                          study=entry.name, reason=tr_message(exc)))
                continue
            self._read.append((session, path))
            self._notes += notes
            parts = unapproved_scripts(session.study, path)
            scripts += [tr("the Python script of {part} in the study {study}", part=tr_name(part),
                           study=tr_name(session.study.name)) for part in parts]
        return scripts

    def show(self, run_code: bool) -> tuple[list[str], list[str]]:
        sessions, notes = [], self._notes
        for session, path in self._read:
            if not run_code and unapproved_scripts(session.study, path):  # as the person chose
                if session.entry is not None:
                    self._closed.append(session.entry)
                continue
            sessions.append(session)
        self._follow_originals(sessions)
        manifest = self._source.manifest
        active = next(
            (item for item in sessions if item.entry and item.entry.file == manifest.active_study), None
        )
        self._bench.open_studies(sessions, active)
        self._bench.studies_of_mdao = set(manifest.study_links.values())
        self._read = []
        return notes, []

    def _follow_originals(self, sessions: list[StudySession]) -> None:
        """Read CAD files from where they were chosen, as long as they are there.

        The project has a copy of each file. An export that replaces the original should
        reach the study all the same. If that happened while the project was closed, the
        person decides which version to use.
        """
        from pylcss.mdao.trust import is_trusted

        origins, folder = self._source.manifest.origins, self._source.folder
        # Paths of another computer mean nothing here.
        if folder is None or not origins or not is_trusted(self._source.file):
            return
        changed = []
        for session in sessions:
            for settings, key in session.study.file_settings():
                name = f"studies/{settings.get_property(key)}"
                origin = origins.get(name)
                if origin is None or not Path(origin["path"]).is_file():
                    continue
                digest = content_digest(Path(origin["path"]))
                if digest == content_digest(folder / name):
                    settings.set_property(key, origin["path"], push_undo=False)
                elif digest != origin["sha256"]:
                    changed.append((session, settings, key, origin["path"]))
        if changed:
            self._ask_for_version(changed)
        for session in sessions:
            session.revision = session.snapshot(session.result)
            session.saved_revision = None if session.modified else session.revision

    def _ask_for_version(self, changed: list[tuple[StudySession, Any, str, str]]) -> None:
        paths = dict.fromkeys(path for *_place, path in changed)
        text = (tr("These files were changed after the project was saved:") + "\n\n"
                + "\n".join(f"\u2022 {path}" for path in paths) + "\n\n" + tr("Use the new versions?"))
        if any(session.result for session, *_file in changed):
            text += " " + tr("Results of the studies that use them are removed then.")
        answer = QtWidgets.QMessageBox.question(
            self._bench,
            tr("CAD files have changed"),
            text + " " + tr("With No, the project keeps its own copies."),
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if answer != QtWidgets.QMessageBox.Yes:
            return
        for session, settings, key, path in changed:
            settings.set_property(key, path, push_undo=False)
            session.result = session.active_case = session.last_solution = session.key = None
            session.modified = True

    # --- save ---------------------------------------------------------------------------

    def write(self, writer: ProjectWriter) -> list[str]:
        bench = self._bench
        flush_pending_edits(bench)  # a value that was typed but not confirmed counts too
        bench._stash_session()
        self._written = []
        for session in bench.sessions:
            study, entry = session.study, session.entry
            make_paths_absolute(study, Path(study.project_dir) if entry else None)
            for revision in (*session.undo_stack, *session.redo_stack):
                if '"files/' in revision.setup:
                    writer.keep_files_of(json.loads(revision.setup), study.project_dir)
            if session.has_unreadable_result and not session.modified and entry is not None:
                writer.keep_study(entry)
                self._written.append((session, entry))
                continue
            data = study.to_dict()
            for part, stored in zip(study.parts, data["parts"]):
                if part.geometry.source == "FreeCAD Part":
                    # Without a path, the document is in the user's data folder.
                    document = freecad_document_path(part.geometry, part.name)
                    if document.is_file():
                        stored["geometry"]["filepath"] = str(document)
            result = session.result
            written = writer.add_study(
                data,
                base=study.project_dir,
                entry=entry,
                unchanged=not session.modified,
                result=None if result is None else (
                    lambda result=result, case=session.active_case: encode_result(result, case)
                ),
                came_from=session.source,
            )
            self._written.append((session, written))
            if session is bench._session:
                writer.manifest.active_study = written.file
        for entry in self._closed:
            writer.keep_study(entry)
        return []

    def saved(self, source: ProjectSource) -> list[str]:
        from pylcss.mdao.trust import trust_file

        self._source = source
        bench, folder = self._bench, source.folder / "studies"
        for session, entry in self._written:
            session.entry, study = entry, session.study
            if study.project_dir != str(folder):
                study.set_project_dir(str(folder))
                session.cache.clear()
            if any(part.geometry.source == "CadQuery Script" for part in study.parts):
                trust_file(source.folder / entry.file)
        bench.studies_saved()
        bench.studies_of_mdao = set(source.manifest.study_links.values())
        known = {entry.file for _session, entry in self._written} | {entry.file for entry in self._closed}
        self._written = []
        return self._open_added([entry for entry in source.manifest.studies if entry.file not in known])

    def _open_added(self, entries: list[StudyEntry]) -> list[str]:
        """Show the studies that came into the project because an MDAO block uses them."""
        notes = []
        for entry in entries:
            path = self._source.folder / entry.file
            try:
                session, remarks = read_session(path, entry)
            except (OSError, StudyError, ValueError) as exc:
                notes.append(tr("{name} cannot be shown: {exc}", name=entry.name, exc=tr_message(exc)))
                self._closed.append(entry)
                continue
            if not self._bench.confirm_code(session.study, path):
                self._closed.append(entry)
                continue
            notes += remarks
            self._bench.add_study_in_background(session)
        return notes

    def suggested_name(self) -> str:
        sessions = self._bench.sessions
        return sessions[0].study.name if sessions else ""
