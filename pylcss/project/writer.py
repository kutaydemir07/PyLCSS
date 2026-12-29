# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Save a project so that it is either completely new or completely unchanged."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from .files import content_digest, file_references, study_paths_in, unique_name
from .layout import (
    FILE_FOLDER,
    MDAO_FOLDER,
    STUDY_FOLDER,
    Manifest,
    ProjectError,
    ProjectSource,
    StudyEntry,
    read_source,
    sanitize_project_name,
    write_manifest,
)

__all__ = ["ProjectWriter"]

_STAGING_PREFIX = ".saving-"
_STUDY_SUFFIX = ".study"
_CODE_FILES = ("systems.json", "solution_space.json")  # hold the code of the blocks


class ProjectWriter:
    """Collect the files of a project and swap them in at the end.

    Everything new is written next to the old files first. An error before or during
    the swap leaves the project as it was::

        with ProjectWriter(file, previous) as writer:
            writer.add_study(study.to_dict(), base=study.project_dir)
            page.save_to_folder(writer.mdao_folder)
            manifest = writer.commit()

    ``previous`` is the project that is open now. Its files can be kept, which copies
    them when the project is saved to another folder.
    """

    def __init__(self, file: Path, previous: ProjectSource) -> None:
        self.file = file
        self.folder = file.parent
        self.manifest = Manifest(file.stem)
        self.notes: list[str] = []
        self._previous = previous
        self._old = previous.manifest
        self._kept: set[str] = set()  # stay where they are
        self._staging: Path | None = None
        self._new_folder = False

    def __enter__(self) -> ProjectWriter:
        self._new_folder = not self.folder.exists()
        self.folder.mkdir(parents=True, exist_ok=True)
        self._staging = Path(tempfile.mkdtemp(prefix=_STAGING_PREFIX, dir=self.folder))
        return self

    def __exit__(self, failure: type[BaseException] | None, *_details: object) -> None:
        shutil.rmtree(self._staging, ignore_errors=True)
        if failure is not None and self._new_folder:
            try:
                self.folder.rmdir()
            except OSError:
                pass  # something else was put there meanwhile

    # --- files ------------------------------------------------------------------------

    def path(self, name: str) -> Path:
        """Where to write the new file ``name`` of the project."""
        target = self._staging / name
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def keep(self, name: str) -> None:
        """Take over a file of the open project as it is."""
        if name in self._kept or (self._staging / name).exists():
            return
        if not (self._previous.folder / name).is_file():
            raise ProjectError(f"{self._previous.folder / name} is missing.")
        if self._previous.folder == self.folder:
            self._kept.add(name)
        else:
            shutil.copy2(self._previous.folder / name, self.path(name))

    def _is_taken(self, name: str) -> bool:
        folded = name.casefold()  # Windows does not distinguish A.step and a.step
        return any(folded == other.casefold() for other in (*self._old.contents, *self._names()))

    def _names(self) -> set[str]:
        staged = (path for path in self._staging.rglob("*") if path.is_file())
        return self._kept | {path.relative_to(self._staging).as_posix() for path in staged}

    def _own_name(self, path: Path) -> str | None:
        """The name of a file that already belongs to the open project."""
        folder = self._previous.folder
        if folder is None or not path.is_relative_to(folder):
            return None
        name = path.relative_to(folder).as_posix()
        return name if name in self._old.contents else None

    def add_file(self, source: Path) -> str:
        """Copy a CAD or mesh file into the project; returns its name there."""
        source = source.resolve()
        own = self._own_name(source)
        if own is not None:
            self.keep(own)
            staged = self._staging / own
            if own in self._kept or content_digest(staged) == content_digest(source):
                if own in self._old.origins:
                    self.manifest.origins.setdefault(own, self._old.origins[own])
                return own
        origin = {"path": str(source), "sha256": content_digest(source)}
        for name, known in self.manifest.origins.items():
            if known["sha256"] == origin["sha256"]:
                return name
        name = next(
            (name for name, known in self._old.origins.items()
             if known.get("path") == origin["path"] and name not in self._names()),
            None,
        )
        if name is not None and self._old.origins[name].get("sha256") == origin["sha256"]:
            self.keep(name)
        else:
            if name is None:
                name = unique_name(f"{FILE_FOLDER}/{source.name}", self._is_taken)
            shutil.copy2(source, self.path(name))
        self.manifest.origins[name] = origin
        return name

    # --- studies ----------------------------------------------------------------------

    def add_study(
        self,
        data: dict[str, Any],
        *,
        base: str | Path | None = None,
        entry: StudyEntry | None = None,
        unchanged: bool = False,
        result: Callable[[], Mapping[str, Any]] | None = None,
        came_from: Path | None = None,
    ) -> StudyEntry:
        """Store one study with the files it reads.

        ``base`` is the folder its relative paths start from, and ``entry`` its place
        in the open project. An ``unchanged`` study is not written again. ``came_from``
        is the older file a study was opened from; MDAO blocks may still name it.
        """
        files = []
        for settings, key in file_references(data):
            path = _existing_file(settings[key], base)
            if path is None:
                self.notes.append(
                    f"{data.get('name')}: the file {settings[key]} was not found, so it is "
                    "not part of the project."
                )
                continue
            name = self.add_file(path)
            settings[key] = PurePosixPath(name).relative_to(STUDY_FOLDER).as_posix()
            files.append(name)
        title = str(data.get("name") or "Study")
        if entry is not None and entry.file not in self._names():
            file = entry.file
        else:
            wanted = f"{STUDY_FOLDER}/{sanitize_project_name(title, fallback='Study')}{_STUDY_SUFFIX}"
            file = unique_name(wanted, self._is_taken)
        saved = StudyEntry(
            file, title, str(data.get("kind") or ""), result is not None, list(dict.fromkeys(files))
        )
        if unchanged and entry == saved and (self._previous.folder / file).is_file():
            self.keep(file)
        else:
            if result is not None:
                data["result"] = result()
            with self.path(file).open("w", encoding="utf-8", newline="\n") as stream:
                json.dump(data, stream, indent=2, ensure_ascii=False)
                stream.write("\n")
        if came_from is not None:
            self.manifest.study_links[str(came_from)] = file
        self.manifest.studies.append(saved)
        return saved

    def keep_study(self, entry: StudyEntry) -> None:
        """Take over a study that is not open, with its files."""
        for name in entry.files:
            self.add_file(self._previous.folder / name)
        self.keep(entry.file)
        self.manifest.studies.append(entry)

    def keep_files_of(self, data: dict[str, Any], base: str | Path | None) -> None:
        """Keep the files of an earlier state of a study, which undo can bring back."""
        for settings, key in file_references(data):
            path = _existing_file(settings[key], base)
            name = self._own_name(path) if path is not None else None
            if name is not None:
                self.keep(name)

    def import_study(self, path: Path) -> StudyEntry:
        """Copy a study file from outside into the project."""
        path = path.resolve()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ProjectError(f"{path.name} cannot be read: {exc}") from exc
        if not isinstance(data, dict) or data.get("format") != "pylcss-study":
            raise ProjectError(f"{path.name} is not a PyLCSS study.")
        stored = data.pop("result", None)
        return self.add_study(
            data,
            base=path.parent,
            result=None if stored is None else lambda: stored,
            came_from=path,
        )

    # --- MDAO -------------------------------------------------------------------------

    @property
    def mdao_folder(self) -> Path:
        """The folder the MDAO part is written to."""
        folder = self._staging / MDAO_FOLDER
        folder.mkdir(exist_ok=True)
        return folder

    def keep_mdao(self) -> None:
        """Take over the MDAO part as it is."""
        if self._previous.folder is None:
            if self._previous.mdao_folder is not None:
                _copy_old_mdao(self._previous.mdao_folder, self.mdao_folder)
            return
        self.manifest.mdao_results = list(self._old.mdao_results)
        for name in self._old.contents:
            if name.startswith(f"{MDAO_FOLDER}/"):
                self.keep(name)

    def link_studies(self) -> None:
        """Connect the study paths in the MDAO blocks to the studies of the project.

        The code of the blocks stays as it was written, so results stay valid. A
        study that is not in the project yet is copied into it.
        """
        texts: dict[str, None] = {}
        for name in _CODE_FILES:
            path = self._staging / MDAO_FOLDER / name
            if f"{MDAO_FOLDER}/{name}" in self._kept:
                path = self.folder / MDAO_FOLDER / name
            if path.is_file():
                texts.update(dict.fromkeys(study_paths_in(json.loads(path.read_text("utf-8")))))
        for text in texts:
            file = self._project_study(text)
            if file is not None:
                self.manifest.study_links[text] = file
        files = {entry.file for entry in self.manifest.studies}
        known = {text: file for text, file in self._old.study_links.items() if file in files}
        self.manifest.study_links = {**known, **self.manifest.study_links}

    def _project_study(self, text: str) -> str | None:
        files = {entry.file for entry in self.manifest.studies}
        links = {**self._old.study_links, **self.manifest.study_links}
        if links.get(text, text) in files:
            return links.get(text, text)
        base = self._previous.folder or self._previous.mdao_folder
        path = _existing_file(text, base)
        if path is None:
            self.notes.append(f"An MDAO block uses the study {text}, which was not found.")
            return None
        name = links.get(str(path)) or self._own_name(path)
        if name in files:
            return name
        if name is not None:
            self.notes.append(f"An MDAO block uses the study {text}, which is no longer in the project.")
            return None
        try:
            entry = self.import_study(path)
        except ProjectError as exc:
            self.notes.append(f"An MDAO block uses a study that could not be added: {exc}")
            return None
        self.notes.append(f"{entry.name} was added to the project, because an MDAO block uses it.")
        return entry.file

    # --- commit -----------------------------------------------------------------------

    def commit(self) -> Manifest:
        """Swap the new files in; the project file goes last."""
        staged = sorted(self._names() - self._kept)
        manifest = self.manifest
        manifest.contents = sorted(self._kept | set(staged))
        manifest.origins = {k: v for k, v in manifest.origins.items() if k in manifest.contents}
        manifest.saved_at = datetime.now(timezone.utc).isoformat()
        listed = self._files_on_disk()
        foreign = [name for name in staged if name not in listed and (self.folder / name).exists()]
        if foreign:
            raise ProjectError(
                f"The folder {self.folder} already contains other files with the same names: "
                f"{', '.join(foreign[:5])}. Choose another name for the project."
            )
        write_manifest(manifest, self._staging / self.file.name)
        self._swap([*staged, self.file.name])
        for name in listed - set(manifest.contents):
            _remove(self.folder / name)
        return manifest

    def _files_on_disk(self) -> set[str]:
        """The files of the project that is saved here now."""
        if self._previous.folder == self.folder:
            return set(self._old.contents)
        if not self.file.is_file():
            return set()
        try:
            return set(read_source(self.file).manifest.contents)
        except ProjectError:
            return set()  # damaged; nothing of it is removed

    def _swap(self, names: list[str]) -> None:
        backup = self._staging / _STAGING_PREFIX
        done: list[str] = []
        try:
            for name in names:
                target = self.folder / name
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    _duplicate(target, backup / name)
                os.replace(self._staging / name, target)
                done.append(name)
        except OSError:
            for name in reversed(done):
                if (backup / name).exists():
                    os.replace(backup / name, self.folder / name)
                else:
                    (self.folder / name).unlink(missing_ok=True)
            raise


def _existing_file(text: Any, base: str | Path | None) -> Path | None:
    """Find a file named in a study or in block code, relative to ``base`` first."""
    from pylcss.config import BASE_DIR

    path = Path(str(text).strip()).expanduser()
    places = [Path(base)] if base else []
    for place in (*places, Path.cwd(), Path(BASE_DIR).parent):
        if (place / path).is_file():
            return (place / path).resolve()
    return None


def _copy_old_mdao(source: Path, target: Path) -> None:
    """Copy the parts of an older MDAO project folder, but nothing else in it."""
    for name in ("systems.json", "surrogate_settings.json", "solution_space.json",
                 "solution_space.h5", "optimization_setup.json", "sensitivity.json"):
        if (source / name).is_file():
            shutil.copy2(source / name, target / name)
    if (source / "surrogates").is_dir():
        shutil.copytree(source / "surrogates", target / "surrogates")


def _duplicate(source: Path, target: Path) -> None:
    """Keep the old content of a file that is about to be replaced."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:  # not every drive has hard links
        shutil.copy2(source, target)


def _remove(path: Path) -> None:
    """Delete a file the project no longer has, and its folder when that is empty."""
    try:
        path.unlink(missing_ok=True)
        path.parent.rmdir()
    except OSError:
        pass  # in use, or the folder holds more
