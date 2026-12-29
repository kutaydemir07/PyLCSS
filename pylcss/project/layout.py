# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""What a project folder contains, and reading it and the older file types."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from pylcss.io_manager.project_io import atomic_json_dump, load_json_object

__all__ = [
    "FILE_FOLDER",
    "MDAO_FOLDER",
    "OPEN_FILTER",
    "PROJECT_FILTER",
    "PROJECT_SUFFIX",
    "STUDY_FOLDER",
    "Manifest",
    "ProjectError",
    "ProjectSource",
    "StudyEntry",
    "is_project_file",
    "project_file_for",
    "read_source",
    "sanitize_project_name",
    "write_manifest",
]

PROJECT_SUFFIX = ".pylcss"
PROJECT_FILTER = "PyLCSS Projects (*.pylcss)"
OPEN_FILTER = (
    "PyLCSS Projects and Older Files (*.pylcss *.study *.caeproj pylcss_project.json "
    "systems.json);;PyLCSS Projects (*.pylcss);;All Files (*)"
)

STUDY_FOLDER = "studies"
FILE_FOLDER = "studies/files"
MDAO_FOLDER = "mdao"

_FORMAT = "pylcss-project"
_VERSION = 3  # 1 and 2 are the MDAO project folders of PyLCSS 3.0 and older
_CAE_PROJECT_FORMAT = "pylcss-cae-project"
_OLD_MANIFEST = "pylcss_project.json"
_SYSTEMS = "systems.json"
_READABLE_SUFFIXES = {PROJECT_SUFFIX, ".caeproj", ".study"}

_INVALID_NAME_CHARS = re.compile(r'[\x00-\x1f<>:"/\\|?*]')
_WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"{port}{index}" for port in ("COM", "LPT") for index in range(1, 10)),
}


class ProjectError(ValueError):
    """Raised when a file is not a project or cannot be read."""


@dataclass
class StudyEntry:
    """One CAE study of a project. All paths are relative to the project folder."""

    file: str
    name: str
    kind: str
    has_result: bool = False
    files: list[str] = field(default_factory=list)  # CAD and mesh files it reads


@dataclass
class Manifest:
    """The content of the ``.pylcss`` file."""

    name: str
    studies: list[StudyEntry] = field(default_factory=list)
    active_study: str = ""
    # Study paths written in MDAO blocks -> the study in this project they mean.
    study_links: dict[str, str] = field(default_factory=dict)
    # Copied CAD file -> where it came from and its content at that time.
    origins: dict[str, dict[str, str]] = field(default_factory=dict)
    mdao_results: list[str] = field(default_factory=list)  # names, to list them unopened
    contents: list[str] = field(default_factory=list)  # every file of the project
    saved_at: str = ""


@dataclass
class ProjectSource:
    """Where a project is loaded from: a project folder or older files.

    ``folder`` is the project folder, which saving writes to again. It is ``None``
    for older files; those stay as they are and the first save asks for a place.
    """

    name: str
    manifest: Manifest
    folder: Path | None = None
    study_paths: list[Path] = field(default_factory=list)
    mdao_folder: Path | None = None
    older_file: Path | None = None  # opening it again gives the same

    @property
    def file(self) -> Path | None:
        """The project file, unless this came from older files."""
        return self.folder / f"{self.name}{PROJECT_SUFFIX}" if self.folder else None


def sanitize_project_name(name: str, *, fallback: str = "New_Project") -> str:
    """Return a file name that is valid on every system."""
    cleaned = _INVALID_NAME_CHARS.sub("_", str(name)).strip(" .") or fallback
    if cleaned.split(".")[0].upper() in _WINDOWS_RESERVED_NAMES:
        cleaned = f"{cleaned}_Project"
    return cleaned


def project_file_for(chosen: str | Path) -> Path:
    """Return the project file for the place a user chose in a save dialog.

    A new project gets a folder of its own, next to a project and not inside it.
    Choosing the file of an existing project means that project.
    """
    path = Path(chosen).expanduser().resolve()
    if path.suffix.lower() != PROJECT_SUFFIX:
        # with_suffix() would turn "plate_1.5mm" into "plate_1.pylcss".
        path = path.with_name(path.name + PROJECT_SUFFIX)
    if path.is_file() or path.parent.name == path.stem and not any(path.parent.iterdir()):
        return path
    inside_project = any(path.parent.glob(f"*{PROJECT_SUFFIX}"))
    place = path.parent.parent if inside_project else path.parent
    return place / path.stem / path.name


def is_project_file(path: str | Path) -> bool:
    """Whether :func:`read_source` reads files of this name."""
    path = Path(path)
    return path.suffix.lower() in _READABLE_SUFFIXES or path.name in (_OLD_MANIFEST, _SYSTEMS)


def read_source(path: str | Path) -> ProjectSource:
    """Read a project, an MDAO project folder, a ``.caeproj``, or a ``.study``.

    Only the lists of files are read, so that nothing happens to an open project when
    a file turns out to be unusable.
    """
    source = Path(path).expanduser().resolve()
    if source.is_dir():
        found = sorted(source.glob(f"*{PROJECT_SUFFIX}"))
        old = [source / name for name in (_OLD_MANIFEST, _SYSTEMS)]
        source = next((file for file in [*found, *old] if file.is_file()), source)
    if not source.is_file():
        raise ProjectError(f"There is no PyLCSS project in {source}.")
    if source.name in (_OLD_MANIFEST, _SYSTEMS):
        return _read_mdao_folder(source.parent)
    suffix = source.suffix.lower()
    if suffix == PROJECT_SUFFIX:
        return _read_project(source)
    if suffix == ".caeproj":
        return _read_cae_project(source)
    if suffix == ".study":
        return ProjectSource(source.stem, Manifest(source.stem), study_paths=[source], older_file=source)
    raise ProjectError(f"{source.name} is not a PyLCSS project.")


def write_manifest(manifest: Manifest, path: Path) -> None:
    atomic_json_dump(
        {"format": _FORMAT, "version": _VERSION, **asdict(manifest)}, path
    )


def _load(path: Path) -> dict[str, Any]:
    try:
        return load_json_object(path)
    except ValueError as exc:
        raise ProjectError(f"{path.name} is damaged or is not a PyLCSS project.") from exc
    except OSError as exc:
        raise ProjectError(str(exc)) from exc


def _check_version(data: Mapping[str, Any], path: Path, newest: int) -> None:
    version = data.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ProjectError(f"{path.name} has no valid file format version.")
    if version > newest:
        raise ProjectError(
            f"{path.name} was saved with a newer version of PyLCSS (file format {version}). "
            "Update PyLCSS to open it."
        )


def _read_project(path: Path) -> ProjectSource:
    data = _load(path)
    if data.get("format") != _FORMAT:
        raise ProjectError(f"{path.name} is not a PyLCSS project.")
    _check_version(data, path, _VERSION)
    try:
        manifest = _manifest_from(data)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ProjectError(f"{path.name} is damaged: {exc}") from exc
    folder = path.parent
    missing = [name for name in manifest.contents if not (folder / name).is_file()]
    if missing:
        shown = ", ".join(missing[:5]) + (", \u2026" if len(missing) > 5 else "")
        raise ProjectError(
            f"The project {path.stem} is incomplete. These files are missing from its "
            f"folder: {shown}. Copy or send the whole folder, not only {path.name}."
        )
    manifest.name = path.stem  # the user may have renamed the file
    has_mdao = f"{MDAO_FOLDER}/{_SYSTEMS}" in manifest.contents
    return ProjectSource(
        path.stem,
        manifest,
        folder,
        [folder / entry.file for entry in manifest.studies],
        folder / MDAO_FOLDER if has_mdao else None,
    )


def _manifest_from(data: Mapping[str, Any]) -> Manifest:
    studies = [
        StudyEntry(
            _inside(item["file"]),
            str(item["name"]),
            str(item["kind"]),
            bool(item.get("has_result")),
            [_inside(name) for name in item.get("files", [])],
        )
        for item in data["studies"]
    ]
    return Manifest(
        str(data["name"]),
        studies,
        str(data.get("active_study", "")),
        {str(k): _inside(v) for k, v in data.get("study_links", {}).items()},
        {_inside(k): dict(v) for k, v in data.get("origins", {}).items()},
        [str(name) for name in data.get("mdao_results", [])],
        [_inside(name) for name in data["contents"]],
        str(data.get("saved_at", "")),
    )


def _inside(name: str) -> str:
    """Refuse a path that leads out of the project folder."""
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or re.search(r"[\\:]", name):
        raise ValueError(f"{name!r} is not a file inside the project")
    return str(path)


def _read_mdao_folder(folder: Path) -> ProjectSource:
    manifest = folder / _OLD_MANIFEST
    if manifest.is_file():
        data = _load(manifest)
        if data.get("format") != _FORMAT:
            raise ProjectError(f"{_OLD_MANIFEST} is not a PyLCSS project.")
        _check_version(data, manifest, 2)
    if not (folder / _SYSTEMS).is_file():
        raise ProjectError(f"The project is incomplete: {_SYSTEMS} is missing.")
    if not isinstance(_load(folder / _SYSTEMS).get("systems"), list):
        raise ProjectError(f"{folder / _SYSTEMS} contains no MDAO systems.")
    return ProjectSource(folder.name, Manifest(folder.name), mdao_folder=folder, older_file=folder)


def _read_cae_project(path: Path) -> ProjectSource:
    data = _load(path)
    if data.get("format") != _CAE_PROJECT_FORMAT:
        raise ProjectError(f"{path.name} is not a PyLCSS CAE project.")
    _check_version(data, path, 1)
    paths = [(path.parent / str(item)).resolve() for item in data.get("studies") or []]
    return ProjectSource(path.stem, Manifest(path.stem), study_paths=paths, older_file=path)
