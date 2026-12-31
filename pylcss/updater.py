# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Update an installed copy of PyLCSS from the main branch of its GitHub repository.

An update is offered when the version in ``pyproject.toml`` on that branch is higher
than the installed one. It is made ready beside the installation while PyLCSS runs:

* ``update/next`` gets the new files in the layout of the installation. If the locked
  Python packages changed, it also gets a copy of the Python runtime with the new ones.
* The new version is then started once without a window (``test`` below).
* ``update/ready.json`` is written last and lists what to replace.

The launcher (``installer/windows/launcher.py``) moves these files into place at the
next start, before Python runs, and puts the old ones back if PyLCSS does not start.
Until then the installed files stay as they are, so a lost connection or a computer
that is switched off costs nothing but the preparation.

What an old updater needs from a newer version, so change it with care:
``installer/windows/app-files.json``, the names of the lock files, and this file as a
script with the command ``test``. The launcher runs ``check`` and ``prepare``. Only the
standard library is imported here, because the script must also work when the packages
or the rest of PyLCSS are damaged.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
import http.client
import importlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import BinaryIO
import urllib.error
import urllib.request
import zipfile

__all__ = [
    "DOWNLOAD_PAGE",
    "State",
    "UpdateError",
    "current_version",
    "is_newer",
    "latest_version",
    "log_file",
    "prepare",
    "read_state",
    "rejected_version",
    "start_preparing",
]

REPOSITORY = "kutaydemir07/PyLCSS"
VERSION_URL = f"https://raw.githubusercontent.com/{REPOSITORY}/main/pyproject.toml"
SOURCE_URL = f"https://codeload.github.com/{REPOSITORY}/zip/refs/heads/main"
DOWNLOAD_PAGE = f"https://github.com/{REPOSITORY}#installation"

_TIMEOUT_SECONDS = 30
_MAX_VERSION_BYTES = 1024 * 1024
_MAX_SOURCE_BYTES = 1024 * 1024 * 1024
_SPARE_BYTES = 1_500_000_000  # for downloaded and unpacked packages
_FILE_LIST = "installer/windows/app-files.json"
_LOCKS = {
    "both": "requirements-windows-py312.lock",
    "mdao": "requirements-mdao-windows-py312.lock",
    "cae": "requirements-cae-windows-py312.lock",
}
# Programs that only the setup program installs, and where it keeps their description.
_SETUP_TOOLS = {
    "installer/windows/gmsh-tools.json": "external_solvers/gmsh/gmsh-tools.json",
}


class UpdateError(RuntimeError):
    """The update cannot go on; the text is for the user."""


class SetupNeeded(UpdateError):
    """The new version changes something that only the setup program installs."""


# -- versions --------------------------------------------------------------------
def _numbers(version: str) -> tuple[int, ...]:
    if re.fullmatch(r"\d+(\.\d+){1,3}", version) is None:
        raise ValueError(f"not a version number: {version!r}")
    numbers = [int(part) for part in version.split(".")]
    while numbers and numbers[-1] == 0:
        numbers.pop()
    return tuple(numbers)


def is_newer(candidate: str, installed: str) -> bool:
    """Compare two version numbers; anything else is never newer."""
    try:
        return _numbers(candidate) > _numbers(installed)
    except ValueError:
        return False


def _project_version(project: str) -> str:
    match = re.search(r'^version\s*=\s*"([^"]+)"', project, re.MULTILINE)
    if match is None or 'name = "pylcss"' not in project:
        raise UpdateError("The PyLCSS version on GitHub could not be read.")
    return match.group(1)


def current_version(app_dir: Path) -> str:
    try:
        return _project_version((app_dir / "pyproject.toml").read_text(encoding="utf-8"))
    except OSError as exc:
        raise UpdateError(f"The installed version could not be read: {exc}") from exc


def _download(url: str, output: BinaryIO, limit: int) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "PyLCSS-Updater"})
    chunks = _chunks(request)
    size = 0
    while chunk := next(chunks, b""):
        size += len(chunk)
        if size > limit:
            raise UpdateError("The download is larger than a PyLCSS version can be.")
        output.write(chunk)


def _chunks(request: urllib.request.Request) -> Iterator[bytes]:
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response:
            while chunk := response.read(1024 * 1024):
                yield chunk
    except urllib.error.HTTPError as exc:
        raise UpdateError(f"GitHub answered with error {exc.code}.") from exc
    except (OSError, http.client.HTTPException) as exc:  # no connection, a time-out, a refused certificate
        reason = getattr(exc, "reason", None) or exc
        raise UpdateError(f"GitHub could not be reached: {reason}") from exc


def latest_version() -> str:
    """The version on the main branch."""
    project = io.BytesIO()
    _download(VERSION_URL, project, _MAX_VERSION_BYTES)
    return _project_version(project.getvalue().decode("utf-8", errors="replace"))


# -- state -----------------------------------------------------------------------
@dataclass(frozen=True)
class State:
    """How far the update is, as the files in the ``update`` folder tell it.

    *name* is ``idle``, ``preparing``, ``interrupted``, ``ready``, ``failed`` or
    ``setup`` (the new version needs the setup program).
    """

    name: str = "idle"
    version: str = ""
    text: str = ""


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    for attempt in range(20):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:  # Windows, while another process reads the file
            if attempt == 19:
                raise
            time.sleep(0.05)


@contextmanager
def _lock(root: Path, patience: float = 0.0) -> Iterator[bool]:
    """Hold the lock of the one process that prepares an update, if it is free.

    The system releases it when that process ends, however it ends.
    """
    path = root / "update" / "lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        deadline = time.monotonic() + patience
        while True:
            try:
                stream.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    yield False
                    return
                time.sleep(0.05)
        try:
            yield True
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def read_state(root: Path) -> State:
    folder = root / "update"
    ready = _read_json(folder / "ready.json")
    if ready.get("version"):
        return State("ready", str(ready["version"]))
    status = _read_json(folder / "status.json")
    name, version, text = (str(status.get(key, "")) for key in ("state", "version", "text"))
    if name in ("failed", "setup"):
        return State(name, version, text)
    if name == "preparing":
        with _lock(root) as free:
            return State("interrupted" if free else "preparing", version, text)
    return State()


def rejected_version(root: Path) -> str:
    """The version that the launcher took back because it did not start."""
    return str(_read_json(root / "update" / "rejected.json").get("version", ""))


def start_preparing(root: Path, version: str) -> subprocess.Popen:
    """Run :func:`prepare` as a process of its own, which outlives the window."""
    _write_json(root / "update" / "status.json", {"state": "preparing", "version": version, "text": "Starting"})
    log = log_file(root)
    log.parent.mkdir(parents=True, exist_ok=True)
    flags = ("CREATE_NO_WINDOW", "CREATE_NEW_PROCESS_GROUP", "BELOW_NORMAL_PRIORITY_CLASS")
    with log.open("wb") as output:
        return subprocess.Popen(
            [str(_console(root / "runtime" / "python")), "-X", "utf8",
             str(root / "app" / "pylcss" / "updater.py"), "prepare"],
            cwd=root, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
            creationflags=sum(getattr(subprocess, flag, 0) for flag in flags),
        )


def log_file(root: Path) -> Path:
    return root / "install" / "logs" / "update.log"


# -- preparing -------------------------------------------------------------------
def prepare(root: Path) -> str:
    """Make the version on the main branch ready in ``update/next`` and return it.

    The result, an error included, is in :func:`read_state` for the window.
    """
    with _lock(root, patience=2.0) as free:
        if not free:
            raise UpdateError("Another update is being prepared.")
        folder = root / "update"
        source = folder / "source.zip"
        # Kept over a failure, so that the window can say which version it was.
        version = str(_read_json(folder / "status.json").get("version", ""))

        def report(text: str) -> None:
            print(text, flush=True)
            _write_json(folder / "status.json", {"state": "preparing", "version": version, "text": text})

        try:
            (folder / "ready.json").unlink(missing_ok=True)
            report("Downloading")
            _clear(folder / "next")
            with source.open("wb") as output:
                _download(SOURCE_URL, output, _MAX_SOURCE_BYTES)
            try:
                with zipfile.ZipFile(source) as archive:
                    files = _Source(archive)
                    version = _project_version(files.text("pyproject.toml"))
                    report("Unpacking")
                    entries = _prepare_files(root, files, version, report)
            except (zipfile.BadZipFile, EOFError) as exc:
                raise UpdateError("The download is damaged.") from exc
            _write_json(folder / "ready.json", {
                "version": version,
                "replaces": current_version(root / "app"),
                "entries": entries,
            })
            (folder / "status.json").unlink(missing_ok=True)
            source.unlink(missing_ok=True)
            print(f"PyLCSS {version} is ready", flush=True)
            return version
        except (UpdateError, OSError) as exc:
            _write_json(folder / "status.json", {
                "state": "setup" if isinstance(exc, SetupNeeded) else "failed",
                "version": version, "text": str(exc),
            })
            # Up to 2 GB that the next attempt starts with deleting anyway.
            shutil.rmtree(_long(folder / "next"), ignore_errors=True)
            with suppress(OSError):
                source.unlink()
            if not isinstance(exc, UpdateError):
                raise UpdateError(str(exc)) from exc
            raise


def _clear(folder: Path) -> None:
    shutil.rmtree(_long(folder), ignore_errors=True)
    if folder.exists():
        raise UpdateError(f"Files in {folder} are in use. Restart the computer and try again.")


class _Source:
    """The files of the repository inside the archive that GitHub makes of a branch."""

    def __init__(self, archive: zipfile.ZipFile) -> None:
        self._archive = archive
        self.commit = archive.comment.decode("ascii", errors="replace")
        # Everything is in one folder that is named after the branch.
        self._names = {
            info.filename.partition("/")[2]: info
            for info in archive.infolist() if not info.is_dir()
        }

    def text(self, name: str) -> str:
        try:
            return self._archive.read(self._names[name]).decode("utf-8")
        except KeyError:
            raise UpdateError(f"The version on GitHub is incomplete: {name} is missing.") from None

    def json(self, name: str) -> dict:
        try:
            return json.loads(self.text(name))
        except ValueError as exc:
            raise UpdateError(f"The version on GitHub is damaged: {name} cannot be read.") from exc

    def has(self, name: str) -> bool:
        return name in self._names

    def unpack(self, name: str, target: Path) -> None:
        """Write the file *name*, or every file below the folder *name*, to *target*."""
        found = {path: info for path, info in self._names.items()
                 if path == name or path.startswith(name + "/")}
        if not found:
            raise UpdateError(f"The version on GitHub is incomplete: {name} is missing.")
        for path, info in found.items():
            file = target / _inside(path[len(name):].lstrip("/")) if path != name else target
            file.parent.mkdir(parents=True, exist_ok=True)
            with self._archive.open(info) as stream, file.open("wb") as output:
                shutil.copyfileobj(stream, output, 1024 * 1024)
                # Written to the disk before the update counts as ready.
                output.flush()
                os.fsync(output.fileno())


def _inside(name: str) -> PurePosixPath:
    """*name* as a relative path that cannot leave its folder."""
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or ".." in path.parts or re.search(r'[\\:]', name):
        raise UpdateError(f"The version on GitHub contains an unexpected path: {name}")
    return path


def _prepare_files(root: Path, files: _Source, version: str, report: Callable[[str], None]) -> list[str]:
    installed = current_version(root / "app")
    if not is_newer(version, installed):
        raise UpdateError(f"GitHub has PyLCSS {version}, which is not newer than {installed}.")
    receipt = _read_json(root / "install" / "installation.json")
    workspaces = [name for name in receipt.get("workspaces", ()) if name in _LOCKS] or ["mdao", "cae"]
    lock = _LOCKS["both" if len(workspaces) > 1 else workspaces[0]]
    _check_that_setup_is_not_needed(root, files, lock)

    following = root / "update" / "next"
    app = following / "app"
    listed = files.json(_FILE_LIST)
    contents = {name: name for name in (*listed["directories"], *listed["files"])}
    contents.update(listed["copies"])
    for target, source in contents.items():
        files.unpack(source, app / _inside(target))
    entries = [f"app/{target}" for target in contents]

    python = root / "runtime" / "python"
    old, new = _pins(root / "app" / lock), _pins(app / lock)
    if old != new:
        python = following / "runtime" / "python"
        _prepare_runtime(root, app, lock, sorted(_names(old) - _names(new)), report)
        entries = ["runtime/python", "app/THIRD_PARTY_LICENSES/python-packages", *entries]

    entries += _prepare_solvers(root, app, python, report)
    report("Testing the new version")
    _run([_console(python), "-X", "utf8", app / "pylcss" / "updater.py", "test", *workspaces],
         root, f"PyLCSS {version} does not start on this computer.")

    # The setup program recognizes edited examples by being newer than this file.
    receipt.update(version=version, commit=files.commit,
                   installed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _write_json(following / "install" / "installation.json", receipt)
    return [*entries, "install/installation.json"]


def _check_that_setup_is_not_needed(root: Path, files: _Source, lock: str) -> None:
    changed = not files.has(lock)  # another Python version has other lock files
    for source, target in _SETUP_TOOLS.items():
        there = _read_json(root / "app" / target)
        changed = changed or bool(there) and there != files.json(source)
    if changed:
        raise SetupNeeded("This version also changes programs that only the setup program can install.")


def _pins(lock: Path) -> set[str]:
    """The ``name==version`` and hash lines of a lock file."""
    lines = (line.strip() for line in lock.read_text(encoding="utf-8").splitlines())
    return {line for line in lines if line and not line.startswith("#")}


def _names(pins: set[str]) -> set[str]:
    return {re.sub(r"[-_.]+", "-", pin.partition("==")[0]).lower() for pin in pins}


def _console(python: Path) -> Path:
    """The interpreter in the folder *python*, the one that can write to a pipe."""
    return python / "python.exe"


def _prepare_runtime(root: Path, app: Path, lock: str, dropped: list[str],
                     report: Callable[[str], None]) -> None:
    """Copy the Python runtime and bring the packages in the copy to the new lock file."""
    source, target = root / "runtime" / "python", root / "update" / "next" / "runtime" / "python"
    size = sum(file.stat().st_size for file in source.rglob("*") if file.is_file())
    needed = size + _SPARE_BYTES
    if shutil.disk_usage(root).free < needed:
        raise UpdateError(f"The update needs {needed / 1e9:.1f} GB of free disk space for new Python packages.")
    report("Copying the Python runtime")
    # A running PyLCSS writes its bytecode through files with a number at the end.
    shutil.copytree(_long(source), _long(target), ignore=shutil.ignore_patterns("*.pyc.*"))
    python = _console(target)
    report("Installing Python packages")
    options = ["--disable-pip-version-check", "--no-input"]
    if dropped:
        _run([python, "-m", "pip", "uninstall", *options, "--yes", *dropped], root,
             "Python packages that are no longer needed could not be removed.")
    _run([python, "-m", "pip", "install", *options, "--no-warn-script-location", "--only-binary=:all:",
          "--require-hashes", "--requirement", app / lock], root,
         "The Python packages of the new version could not be installed.")
    _run([python, app / "scripts" / "export_third_party_licenses.py", "--output",
          app / "THIRD_PARTY_LICENSES" / "python-packages"], root,
         "The license texts of the Python packages could not be collected.")


def _prepare_solvers(root: Path, app: Path, python: Path, report: Callable[[str], None]) -> list[str]:
    """Download the solvers that the new version has another release of."""
    report("Updating the solvers")
    try:
        _run([_console(python), "-X", "utf8", app / "scripts" / "install_solvers.py",
              "--update-from", root / "app" / "external_solvers"], root,
             "A solver could not be updated. The installed one stays in use.")
    except UpdateError as exc:  # PyLCSS can be updated without it
        print(exc, flush=True)
    folder = app / "external_solvers"
    return [f"app/external_solvers/{path.name}" for path in sorted(folder.glob("*"))]


def _long(path: Path) -> str:
    """*path* in the form that Windows accepts beyond 260 characters."""
    return f"\\\\?\\{path}" if os.name == "nt" and not str(path).startswith("\\\\") else str(path)


def _run(command: list, root: Path, failure: str) -> None:
    """Run a program without a window; its output goes to the log of the update."""
    environment = {name: value for name, value in os.environ.items() if not name.startswith("PYTHON")}
    # The folder of the user can contain letters that the Windows code page does not have.
    environment.update(PYTHONNOUSERSITE="1", PYTHONIOENCODING="utf-8")
    done = subprocess.run(
        [str(part) for part in command], cwd=root, env=environment, stdin=subprocess.DEVNULL,
        stderr=subprocess.STDOUT, check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if done.returncode != 0:
        print(f"exit code {done.returncode}: {command[0]}", flush=True)
        raise UpdateError(failure)


# -- testing ---------------------------------------------------------------------
_PACKAGES = {
    "mdao": ("torch", "sklearn"),
    "cae": ("cadquery", "pymoto", "vtk", "pylcss.cae.user_interface.generative.explorer",
            "pylcss.cae.studies.generative_design.job"),
}


def test(workspaces: list[str]) -> None:
    """Import what PyLCSS needs to open *workspaces*, from the folder of this file.

    The setup program runs this too. The log files of the user stay untouched.
    """
    app_dir = Path(__file__).resolve().parents[1]
    # Python puts the folder of a script first, where "config" would be PyLCSS's own.
    sys.path[:] = [str(app_dir), *(path for path in sys.path if Path(path) != Path(__file__).parent)]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for name in ("LOCALAPPDATA", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
            os.environ[name] = folder
        for module in ("pylcss.main", "pylcss.user_interface.app_window"):
            importlib.import_module(module)
        import pylcss
        from pylcss.workspaces import WINDOW_MODULES

        if Path(pylcss.__file__).resolve().parents[1] != app_dir:
            raise UpdateError(f"Python loads PyLCSS from {pylcss.__file__}.")
        for workspace in workspaces:
            for module in (*_PACKAGES[workspace], WINDOW_MODULES[workspace]):
                importlib.import_module(module)
        if "cae" in workspaces:
            from pylcss.cae.studies.generative_design.plan import design_list
            from pylcss.cae.studies.model import Study

            example = app_dir / "data" / "cad_environment" / "generative_design" / "03_bell_crank.study"
            study = Study.load(example)
            if study.kind != "generative" or len(design_list(study)) != 3 or study.issues():
                raise UpdateError("The generative design example could not be loaded. Reinstall the CAE workspace.")
            print("Generative design example loaded. Three manufacturing options available.", flush=True)
        print(f"PyLCSS {pylcss.__version__} starts", flush=True)
        import logging

        logging.shutdown()


# -- script ----------------------------------------------------------------------
def main(arguments: list[str]) -> int:
    """``check``, ``prepare`` or ``test WORKSPACE...`` for the installation of this file."""
    app_dir = Path(__file__).resolve().parents[1]
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        if arguments == ["check"]:
            installed, latest = current_version(app_dir), latest_version()
            print(json.dumps({"installed": installed, "latest": latest, "newer": is_newer(latest, installed)}))
        elif arguments == ["prepare"]:
            prepare(app_dir.parent)
        elif arguments[:1] == ["test"]:
            test(arguments[1:])
        else:
            print(main.__doc__, file=sys.stderr)
            return 2
    except UpdateError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
