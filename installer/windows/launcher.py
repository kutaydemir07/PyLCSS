# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Windows launcher of PyLCSS, which also puts prepared updates in place.

The launcher is frozen as ``PyLCSS.exe`` at the application root. In a source
checkout it uses the ``.venv`` and the sources of the repository. In an installed
copy it uses the Python that setup placed beside the application.

``pylcss/updater.py`` makes an update ready in ``update/next`` while PyLCSS runs.
Here its files are moved into place at the next start, because Windows does not
replace the files of a running Python. Every step is a rename inside the
installation folder and is noted in ``update/swap.json``, so an interrupted
exchange is completed at the next start. The replaced files stay in
``update/previous`` until the new version has shown its window. If it stops
before that, they are put back.

Only a new setup program replaces the launcher itself. Keep it small, and keep the
meaning of the files in ``update`` that it shares with ``pylcss/updater.py``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import ctypes
import ctypes.wintypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
import uuid


CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000
STARTUP_EVENT_ENV = "PYLCSS_STARTUP_EVENT"
STARTUP_WAIT_MILLISECONDS = 3_000
# The first start of a new version compiles it and can wait for a virus scanner.
TRIAL_WAIT_MILLISECONDS = 180_000
PREDECESSOR_WAIT_MILLISECONDS = 60_000
MOVE_PATIENCE_SECONDS = 5.0
# pylcss/main.py holds this mutex as long as PyLCSS runs.
RUNNING_MUTEX = "PyLCSS-Running"
SYNCHRONIZE = 0x00100000
WAIT_OBJECT_0 = 0x00000000
WAIT_FAILED = 0xFFFFFFFF
IDYES = 6

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


# -- messages --------------------------------------------------------------------
def _show_message(title: str, message: str, flags: int) -> int:
    return int(ctypes.windll.user32.MessageBoxW(0, message, title, flags))


def _show_error(message: str) -> None:
    _close_splash()
    _show_message("PyLCSS could not start", message, 0x10)


def _show_info(message: str) -> None:
    _close_splash()
    _show_message("PyLCSS update", message, 0x40)


def _ask(message: str) -> bool:
    _close_splash()
    return _show_message("PyLCSS update", message, 0x04 | 0x40) == IDYES


# -- folders ---------------------------------------------------------------------
def _installation_root() -> Path:
    executable = Path(sys.executable).resolve()
    return executable.parent


def _runtime_layout(root: Path) -> tuple[Path, Path, bool]:
    """Return the app directory, Python executable, and development-mode flag."""
    development_python = root / ".venv" / "Scripts" / "pythonw.exe"
    if development_python.is_file() and (root / "pylcss" / "main.py").is_file():
        return root, development_python, True
    return root / "app", root / "runtime" / "python" / "pythonw.exe", False


def _user_data_root() -> Path:
    """The same folder as ``USER_DATA_DIR`` in pylcss/config.py."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path(tempfile.gettempdir())
    return base / "PyLCSS"


def _documents_folder() -> Path:
    if sys.platform == "win32":
        buffer = ctypes.create_unicode_buffer(260)
        # 5 is CSIDL_PERSONAL; the folder can be on another drive or in OneDrive.
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buffer) == 0:
            return Path(buffer.value)
    return Path.home() / "Documents"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        # The note must be on the disk before the files that it describes move.
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


# -- putting an update in place --------------------------------------------------
def _install_update(root: Path) -> dict[str, Any]:
    """Move a prepared update into place, or complete an interrupted exchange.

    Returns the update while the new version still has to show that it starts,
    otherwise an empty dictionary. An ``OSError`` means that the files of two
    versions are mixed, which the next call repairs.
    """
    folder = root / "update"
    ready = folder / "ready.json"
    swap = folder / "swap.json"
    if not ready.is_file() and not swap.is_file():
        return {}
    with _one_at_a_time():
        update = _read_json(swap)
        if update.get("state") == "undo":
            _undo(root, update)
            update = {}
        if update.get("state") == "trial":
            if not ready.is_file():
                return update
            # The version on trial has prepared its successor, so it does start.
            _finish_update(root, update)
            update = {}
        if not update:
            prepared = _read_json(ready)
            if not prepared or _is_running():
                return {}
            shutil.rmtree(folder / "previous", ignore_errors=True)
            if (folder / "previous").exists():
                return {}
            update = {
                "version": prepared["version"],
                "replaces": prepared["replaces"],
                "state": "move",
                "entries": [
                    {"path": path, "existed": (root / path).exists()}
                    for path in prepared["entries"]
                ],
            }
            _write_json(swap, update)
        ready.unlink(missing_ok=True)
        try:
            _move_in(root, update)
        except OSError:
            _undo(root, update)
            _show_info(
                f"PyLCSS {update['version']} is not installed yet, because another "
                f"program uses files of PyLCSS.\n\nPyLCSS {update['replaces']} starts "
                "now. The update is tried again at the next start."
            )
            return {}
        update["state"] = "trial"
        _write_json(swap, update)
        return update


def _places(root: Path, path: str) -> tuple[Path, Path, Path]:
    """Where an entry of an update is new, in use, and replaced."""
    folder = root / "update"
    return folder / "next" / path, root / path, folder / "previous" / path


def _move(source: Path, target: Path) -> None:
    """Rename a file or folder; a virus scanner can hold it for a moment."""
    target.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + MOVE_PATIENCE_SECONDS
    while True:
        try:
            os.rename(source, target)
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.1)


def _move_in(root: Path, update: dict[str, Any]) -> None:
    for entry in update["entries"]:
        new, used, old = _places(root, entry["path"])
        if new.exists():  # otherwise it was moved before an interruption
            if used.exists():
                _move(used, old)
            _move(new, used)


def _undo(root: Path, update: dict[str, Any], *, reject: bool = False) -> None:
    """Put the replaced files back.

    A rejected version is deleted and not offered again; any other stays ready.
    """
    folder = root / "update"
    update = {**update, "state": "undo", "reject": reject or update.get("reject", False)}
    _write_json(folder / "swap.json", update)
    for entry in reversed(update["entries"]):
        new, used, old = _places(root, entry["path"])
        if old.exists() or not entry["existed"]:
            if used.exists():
                _move(used, new)
            if old.exists():
                _move(old, used)
    if update["reject"]:
        _write_json(folder / "rejected.json", {"version": update["version"]})
    else:
        _write_json(folder / "ready.json", {
            "version": update["version"],
            "replaces": update["replaces"],
            "entries": [entry["path"] for entry in update["entries"]],
        })
    (folder / "swap.json").unlink()
    if update["reject"]:
        shutil.rmtree(folder / "next", ignore_errors=True)


def _finish_update(root: Path, update: dict[str, Any]) -> None:
    """The new version works: save what the user changed and delete the old one."""
    folder = root / "update"
    if _read_json(folder / "swap.json").get("version") != update["version"]:
        return  # another launcher was faster
    _keep_edited_examples(folder / "previous")
    (folder / "swap.json").unlink(missing_ok=True)
    (folder / "rejected.json").unlink(missing_ok=True)
    for name in ("previous", "next"):
        shutil.rmtree(folder / name, ignore_errors=True)


def _keep_edited_examples(previous: Path) -> None:
    """Copy examples that the user saved over, as the setup program does.

    Setup and updater write the receipt last, so a newer file is from the user.
    """
    examples = previous / "app" / "data"
    try:
        installed = (previous / "install" / "installation.json").stat().st_mtime
        edited = [
            path for path in examples.rglob("*")
            if path.is_file() and path.stat().st_mtime > installed
        ]
        target = _documents_folder() / "PyLCSS" / time.strftime("Edited examples %Y-%m-%d %H%M%S")
        for path in edited:
            copy = target / path.relative_to(examples)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, copy)
    except OSError as exc:
        _show_info(f"Examples that you changed could not be copied to your documents.\n\n{exc}")
        return
    if edited:
        _show_info(f"The examples that you changed were saved in\n{target}")


def _reject_update(root: Path, update: dict[str, Any]) -> bool:
    """Put the old version back after the new one did not start."""
    with _one_at_a_time():
        folder = root / "update"
        current = _read_json(folder / "swap.json")
        if current.get("version") == update["version"]:
            _undo(root, current, reject=True)
            return True
        return _read_json(folder / "rejected.json").get("version") == update["version"]


def _prepare_newer_version(root: Path, app_dir: Path) -> bool:
    """Offer the version on GitHub when the installed one does not start."""
    if os.environ.get("PYLCSS_DISABLE_UPDATE_CHECK", "").strip().casefold() in _TRUE_VALUES:
        return False

    def updater(command: str, timeout: float | None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                str(root / "runtime" / "python" / "python.exe"), "-X", "utf8",
                str(app_dir / "pylcss" / "updater.py"), command,
            ],
            cwd=str(root), capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout, creationflags=CREATE_NO_WINDOW,
        )

    try:
        found = json.loads(updater("check", 60).stdout)
        latest = found["latest"]
        rejected = _read_json(root / "update" / "rejected.json").get("version")
        if not found["newer"] or latest == rejected or not _ask(
            f"PyLCSS {found['installed']} stopped while it was starting.\n\n"
            f"PyLCSS {latest} is available and may correct this. Install it now? "
            "This can take several minutes. PyLCSS starts when it is ready."
        ):
            return False
        done = updater("prepare", None)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return False
    if done.returncode != 0:
        _show_info(f"PyLCSS {latest} could not be installed.\n\n{done.stderr.strip()}")
    return done.returncode == 0


# -- Windows ---------------------------------------------------------------------
def _kernel32() -> Any:
    """The functions with their types, because a handle does not fit into an int."""
    types = ctypes.wintypes
    library = ctypes.WinDLL("kernel32", use_last_error=True)
    for name, result, arguments in (
        ("CreateMutexW", types.HANDLE, (ctypes.c_void_p, types.BOOL, types.LPCWSTR)),
        ("OpenMutexW", types.HANDLE, (types.DWORD, types.BOOL, types.LPCWSTR)),
        ("ReleaseMutex", types.BOOL, (types.HANDLE,)),
        ("OpenProcess", types.HANDLE, (types.DWORD, types.BOOL, types.DWORD)),
        ("WaitForSingleObject", types.DWORD, (types.HANDLE, types.DWORD)),
        ("CloseHandle", types.BOOL, (types.HANDLE,)),
    ):
        function = getattr(library, name)
        function.restype, function.argtypes = result, arguments
    return library


@contextmanager
def _one_at_a_time() -> Iterator[None]:
    """Let one launcher move files while a second one, just started, waits."""
    if sys.platform != "win32":
        yield
        return
    kernel32 = _kernel32()
    mutex = kernel32.CreateMutexW(None, False, "PyLCSS-Moving-Files")
    kernel32.WaitForSingleObject(mutex, PREDECESSOR_WAIT_MILLISECONDS)
    try:
        yield
    finally:
        kernel32.ReleaseMutex(mutex)
        kernel32.CloseHandle(mutex)


def _is_running() -> bool:
    """Whether a PyLCSS window is open, whose files must stay in place."""
    if sys.platform != "win32":
        return False
    kernel32 = _kernel32()
    mutex = kernel32.OpenMutexW(SYNCHRONIZE, False, RUNNING_MUTEX)
    if mutex:
        kernel32.CloseHandle(mutex)
    return bool(mutex)


def _wait_for_exit(process_id: int) -> None:
    """Wait for the PyLCSS that starts this launcher to install its update."""
    if sys.platform != "win32":
        return
    kernel32 = _kernel32()
    process = kernel32.OpenProcess(SYNCHRONIZE, False, process_id)
    if process:
        kernel32.WaitForSingleObject(process, PREDECESSOR_WAIT_MILLISECONDS)
        kernel32.CloseHandle(process)


# -- starting PyLCSS -------------------------------------------------------------
def _split_launcher_arguments(arguments: list[str]) -> tuple[list[str], int]:
    """Separate ``--wait-for PROCESS`` from the arguments of the application.

    The application starts in its own folder, so a file that was named relative
    to the current folder is passed on with its full path.
    """
    application_arguments: list[str] = []
    predecessor = 0
    remaining = iter(arguments)
    for argument in remaining:
        if argument == "--wait-for":
            number = next(remaining, "")
            predecessor = int(number) if number.isdecimal() else 0
        elif not argument.startswith("-") and (
            application_arguments[-1:] != ["--workspace"] and os.path.isfile(argument)
        ):
            application_arguments.append(os.path.abspath(argument))
        else:
            application_arguments.append(argument)
    return application_arguments, predecessor


def _close_splash() -> None:
    """Close PyInstaller's optional splash without requiring it in source mode."""
    try:
        import pyi_splash  # type: ignore[import-not-found]

        if pyi_splash.is_alive():
            pyi_splash.close()
    except (ImportError, RuntimeError):
        pass


def _create_startup_event() -> tuple[str, int] | None:
    """Create the event that the Qt process sets after showing its main window."""
    name = f"Local\\PyLCSS-Startup-{uuid.uuid4()}"
    create_event = ctypes.windll.kernel32.CreateEventW
    create_event.argtypes = [
        ctypes.c_void_p,
        ctypes.wintypes.BOOL,
        ctypes.wintypes.BOOL,
        ctypes.wintypes.LPCWSTR,
    ]
    create_event.restype = ctypes.wintypes.HANDLE
    handle = create_event(None, True, False, name)
    if not handle:
        return None
    return name, int(handle)


def _close_startup_event(handle: int) -> None:
    close_handle = ctypes.windll.kernel32.CloseHandle
    close_handle.argtypes = [ctypes.wintypes.HANDLE]
    close_handle.restype = ctypes.wintypes.BOOL
    close_handle(handle)


def _wait_for_application_ready(
    process: subprocess.Popen[Any], handle: int, milliseconds: int
) -> bool:
    """Keep the splash visible until Qt signals readiness, exits, or times out."""
    wait_for_single_object = ctypes.windll.kernel32.WaitForSingleObject
    wait_for_single_object.argtypes = [ctypes.wintypes.HANDLE, ctypes.wintypes.DWORD]
    wait_for_single_object.restype = ctypes.wintypes.DWORD
    started = time.monotonic()
    try:
        while (time.monotonic() - started) * 1000 < milliseconds:
            result = wait_for_single_object(handle, 100)
            if result == WAIT_OBJECT_0:
                return True
            if result == WAIT_FAILED or process.poll() is not None:
                break
        return False
    finally:
        _close_startup_event(handle)
        _close_splash()


def _start_application(
    root: Path, arguments: list[str], milliseconds: int
) -> tuple[subprocess.Popen[Any], bool]:
    """Start PyLCSS and tell whether its window appeared within the given time."""
    app_dir, pythonw, development_mode = _runtime_layout(root)
    environment = os.environ.copy()
    current_path = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = (
        str(app_dir) if not current_path else f"{app_dir}{os.pathsep}{current_path}"
    )
    environment["PYTHONNOUSERSITE"] = "1"
    if development_mode:
        environment["PYLCSS_PROJECT_ROOT"] = str(root)
    else:
        environment["PYLCSS_INSTALL_ROOT"] = str(root)

    startup_event = _create_startup_event()
    if startup_event is not None:
        environment[STARTUP_EVENT_ENV] = startup_event[0]
    try:
        process = subprocess.Popen(
            [str(pythonw), "-m", "pylcss.main", *arguments],
            cwd=str(app_dir),
            env=environment,
            creationflags=CREATE_NEW_PROCESS_GROUP,
            close_fds=True,
        )
    except OSError:
        if startup_event is not None:
            _close_startup_event(startup_event[1])
        raise
    if startup_event is None:
        _close_splash()
        return process, False
    return process, _wait_for_application_ready(process, startup_event[1], milliseconds)


def main() -> int:
    root = _installation_root()
    arguments, predecessor = _split_launcher_arguments(sys.argv[1:])
    if predecessor:
        _wait_for_exit(predecessor)
    repaired = False
    while True:
        update: dict[str, Any] = {}
        try:
            if not _runtime_layout(root)[2]:
                update = _install_update(root)
        except (OSError, KeyError, TypeError) as exc:
            _show_error(
                "An update could not be completed because files of PyLCSS are in "
                f"use.\n\nRestart the computer and start PyLCSS again.\n\n{exc}"
            )
            return 6

        app_dir, pythonw, development_mode = _runtime_layout(root)
        if not pythonw.is_file():
            _show_error(
                "The Python runtime of PyLCSS was not found.\n\n"
                "Repair or reinstall PyLCSS. If you run it from source, create the "
                ".venv of the repository and install the requirements."
            )
            return 2
        if not (app_dir / "pylcss" / "main.py").is_file():
            _show_error(
                "The PyLCSS application files are missing.\n\n"
                "Repair or reinstall PyLCSS."
            )
            return 3
        try:
            process, ready = _start_application(
                root, arguments,
                TRIAL_WAIT_MILLISECONDS if update else STARTUP_WAIT_MILLISECONDS,
            )
        except OSError as exc:
            _show_error(f"Windows could not start PyLCSS.\n\n{exc}")
            return 4

        exit_code = process.poll()
        if not exit_code:  # it runs, or the user has closed it already
            if update and (ready or exit_code == 0):
                _finish_update(root, update)
            return 0

        log_file = _user_data_root() / "logs" / "pylcss.log"
        log_hint = f"\n\nLog file:\n{log_file}" if log_file.is_file() else ""
        try:
            if update and _reject_update(root, update):
                _show_info(
                    f"PyLCSS {update['version']} did not start on this computer, so "
                    f"PyLCSS {update['replaces']} was put back.{log_hint}"
                )
                continue
        except OSError:
            continue  # the next round completes the exchange or says what to do
        if not repaired and not development_mode and _prepare_newer_version(root, app_dir):
            repaired = True
            continue
        _show_error(f"PyLCSS closed with an error (exit code {exit_code}).{log_hint}")
        return 5


if __name__ == "__main__":
    raise SystemExit(main())
