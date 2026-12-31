# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Find the OpenFOAM programs and run them, alone or on several processor cores."""

from __future__ import annotations

import filecmp
import logging
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from ..base import SolverBackendError
from ..execution import resolve_executable, run_process

logger = logging.getLogger(__name__)

__all__ = [
    "REQUIRED_PROGRAMS", "failure_text", "missing_programs", "native_environment", "native_program", "native_tools",
    "parallel_issue", "physical_cores", "run_tool",
]

# What a study may start. Every one is part of the OpenCFD releases on Windows, Linux and macOS.
REQUIRED_PROGRAMS = (
    "blockMesh", "snappyHexMesh", "extrudeMesh", "checkMesh", "topoSet", "decomposePar", "reconstructPar",
    "potentialFoam", "simpleFoam", "pimpleFoam", "buoyantSimpleFoam", "buoyantPimpleFoam",
)
_SOURCE_EXEC = 'rc="$1"; shift; . "$rc" >/dev/null || true; exec "$@"'


def _version_key(path: Path) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", path.as_posix()))


def _is_wrapper(path: Path) -> bool:
    return os.name != "nt" and bool(re.fullmatch(r"openfoam\d*", path.name))


def _macos_app_bundle(path: Path) -> Path | None:
    if path.parts[-4:] == ("Contents", "Resources", "etc", "openfoam") and path.parents[3].suffix == ".app":
        return path.parents[3]
    return None


def _macos_volume(bundle: Path, *, mount: bool = False) -> Path | None:
    mounted = Path("/Volumes") / bundle.stem
    if (mounted / "etc/controlDict").is_file():
        return mounted
    volume_tool = bundle / "Contents/Resources/volume"
    if not mount or not volume_tool.is_file():
        return None
    try:
        subprocess.run([str(volume_tool), "-quiet", "mount"], capture_output=True, text=True, timeout=30, check=False)
        shown = subprocess.run([str(volume_tool), "-show-prefix"], capture_output=True, text=True, timeout=10, check=False)
        candidate = Path(shown.stdout.strip()) if shown.returncode == 0 and shown.stdout.strip() else mounted
    except (OSError, subprocess.SubprocessError):
        return None
    return candidate if (candidate / "etc/controlDict").is_file() else None


def _posix_candidates() -> list[str]:
    candidates: list[str] = ["blockMesh"]
    if sys.platform == "darwin":
        apps: list[Path] = []
        for parent in (Path("/Applications"), Path.home() / "Applications"):
            if parent.is_dir():
                apps.extend(p for p in parent.glob("OpenFOAM*.app/Contents/Resources/etc/openfoam") if p.is_file())
        candidates.extend(str(p) for p in sorted(apps, key=_version_key, reverse=True))
        wrappers: list[Path] = []
        for bin_dir in (Path("/opt/homebrew/bin"), Path("/usr/local/bin")):
            if bin_dir.is_dir():
                wrappers.extend(
                    p for p in bin_dir.glob("openfoam*")
                    if p.is_file() and re.fullmatch(r"openfoam\d*", p.name)
                )
        candidates.extend(str(p) for p in sorted(wrappers, key=_version_key, reverse=True))
        candidates.append("openfoam")
    elif sys.platform == "linux":
        bins: list[Path] = []
        for root, pattern in (
            (Path("/usr/lib/openfoam"), "openfoam*/platforms/*/bin/blockMesh"),
            (Path("/opt/OpenFOAM"), "OpenFOAM-*/platforms/*/bin/blockMesh"),
            (Path("/opt"), "openfoam*/platforms/*/bin/blockMesh"),
        ):
            if root.is_dir():
                bins.extend(p for p in root.glob(pattern) if p.is_file())
        candidates.extend(str(p) for p in sorted(bins, key=_version_key, reverse=True))
        usr_bin = Path("/usr/bin")
        if usr_bin.is_dir():
            wrappers = [
                p for p in usr_bin.glob("openfoam*")
                if p.is_file() and re.fullmatch(r"openfoam\d*", p.name)
            ]
            candidates.extend(str(p) for p in sorted(wrappers, key=_version_key, reverse=True))
    return candidates


def native_program() -> str | None:
    if os.name == "nt":
        candidates = [
            "external_solvers/openfoam/unpacked/platforms/win64MingwDPInt32Opt/bin/blockMesh.exe",
            "blockMesh",
        ]
    else:
        candidates = _posix_candidates()
    return resolve_executable(None, ("PYLCSS_OPENFOAM",), candidates)


def _project_root(program: Path, *, mount: bool = False) -> tuple[Path | None, Path | None]:
    binary = program.parent
    if binary.parent.parent.name == "platforms":
        root = binary.parent.parent.parent
        if (root / "etc/controlDict").is_file():
            return root, binary
    if _is_wrapper(program):
        root: Path | None = None
        bundle = _macos_app_bundle(program)
        if bundle is not None:
            root = _macos_volume(bundle, mount=mount)
        elif program.parent.name in {"etc", "share"} and (program.parent.parent / "etc/controlDict").is_file():
            root = program.parent.parent
        elif (Path("/usr/lib/openfoam") / program.name / "etc/controlDict").is_file():
            root = Path("/usr/lib/openfoam") / program.name
        elif mount:
            try:
                shown = subprocess.run([str(program), "-show-prefix"], capture_output=True, text=True, timeout=10, check=False)
                candidate = Path(shown.stdout.strip()) if shown.returncode == 0 and shown.stdout.strip() else None
                if candidate and (candidate / "etc/controlDict").is_file():
                    root = candidate
            except (OSError, subprocess.SubprocessError):
                root = None
        if root is not None:
            found = min(root.glob("platforms/*/bin/blockMesh"), default=None)
            return root, (found.parent if found else None)
    return None, None


def native_environment(*, mount: bool = False) -> dict[str, str]:
    """Provide the native OpenFOAM paths only to the child, never change the user's PATH."""
    program = native_program()
    if not program:
        return {}
    root, binary = _project_root(Path(program), mount=mount)
    if root is None:
        return {}
    env = {
        "WM_PROJECT_DIR": root.as_posix(),
        "FOAM_ETC": (root / "etc").as_posix(),
        "FOAM_TUTORIALS": (root / "tutorials").as_posix(),
    }
    if binary is not None:
        env["FOAM_APPBIN"] = binary.as_posix()
        env["FOAM_LIBBIN"] = binary.as_posix() if os.name == "nt" else (binary.parent / "lib").as_posix()
    return env


def native_tools(*, mount: bool = False) -> tuple[str, ...]:
    """Offer the programs of the active OpenFOAM build, including optional solvers."""
    binary = native_environment(mount=mount).get("FOAM_APPBIN")
    if not binary:
        return ()
    return tuple(sorted(p.stem for p in Path(binary).iterdir()
                        if p.is_file() and os.access(p, os.X_OK)
                        and p.suffix.lower() == (".exe" if os.name == "nt" else "")
                        and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_+-]*", p.stem)))


def missing_programs() -> list[str]:
    """The programs of :data:`REQUIRED_PROGRAMS` that the installation lacks."""
    found = set(native_tools())
    return [name for name in REQUIRED_PROGRAMS if name not in found]


def _windows_isolated_path(bin_dir: Path, *, include_mpi: bool = False) -> str:
    """Keep the MinGW runtime of OpenFOAM apart from DLLs of other programs on PATH, such as FreeFem++."""
    entries: list[str] = [str(bin_dir.resolve())]
    # The libraries of a full MSYS2 installation lie beside the OpenFOAM tree.
    for parent in bin_dir.parents:
        for sub in ("mingw64/bin", "ucrt64/bin", "usr/bin"):
            candidate = parent / sub
            if candidate.is_dir():
                entries.append(str(candidate.resolve()))
        if parent.name.lower() == "msys64":
            break
    if include_mpi and (starter := _mpiexec()):
        entries.append(str(Path(starter).parent))
    sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    for sys_dir in (sys_root / "System32", sys_root):
        if sys_dir.is_dir():
            entries.append(str(sys_dir))
    return os.pathsep.join(dict.fromkeys(entries))


# -- several processor cores ---------------------------------------------------------------
def physical_cores() -> int:
    try:
        import psutil

        return max(int(psutil.cpu_count(logical=False) or 1), 1)
    except (ImportError, OSError):
        return max((os.cpu_count() or 2) // 2, 1)


def _mpiexec() -> str | None:
    if os.name != "nt":
        return shutil.which("mpirun") or shutil.which("mpiexec")
    folders = (os.environ.get("MSMPI_BIN", ""), r"C:\Program Files\Microsoft MPI\Bin")
    return next((str(Path(folder) / "mpiexec.exe") for folder in folders
                 if folder and (Path(folder) / "mpiexec.exe").is_file()), None)


def _has_ms_mpi() -> bool:
    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    return (system / "msmpi.dll").is_file() and _mpiexec() is not None


def _match_message_library(bin_dir: Path) -> None:
    """Use the message library that fits this computer.

    OpenFOAM for Windows brings two: one for Microsoft MPI, and one without MPI that only runs on one core.
    With the first one no program starts unless Microsoft MPI is installed.
    """
    used = bin_dir / "libPstream.dll"
    wanted = bin_dir / ("libPstream.dll-msmpi" if _has_ms_mpi() else "libPstream.dll-dummy")
    if not wanted.is_file() or (used.is_file() and filecmp.cmp(used, wanted, shallow=False)):
        return
    try:
        shutil.copyfile(wanted, used)
    except OSError:
        logger.warning("Could not replace %s", used, exc_info=True)


def parallel_issue() -> str | None:
    """Why a run cannot use several processor cores, or None."""
    if os.name == "nt":
        if not _has_ms_mpi():
            return "Microsoft MPI is not installed, so OpenFOAM runs on one core."
        binary = native_environment().get("FOAM_APPBIN")
        if binary and not (Path(binary) / "libPstream.dll-msmpi").is_file():
            return "This OpenFOAM installation has no library for Microsoft MPI, so it runs on one core."
        return None
    return None if _mpiexec() or _posix_launcher(Path(native_program() or "")) else (
        "mpirun was not found, so OpenFOAM runs on one core.")


# -- running -------------------------------------------------------------------------------
def _posix_launcher(program: Path) -> list[str] | None:
    if os.name == "nt":
        return None
    if _is_wrapper(program):
        return [str(program), "--"]
    root, _binary = _project_root(program)
    if root is not None and (root / "etc/bashrc").is_file():
        return ["bash", "-c", _SOURCE_EXEC, "pylcss", str(root / "etc/bashrc")]
    return None


def failure_text(log: str) -> str:
    """The reason that an OpenFOAM program gave before it ended, without its banner and stack."""
    found = re.search(r"--> FOAM FATAL (?:IO )?ERROR:?(.*?)(?:\n\s*From |\nFOAM exiting|\nFOAM aborting|\Z)", log, re.S)
    if found:
        lines = [re.sub(r"\(openfoam-\d+[^)]*\)", "", line).strip() for line in found[1].splitlines()]
        return "\n".join(line for line in lines if line)[:1200]
    if re.search(r"Floating point exception|sigFpe|SIGFPE", log, re.I):
        return "The solution diverged: a value became infinite."
    return "\n".join(log.strip().splitlines()[-8:])[-1200:]


def run_tool(folder: Path, args: list[str], *, log: Path, timeout: float = 3600.0,
             cancel: Callable[[], bool] | None = None, processes: int = 1) -> str:
    """Run one program in the case *folder* and return the end of its log; SolverBackendError with its reason."""
    program = native_program()
    if not program:
        raise SolverBackendError("OpenFOAM was not found. Choose its blockMesh program under Solver programs.")
    environment, folders = native_environment(mount=True), []
    launcher = _posix_launcher(Path(program))
    bin_dir = Path(environment.get("FOAM_APPBIN") or Path(program).parent)
    command = list(args)
    if launcher is None:
        found = shutil.which(args[0], path=str(bin_dir)) or shutil.which(args[0])
        if not found:
            raise SolverBackendError(f"{args[0]} was not found. Check the OpenFOAM installation.")
        command[0] = found
    if processes > 1:
        starter = _mpiexec()
        if starter is None and launcher is None:
            raise SolverBackendError(parallel_issue() or "mpirun was not found.")
        command = [starter if launcher is None and starter else "mpirun",
                   "-n" if os.name == "nt" else "-np", str(processes), *command, "-parallel"]
    if launcher is not None:
        command, environment = [*launcher, *command], {}
    elif os.name == "nt":
        _match_message_library(bin_dir)
        environment["PATH"] = _windows_isolated_path(bin_dir, include_mpi=True)
    else:
        folders = [str(bin_dir)]
    done = run_process(command, folder, timeout, extra_path_dirs=folders, extra_env=environment, stdout_file=log,
                       cancel_callback=cancel, log_tail_bytes=32768)
    if done.returncode:
        raise SolverBackendError(f"{args[0]} stopped with an error.\n{failure_text(done.stdout)}")
    return done.stdout
