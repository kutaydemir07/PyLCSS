# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Python packages from PyPI, and the solvers.

Everything has a fixed version and SHA-256 value in ``locks``. CalculiX comes from
conda-forge, which has the same release for Linux and macOS as PyLCSS uses on Windows.
Gmsh is the build of its authors on PyPI. PyLCSS runs both as separate programs.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import tarfile

from common import SYSTEM, Log, SetupError, download

_CCX = "PYLCSS_CALCULIX_CCX"
_GMSH = "PYLCSS_GMSH_EXE"

_GMSH_START = """\
#!/bin/sh
# Run Gmsh with the Python of PyLCSS. Written by the PyLCSS setup.
folder=$(cd "$(dirname "$0")" && pwd -P)
exec "$folder/../../../runtime/python/bin/python3" -I "$folder/start_gmsh.py" "$@"
"""
_GMSH_SCRIPT = """\
# What the "gmsh" script in the package of Gmsh does, for a package outside the Python packages.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "package"))
import gmsh

gmsh.initialize(sys.argv, run=True)
gmsh.finalize()
"""


# -- Python packages -------------------------------------------------------------
def _pip(python: Path, *arguments: object) -> list:
    return [python, "-m", "pip", *arguments, "--disable-pip-version-check", "--no-input"]


def _normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def locked_names(lock: Path) -> set[str]:
    """The packages of a lock file: ``name==version`` or ``name @ address`` at the start of a line."""
    return {_normal(name) for name in re.findall(r"^([A-Za-z0-9][\w.-]*)(?:==| @ )", lock.read_text("utf-8"), re.M)}


def install_python_packages(root: Path, python: Path, locks: Path, parts: str, log: Log) -> None:
    lock = locks / f"{SYSTEM}-{parts}.txt"
    cache = root / "install" / "downloads"  # stays after a lost connection, so that a repeated setup goes on
    log.run(_pip(python, "install", "--only-binary=:all:", "--require-hashes", "--no-deps",
                 "--no-warn-script-location", "--root-user-action=ignore", "--timeout=120", "--retries=5",
                 "--cache-dir", cache, "--requirement", lock),
            "The Python packages could not be installed. Check the internet connection and the free disk "
            "space, then run setup again. It continues with what is already downloaded.")
    shutil.rmtree(cache, ignore_errors=True)
    listed = json.loads(log.run(_pip(python, "list", "--format=json"), "The Python packages could not be listed.")
                        .partition("\n")[0])
    # PyLCSS shows the parts whose packages it finds, so a removed part must not stay behind.
    extra = sorted({_normal(item["name"]) for item in listed} - locked_names(lock) - {"pip"})
    if extra:
        log.run(_pip(python, "uninstall", "--yes", "--root-user-action=ignore", *extra),
                "Python packages that are no longer needed could not be removed.")


# -- programs --------------------------------------------------------------------
def _solvers(root: Path) -> Path:
    return root / "app" / "external_solvers"


def installed_programs(root: Path) -> set[str]:
    """The programs that an earlier setup installed. They are kept, or updated."""
    try:
        known = json.loads((_solvers(root) / "solver_paths.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    names = {"calculix": _CCX, "opencourant": "PYLCSS_OPENCOURANT_STARTER", "freecad": "PYLCSS_FREECAD_EXE"}
    # A path outside of the folder is a program of the user.
    return {name for name, variable in names.items()
            if str(known.get(variable, "")).startswith("external_solvers/")
            and (root / "app" / known[variable]).is_file()}


def install_program(name: str, root: Path, python: Path, payload: Path, log: Log) -> None:
    if name == "calculix":
        _install_calculix(root, python, payload, log)
        return
    log.run([python, "-X", "utf8", root / "app" / "scripts" / "install_solvers.py", "--only", name],
            f"{name} was not installed.", PYTHONUNBUFFERED="1")


def _remember(root: Path, python: Path, variable: str, program: Path, log: Log) -> None:
    """Tell PyLCSS where the program is."""
    log.run([python, "-c", "import sys; sys.path.insert(0, sys.argv[1]); from solver_setup import paths; "
             "paths.write_paths({sys.argv[2]: sys.argv[3]})", root / "app" / "scripts", variable, program],
            f"The path of {program.name} could not be saved.")


def _is_current(folder: Path, lock: Path) -> bool:
    try:
        return (folder / "installed-from.txt").read_bytes() == lock.read_bytes()
    except OSError:
        return False


def install_gmsh(root: Path, python: Path, locks: Path, log: Log) -> None:
    folder, lock = _solvers(root) / "gmsh", locks / f"{SYSTEM}-gmsh.txt"
    program = folder / "gmsh"
    if not _is_current(folder, lock):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        prefix = folder / "part"
        log.run(_pip(python, "install", "--only-binary=:all:", "--require-hashes", "--no-deps", "--ignore-installed",
                     "--no-warn-script-location", "--root-user-action=ignore", "--no-cache-dir", "--prefix", prefix,
                     "--requirement", lock),
                "Gmsh could not be installed. Check the internet connection and run setup again.")
        # gmsh.py finds the library in the folder "lib" beside its own.
        (folder / "package").mkdir()
        shutil.move(next(prefix.glob("lib/python3*/site-packages/gmsh.py")), folder / "package")
        (folder / "lib").mkdir()
        for library in prefix.glob("lib/libgmsh*"):
            shutil.move(library, folder / "lib")
        for text in ("LICENSE.txt", "CREDITS.txt", "README.txt"):
            shutil.move(prefix / "share" / "doc" / "gmsh" / text, folder)
        shutil.rmtree(prefix)
        (folder / "start_gmsh.py").write_text(_GMSH_SCRIPT, encoding="utf-8")
        program.write_text(_GMSH_START, encoding="utf-8")
        program.chmod(0o755)
        shutil.copyfile(lock, folder / "installed-from.txt")
    _remember(root, python, _GMSH, program, log)


def _install_calculix(root: Path, python: Path, payload: Path, log: Log) -> None:
    folder, lock = _solvers(root) / "ccx", payload / "locks" / f"{SYSTEM}-calculix.txt"
    program = folder / "bin" / "ccx"
    if not _is_current(folder, lock):
        shutil.rmtree(folder, ignore_errors=True)
        cache = install_conda_packages(lock, folder, payload, log)
        copy_conda_licenses(cache, folder / "licenses")
        if not program.is_file():
            raise SetupError(f"CalculiX was not found in {folder}.")
        # It ends with an error code even after it has shown its version.
        if "Version" not in log.run([program, "-v"], "", check=False):
            raise SetupError(f"CalculiX does not start on this computer.\nDetails: {log.path}")
        shutil.copyfile(lock, folder / "installed-from.txt")
    _remember(root, python, _CCX, program, log)


# -- conda-forge -----------------------------------------------------------------
def install_conda_packages(lock: Path, folder: Path, payload: Path, log: Log) -> Path:
    """Unpack the packages of *lock* to *folder*. Returns the folder with their unpacked archives."""
    work = payload / "conda"
    micromamba = _micromamba(payload, work)
    log.run([micromamba, "create", "--yes", "--quiet", "--no-rc", "--root-prefix", work, "--prefix", folder, "--file", lock],
            "The packages from conda-forge could not be installed. Check the internet connection and run setup again.",
            HOME=str(work))  # otherwise it leaves lists of its folders with the user
    return work / "pkgs"


def _micromamba(payload: Path, work: Path) -> Path:
    """The program that unpacks the packages of conda-forge. It is deleted with the temporary folder."""
    program = work / "bin" / "micromamba"
    if not program.is_file():
        entry = json.loads((payload / "setup" / "downloads.json").read_text(encoding="utf-8"))["micromamba"][SYSTEM]
        archive = work / "micromamba.tar.bz2"
        download(entry["url"], archive, entry["sha256"])
        with tarfile.open(archive) as content:
            content.extract("bin/micromamba", work, filter="data")
        program.chmod(0o755)
    return program


def copy_conda_licenses(cache: Path, target: Path, packages: set[str] | None = None) -> None:
    # Newer versions of micromamba sort the packages into folders named by their address.
    for details in cache.glob("**/info/index.json"):
        name = json.loads(details.read_text(encoding="utf-8"))["name"]
        licenses = details.parent / "licenses"
        if licenses.is_dir() and (packages is None or name in packages):
            shutil.copytree(licenses, target / name, dirs_exist_ok=True)


# -- last steps ------------------------------------------------------------------
def collect_licenses(root: Path, python: Path, payload: Path, log: Log) -> None:
    target = root / "app" / "THIRD_PARTY_LICENSES"
    for name in ("common", "bundled"):
        shutil.rmtree(target / name, ignore_errors=True)
        shutil.copytree(payload / "licenses" / name, target / name)
    log.run([python, root / "app" / "scripts" / "export_third_party_licenses.py", "--output", target / "python-packages"],
            "The license texts of the Python packages could not be collected.")


def test(root: Path, python: Path, workspaces: tuple[str, ...], log: Log) -> None:
    log.run([python, "-X", "utf8", root / "app" / "pylcss" / "updater.py", "test", *workspaces],
            "PyLCSS does not start on this computer.")


def compile_kernels(root: Path, python: Path, log: Log) -> None:
    """Solve the smallest topology example once. Its code is compiled on the first run, which
    would make the first optimization of the user 16 seconds slower."""
    example = root / "app" / "data" / "cad_environment" / "topology_optimization" / "00_quick_cantilever.study"
    log.run([python, "-m", "pylcss.cae.cli", "run", example], "", check=False)
