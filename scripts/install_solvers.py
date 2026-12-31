# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Download and install the external programs that PyLCSS can run.

CalculiX (``ccx``), OpenCourant (``starter_*`` / ``engine_*``), OpenFOAM (``blockMesh``)
with Microsoft MPI (``mpiexec``, for several processor cores on Windows),
FreeCAD (``FreeCAD.exe``, for drawing parts) and Gmsh (the ``gmsh`` command, for
meshes) are separate programs, so ``requirements.txt`` does not contain them.
This script downloads the release archives of their projects, unpacks them under
``<repo>/external_solvers/<solver>``, and writes the matching environment
variables to ``<repo>/external_solvers/env.txt``.

Usage
-----
    python scripts/install_solvers.py                    # asks for each program
    python scripts/install_solvers.py --all              # everything
    python scripts/install_solvers.py --only ccx         # CalculiX only
    python scripts/install_solvers.py --only opencourant # OpenCourant only
    python scripts/install_solvers.py --only freecad     # FreeCAD only
    python scripts/install_solvers.py --only gmsh        # Gmsh only
    python scripts/install_solvers.py --only openfoam    # OpenFOAM only
    python scripts/install_solvers.py --only msmpi       # Microsoft MPI only (Windows)
    python scripts/install_solvers.py --list             # show the download addresses

PyLCSS reads the paths from ``external_solvers/solver_paths.json``, which this
script writes. These environment variables replace them:

    PYLCSS_CALCULIX_CCX             -> full path to ``ccx`` / ``ccx.exe``
    PYLCSS_OPENCOURANT_STARTER      -> full path to ``starter_*``
    PYLCSS_OPENCOURANT_ENGINE       -> full path to ``engine_*``
    PYLCSS_FREECAD_EXE              -> full path to ``FreeCAD.exe`` / ``FreeCAD`` / ``FreeCAD.AppImage``
    PYLCSS_GMSH_EXE                 -> full path to ``gmsh.exe`` / ``gmsh``
    PYLCSS_OPENFOAM                 -> full path to ``blockMesh.exe`` / ``blockMesh``

A working installation is only replaced with ``--force``. Every download is checked against its
fixed SHA-256 value before it is unpacked or started, also when the archive is
already on disk. After a failed or interrupted run, the next run does not
mistake the remains for a finished installation.

The releases listed here are the newest ones that PyLCSS was tested with. A
release that upstream has removed is replaced by the ``fallback`` of its entry.
An update of PyLCSS brings a new list and runs this script with
``--update-from``, so that installed solvers follow it.

To install another release than the one listed here, name both the archive and
its published hash:

    python scripts/install_solvers.py --only opencourant \\
        --url-override https://.../OpenCourant_win64.zip --sha256 <hash>
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

# The Python of the Windows setup does not look for modules beside a script. During an update,
# solver_setup of the installed version must not be found either.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from solver_setup import paths, programs  # noqa: E402
from solver_setup.notices import is_outdated  # noqa: E402
from solver_setup.releases import PURPOSES, SOLVERS, platform_name  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", action="append", choices=sorted(SOLVERS),
                        help="Install one program. Repeat the option for several.")
    parser.add_argument("--all", action="store_true", help="Install all programs without asking.")
    parser.add_argument("--force", action="store_true", help="Install again even if it is already installed.")
    parser.add_argument("--list", action="store_true", help="Show the download addresses and exit.")
    parser.add_argument("--url-override", help="Download from this address. Needs exactly one --only.")
    parser.add_argument("--sha256", help="SHA-256 value of the file at --url-override.")
    parser.add_argument("--update-from", type=Path, metavar="FOLDER", help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.update_from:
        return update_from(arguments.update_from)
    if arguments.url_override and len(arguments.only or ()) != 1:
        parser.error("--url-override needs exactly one --only.")
    if arguments.sha256 and not arguments.url_override:
        parser.error("--sha256 is only used with --url-override.")
    if arguments.list:
        show_list()
        return 0
    keys = list(dict.fromkeys(arguments.only or (SOLVERS if arguments.all else ask())))
    if not keys:
        print("Nothing selected.")
        return 0
    return install(keys, arguments.force, arguments.url_override, arguments.sha256)


def install(keys: list[str], force: bool, url: str | None, sha256: str | None) -> int:
    executables: dict[str, str] = {}
    failed = []
    for key in keys:
        print(f"\n=== Installing {key} ===")
        try:
            executables.update(programs.install(key, force, url, sha256))
        except SystemExit as error:  # the others may still work
            print(error, file=sys.stderr)
            failed.append(key)
    if executables:
        paths.write_paths(executables)
    else:
        print("Nothing installed.")
    if failed:
        print(f"Not installed: {', '.join(failed)}.", file=sys.stderr)
    return 1 if failed else 0


def show_list() -> None:
    system = platform_name()
    for key in sorted(SOLVERS):
        release = SOLVERS[key].get(system)
        if release is None:
            print(f"{key} [{system}] -> no download")
        else:
            print(f"{key} [{system}] -> {'manual: ' if programs.is_by_hand(release) else ''}{release.url}")


def ask() -> list[str]:
    """Ask for each program. An empty answer means no, because some downloads have several hundred MB."""
    print("Programs that PyLCSS can use. All of them are optional.\n")
    chosen = []
    for key, releases in SOLVERS.items():
        if platform_name() not in releases:
            print(f"  {key:12s} no download for {platform_name()}")
            continue
        print(f"  {key:12s} {PURPOSES[key]}")
        try:
            answer = input(f"  {'':12s} Install? [y/N]: ").strip().lower()
        except EOFError:
            answer = ""
        if answer in ("y", "yes"):
            chosen.append(key)
        print()
    if chosen:
        print("Will install:", ", ".join(chosen))
    return chosen


def update_from(installed: Path) -> int:
    """Install the solvers in *installed* that this list has other releases of.

    They go to the folder of this script, from where the update of PyLCSS moves
    them. Gmsh comes with the setup program and FreeCAD is a program of its own,
    so both are left alone, like a solver at a path that the user has set.
    """
    try:
        known = json.loads((installed / paths.config_file().name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    executables: dict[str, str] = {}
    failed = False
    for key in ("ccx", "opencourant", "openfoam"):
        release = SOLVERS[key].get(platform_name())
        path = Path(str(known.get(release.env_var, ""))) if release else Path()
        if path.is_absolute() and path.is_relative_to(installed):
            path = path.relative_to(installed.parent)
        if path.parts[:2] != (installed.name, key) or not is_outdated(key, installed / key):
            continue
        try:
            executables.update(programs.install(key, force=False))
        except SystemExit as error:  # the installed release stays in use
            print(error, file=sys.stderr)
            shutil.rmtree(paths.install_root() / key, ignore_errors=True)
            failed = True
    if executables:
        paths.config_file().write_text(json.dumps(known), encoding="utf-8")
        paths.write_paths(executables)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
