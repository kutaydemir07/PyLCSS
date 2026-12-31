# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Install PyLCSS on Linux or macOS for the user who runs this.

The setup file unpacks this program beside its own Python and PyLCSS (``header.sh``)
and starts it. The folder that it installs to has the layout of the Windows version:

* ``app``      PyLCSS, its examples and, in ``external_solvers``, the solvers
* ``runtime``  Python with the packages that PyLCSS needs
* ``install``  what is installed, and the logs

Running a setup file again adds parts, repairs the installation or updates it.
Solvers, projects and settings stay.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

PAYLOAD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAYLOAD / "setup"))

import desktop  # noqa: E402
import packages  # noqa: E402
import program_files  # noqa: E402
from common import LINUX, SetupError, Log, step  # noqa: E402

PARTS = {"both": ("mdao", "cae"), "cae": ("cae",), "mdao": ("mdao",)}
PROGRAMS = {
    "calculix": "CalculiX, required for generative design, FEA and shape or size optimization (GPL v2 or later, 20 MB)",
    "opencourant": "OpenCourant, for crash and impact (AGPL v3 or later, 335 MB)",
    "freecad": "FreeCAD, for drawing parametric parts (LGPL v2.1, 1 GB)",
}
if not LINUX:  # OpenCourant has no build for macOS, and FreeCAD has its own installer there.
    PROGRAMS = {"calculix": PROGRAMS["calculix"]}
# Gigabytes that the installation needs, temporary files included.
SPACE = {"both": 5.0, "cae": 4.0, "mdao": 3.0}
OLDEST_GLIBC, OLDEST_MACOS = (2, 34), (13, 0)


def default_folder() -> Path:
    """Without spaces, which not every solver accepts in its path."""
    return Path.home() / (".local/opt/PyLCSS" if LINUX else "Library/PyLCSS")


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="PyLCSS setup", description="Without options, setup asks what to install.")
    parser.add_argument("--folder", type=Path, default=default_folder(), help="default: %(default)s")
    parser.add_argument("--parts", choices=PARTS, help="what to install")
    parser.add_argument("--with", dest="programs", action="append", choices=PROGRAMS, metavar="PROGRAM",
                        help=f"also install a program for CAE: {', '.join(PROGRAMS)}. Can be repeated.")
    parser.add_argument("--accept-license", action="store_true", help="accept the license of PyLCSS")
    options = parser.parse_args()
    try:
        return run(options)
    except SetupError as error:
        print(f"\n{error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nSetup was cancelled. Run it again to continue.", file=sys.stderr)
        return 130


def run(options: argparse.Namespace) -> int:
    root = Path(os.path.abspath(options.folder.expanduser()))
    version = program_files.version(PAYLOAD / "app")
    check_system()
    program_files.check_folder(root)
    installed = program_files.receipt(root)
    before = f" It replaces PyLCSS {installed['version']}." if installed.get("version") else ""
    print(f"\nPyLCSS {version} will be installed in {root}.{before}")

    if not options.accept_license:
        ask_for_license()
    parts = options.parts or ask_for_parts(installed)
    chosen = set(options.programs or ())
    if "cae" in PARTS[parts]:
        present = packages.installed_programs(root)
        if options.programs is None and not options.parts:
            chosen = ask_for_programs(present)
        chosen |= present
    elif chosen:
        raise SetupError("CalculiX, OpenCourant and FreeCAD are only used by CAE.")
    check_space(root, SPACE[parts])
    program_files.check_not_running(root)

    kept = program_files.keep_edited_examples(root)
    log = Log(root)
    print(f"\nSetup downloads up to 700 MB of Python packages. Details are written to {log.path}.\n")
    with step("Copying PyLCSS"):
        program_files.copy(PAYLOAD, root)
    python = root / "runtime" / "python" / "bin" / "python3"
    with step("Downloading and installing the Python packages"):
        packages.install_python_packages(root, python, PAYLOAD / "locks", parts, log)
    failed = []
    if "cae" in PARTS[parts]:
        with step("Installing Gmsh"):
            packages.install_gmsh(root, python, PAYLOAD / "locks", log)
        for program in (name for name in PROGRAMS if name in chosen):
            try:
                with step(f"Installing {PROGRAMS[program].partition(',')[0]}"):
                    packages.install_program(program, root, python, PAYLOAD, log)
            except SetupError as error:  # PyLCSS works without it
                print(error, file=sys.stderr)
                failed.append(program)
    missing: list[str] = []
    if LINUX:
        with step("Checking the system libraries"):
            import shared_libraries

            missing = shared_libraries.complete(root, python, PAYLOAD, log)
    with step("Collecting the license texts"):
        packages.collect_licenses(root, python, PAYLOAD, log)
    if not missing:
        with step("Testing PyLCSS"):
            packages.test(root, python, PARTS[parts], log)
        if "cae" in PARTS[parts]:
            with step("Compiling the topology solver"):
                packages.compile_kernels(root, python, log)
    with step("Adding PyLCSS to the applications"):
        start = desktop.add(root, PAYLOAD, PARTS[parts])
    program_files.write_receipt(root, python, version, PARTS[parts])
    program_files.write_uninstaller(root, PAYLOAD)

    print(f"\nPyLCSS {version} is {'installed, but cannot start yet' if missing else 'installed'}.")
    print(shared_libraries.advice(missing) if missing else start)
    if kept:
        print(f"The examples that you changed were saved in {kept}.")
    if "cae" in PARTS[parts] and not LINUX:
        print("Crash studies need OpenCourant, which has no version for macOS.\n"
              "To draw parts in FreeCAD, install it in Applications: "
              "https://github.com/FreeCAD/FreeCAD/releases/latest")
    for program in failed:
        print(f"{program} was not installed. Run setup again to add it.")
    print(f"To remove PyLCSS, run: sh {program_files.quoted(root / 'uninstall.sh')}")
    return 1 if missing or failed else 0


# -- checks ----------------------------------------------------------------------
def check_system() -> None:
    if os.geteuid() == 0 and os.environ.get("SUDO_USER"):
        raise SetupError("Run setup without sudo. It installs PyLCSS for you alone and needs no administrator rights.")
    if LINUX:
        name, found = "glibc", platform.libc_ver()[1]
        oldest = OLDEST_GLIBC
        needed = "PyLCSS needs glibc 2.34 or later, as in Ubuntu 22.04, Debian 12, Fedora 35 or RHEL 9."
    else:
        name, found, oldest, needed = "macOS", platform.mac_ver()[0], OLDEST_MACOS, "PyLCSS needs macOS 13 or later."
    if tuple(int(number) for number in found.split(".")[:2] if number.isdigit()) < oldest[: found.count(".") + 1]:
        raise SetupError(f"{needed} This computer has {name} {found}.")


def check_space(root: Path, needed: float) -> None:
    parent = next(folder for folder in (root, *root.parents) if folder.exists())
    # An existing installation already has most of it.
    needed = needed if not (root / "runtime").exists() else 2.0
    free = shutil.disk_usage(parent).free / 1e9
    if free < needed:
        raise SetupError(f"PyLCSS needs {needed:.0f} GB of free disk space. {parent} has {free:.1f} GB.")


# -- questions -------------------------------------------------------------------
def ask(question: str) -> str:
    try:
        return input(question).strip().lower()
    except EOFError:
        raise SetupError("Setup cannot ask here. Use --accept-license and --parts, or see --help.") from None


def ask_for_license() -> None:
    texts = {"l": PAYLOAD / "app" / "LICENSE", "n": PAYLOAD / "app" / "NOTICE"}
    print("\nPyLCSS has the PolyForm Shield License 1.0.0. The software that it uses keeps its own licenses.")
    while True:
        answer = ask("Do you accept the license of PyLCSS? "
                     "[y = yes, n = no, l = show the license, t = show the third-party notices]: ")
        if answer in ("y", "yes"):
            return
        if answer in ("n", "no"):
            raise SetupError("PyLCSS was not installed.")
        if answer in ("l", "t"):
            show(texts["l" if answer == "l" else "n"])


def show(text: Path) -> None:
    if shutil.which("less") and sys.stdout.isatty():
        subprocess.run(["less", str(text)], check=False)
    else:
        print(text.read_text(encoding="utf-8"))


def ask_for_parts(installed: dict) -> str:
    before = set(installed.get("workspaces", ()))
    default = next((name for name, parts in PARTS.items() if set(parts) == before), "both")
    choices = {"1": "both", "2": "cae", "3": "mdao"}
    print("\nWhat do you want to install?\n"
          "  1  CAE and MDAO\n"
          "  2  CAE: CAD, simulation and generative design\n"
          "  3  MDAO: system modeling and optimization")
    number = next(key for key, name in choices.items() if name == default)
    while True:
        answer = ask(f"Number [{number}]: ") or number
        if answer in choices:
            return choices[answer]


def ask_for_programs(present: set[str]) -> set[str]:
    chosen = set()
    print("\nCAE can use these programs. Each has its own license. You can also add them later.")
    for name, description in PROGRAMS.items():
        if name in present:
            continue
        default = "y" if name == "calculix" else "n"
        answer = ask(f"  {description}? [{'Y/n' if default == 'y' else 'y/N'}]: ") or default
        if answer in ("y", "yes"):
            chosen.add(name)
    return chosen


if __name__ == "__main__":
    sys.exit(main())
