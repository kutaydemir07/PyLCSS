# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Add the libraries that Qt and Gmsh need and that not every Linux desktop has.

Ubuntu, for example, does not install ``libxcb-cursor.so.0``, without which no Qt window
opens. The missing ones are copied from conda-forge into the folder where Qt or Gmsh look
first, so setup needs no administrator rights and the system stays as it is. Libraries that
belong to the graphics driver or to X11 itself have to come from the system.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess

from common import SYSTEM, Log
from packages import copy_conda_licenses, install_conda_packages

# Part of a package below, but every desktop with X11 has it, and the graphics driver uses it too.
_ONLY_FROM_SYSTEM = {"libxcb.so.1"}
# This library uses the private data of the other one, so Qt crashes with two versions of them.
_TOGETHER = {"libxkbcommon-x11.so.0": "libxkbcommon.so.0"}
_ADVICE = {
    "apt-get": "sudo apt install libegl1 libgl1 libopengl0 libfontconfig1 libxkbcommon0 libdbus-1-3 "
               "libx11-xcb1 libxcb1 libxrender1 libxext6 libsm6 libxi6",
    "dnf": "sudo dnf install mesa-libEGL mesa-libGL libglvnd-opengl fontconfig libxkbcommon dbus-libs "
           "libX11-xcb libxcb libXrender libXext libSM libXi",
    "pacman": "sudo pacman -S --needed libglvnd mesa fontconfig libxkbcommon dbus libx11 libxcb libxrender libxext libsm libxi",
    "zypper": "sudo zypper install Mesa-libEGL1 Mesa-libGL1 libglvnd fontconfig libxkbcommon0 libdbus-1-3 "
              "libX11-xcb1 libxcb1 libXrender1 libXext6 libSM6 libXi6",
}


def complete(root: Path, python: Path, payload: Path, log: Log) -> list[str]:
    """Copy missing libraries. Returns the names of those that only the system can provide."""
    packages = next((python.parents[1] / "lib").glob("python3.*")) / "site-packages"
    qt = packages / "PySide6"
    # The programs that need libraries, and the folder in which they look first
    groups = [
        ([*qt.glob("*.abi3.so"), *qt.glob("Qt/plugins/platforms/libqxcb.so"), *qt.glob("Qt/plugins/xcbglintegrations/*.so")],
         qt / "Qt" / "lib"),
        ([*packages.glob("vtkmodules/*.so")], packages / "vtk.libs"),
        ([*packages.glob("OCP/*.so")], packages / "cadquery_ocp.libs"),
        ([*root.glob("app/external_solvers/gmsh/lib/libgmsh.so*")], root / "app" / "external_solvers" / "gmsh" / "lib"),
    ]
    lock = payload / "locks" / f"{SYSTEM}-libraries.txt"
    source = payload / "libraries"
    cache = None
    copied: set[str] = set()
    still: set[str] = set()
    for files, folder in groups:
        missing = missing_libraries(files, log)
        while missing:
            if cache is None:
                cache = install_conda_packages(lock, source, payload, log)
            found = [name for name in missing - _ONLY_FROM_SYSTEM if (source / "lib" / name).is_file()]
            for name in [*found, *(_TOGETHER[name] for name in found if name in _TOGETHER)]:
                shutil.copyfile(source / "lib" / name, folder / name)
                copied.add(name)
            before, missing = missing, missing_libraries(files, log)
            if missing == before or not found:
                break
        still |= missing
    if cache is not None:
        owners = {json.loads(record.read_text(encoding="utf-8"))["name"]
                  for record in (source / "conda-meta").glob("*.json")
                  if copied & {Path(name).name for name in json.loads(record.read_text(encoding="utf-8"))["files"]}}
        copy_conda_licenses(cache, root / "app" / "THIRD_PARTY_LICENSES" / "libraries", owners)
    log.write(f"\nadded libraries: {sorted(copied)}\nmissing libraries: {sorted(still)}\n")
    return sorted(still)


def missing_libraries(files: list[Path], log: Log) -> set[str]:
    if not files:
        return set()
    found = subprocess.run(["ldd", *map(str, files)], capture_output=True, text=True, errors="replace",
                           env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}, check=False)
    return set(re.findall(r"^\s*(\S+) => not found", found.stdout, re.MULTILINE))


def advice(missing: list[str]) -> str:
    text = f"This system lacks: {', '.join(missing)}."
    for manager, command in _ADVICE.items():
        if shutil.which(manager):
            return f"{text}\nInstall them with this command, then run setup again:\n\n    {command}\n"
    return f"{text}\nInstall the packages of your distribution that contain them, then run setup again."
