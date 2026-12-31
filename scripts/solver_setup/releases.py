# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The releases of the external programs, with their addresses, SHA-256 values and licenses."""

from __future__ import annotations

import platform
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Release:
    """A program for one platform. An address with ``apt:``, ``brew:`` or ``manual:`` tells the user what to do."""

    name: str
    url: str
    archive: str
    binary_glob: str  # glob pattern, relative to extraction root
    env_var: str
    sha256: str | None = None
    extra_globs: dict[str, str] = field(default_factory=dict)  # env_var -> glob
    source_url: str = ""  # where it differs from COMPONENT_LICENSES
    fallback: Release | None = None  # used when this download fails

    def executables(self, folder: Path) -> dict[str, str]:
        """The programs in *folder*, by environment variable. Empty without the main one."""
        found = {}
        for name, pattern in {self.env_var: self.binary_glob, **self.extra_globs}.items():
            first = min(folder.glob(pattern), default=None)
            if first is not None:
                found[name] = str(first)
        return found if self.env_var in found else {}


# Before raising a release, run tests/cae with it: later versions are not always
# compatible. Gmsh 5.0.0, for example, does not mesh curved shells as PyLCSS expects.
SOLVERS: dict[str, dict[str, Release]] = {
    "openfoam": {
        "Windows": Release(
            name="OpenFOAM v2606",
            url="https://dl.openfoam.com/source/v2606/OpenFOAM-v2606-windows-mingw.exe",
            archive="OpenFOAM-v2606-windows-mingw.exe",
            binary_glob="platforms/*/bin/blockMesh.exe",
            env_var="PYLCSS_OPENFOAM",
            sha256="020321d58b42e1d2ad0b616cdde17f92503608edd902388fb8c73e94e9cb1e25",
        ),
        "Linux": Release(
            name="OpenFOAM v2606",
            url="manual:see https://www.openfoam.com/download/openfoam-installation-on-linux",
            archive="", binary_glob="blockMesh", env_var="PYLCSS_OPENFOAM",
        ),
        "Darwin": Release(
            name="OpenFOAM v2606",
            url="brew:gerlero/openfoam/openfoam@2606",
            archive="", binary_glob="blockMesh", env_var="PYLCSS_OPENFOAM",
        ),
    },
    "msmpi": {
        # OpenFOAM needs it on Windows to use more than one processor core.
        # Address and SHA-256 value: winget-pkgs, manifests/m/Microsoft/msmpi/10.1.12498.52.
        "Windows": Release(
            name="Microsoft MPI 10.1.3",
            url="https://download.microsoft.com/download/7/2/7/72731ebb-b63c-4170-ade7-836966263a8f/msmpisetup.exe",
            archive="msmpisetup.exe",
            binary_glob="mpiexec.exe",
            env_var="MSMPI_BIN",
            sha256="47443829114d8d8670f77af98939fe876d33eceb35d0ce4e0e85efeec4d87213",
        ),
    },
    "ccx": {
        # dhondt.de has Windows builds of CalculiX. Its page lists only the latest
        # release, so an older file may disappear.
        #
        # 2.24 passes tests/cae too, but its ccx_i4_static.exe is built without
        # PaStiX, the solver for large models ("the PASTIX library is not
        # linked"), so it only steps in for 2.23. The builds at
        # github.com/calculix/CalculiX-Windows cannot be used: they write
        # exponents with three digits, which breaks the columns of the .frd file.
        "Windows": Release(
            name="CalculiX",
            url="https://www.dhondt.de/calculix_2.23_4win.zip",
            archive="calculix_2.23_4win.zip",
            # Use ccx_static.exe, which contains SPOOLES and PaStiX. The archive also has
            # ccx_dynamic.exe, which needs `mkl_rt.2.dll` of Intel MKL, and that file is not in the
            # archive.
            binary_glob="**/ccx_static.exe",
            env_var="PYLCSS_CALCULIX_CCX",
            sha256="87fc4e1721df37370ec67d0a244bb14f9bf804b0a95df49e2ae7369d30ec72e8",
            fallback=Release(
                name="CalculiX",
                url="https://www.dhondt.de/calculix_2.24_4win.zip",
                archive="calculix_2.24_4win.zip",
                binary_glob="**/ccx_i4_static.exe",
                env_var="PYLCSS_CALCULIX_CCX",
                sha256="8c22c627a2e134b988121a9028a4b0c20fa9aa834448c94040c5cefadee49905",
                source_url="https://www.dhondt.de/ccx_2.24.src.tar.bz2",
            ),
        ),
        # dhondt.de has only the source code for Linux and macOS.
        "Linux": Release(
            name="CalculiX",
            url="apt:calculix-ccx",
            archive="",
            binary_glob="ccx",
            env_var="PYLCSS_CALCULIX_CCX",
        ),
        "Darwin": Release(
            name="CalculiX",
            url="brew:calculix-ccx",
            archive="",
            binary_glob="ccx",
            env_var="PYLCSS_CALCULIX_CCX",
        ),
    },
    "opencourant": {
        # The stable OpenCourant release and the SHA-256 value that GitHub lists for it. License: GNU AGPLv3.
        "Windows": Release(
            name="OpenCourant",
            url=(
                "https://github.com/OpenCourant/OpenCourant/releases/download/"
                "latest-20261011/OpenCourant_win64.zip"
            ),
            archive="OpenCourant_win64.zip",
            binary_glob="**/starter_win64.exe",
            env_var="PYLCSS_OPENCOURANT_STARTER",
            sha256="6d0ea8b43b68aa12f0a2787b339384a554978cbb65a5d3dbaf1e40598f02e7e6",
            extra_globs={
                "PYLCSS_OPENCOURANT_ENGINE": "**/engine_win64.exe",
            },
        ),
        "Linux": Release(
            name="OpenCourant",
            url=(
                "https://github.com/OpenCourant/OpenCourant/releases/download/"
                "latest-20261011/OpenCourant_linux64.zip"
            ),
            archive="OpenCourant_linux64.zip",
            binary_glob="**/starter_linux64_gf",
            env_var="PYLCSS_OPENCOURANT_STARTER",
            sha256="6cb419677ca36d73acb96218cc0cf5e4f7d50494d9c7812ba27935e3c0f8ec94",
            extra_globs={
                "PYLCSS_OPENCOURANT_ENGINE": "**/engine_linux64_gf",
            },
        ),
        "Darwin": Release(
            name="OpenCourant",
            # There is no official macOS build.
            url="manual:see https://github.com/OpenCourant/OpenCourant#building-from-source",
            archive="",
            binary_glob="starter_*",
            env_var="PYLCSS_OPENCOURANT_STARTER",
        ),
    },
    "freecad": {
        # FreeCAD has the version in every file name. Use a stable release here, no weekly build.
        # The SHA-256 values come from the *-SHA256.txt files of the release.
        #
        # On Windows this is the installer, because the portable 7z needs 7-Zip, which few users have.
        # With 7-Zip installed, the portable build works too:
        #   python scripts/install_solvers.py --only freecad \
        #     --url-override https://github.com/FreeCAD/FreeCAD/releases/download/26.3/FreeCAD_26.3-Windows-x86_64.7z
        "Windows": Release(
            name="FreeCAD",
            url=(
                "https://github.com/FreeCAD/FreeCAD/releases/download/26.3/"
                "FreeCAD_26.3-Windows-x86_64-installer.exe"
            ),
            archive="FreeCAD_26.3-Windows-x86_64-installer.exe",
            binary_glob="**/bin/FreeCAD.exe",
            env_var="PYLCSS_FREECAD_EXE",
            sha256="c5d515f2c1266c986f0f4cb319ae6e6ace7ce83c4fd9d1fd5db3d5d41daecd0b",
            extra_globs={
                "PYLCSS_FREECAD_CMD": "**/bin/FreeCADCmd.exe",
                "PYLCSS_FREECAD_PYTHON": "**/bin/python.exe",
            },
        ),
        "Linux": Release(
            name="FreeCAD",
            url=(
                "https://github.com/FreeCAD/FreeCAD/releases/download/26.3/"
                "FreeCAD_26.3-Linux-x86_64.AppImage"
            ),
            archive="FreeCAD_26.3-Linux-x86_64.AppImage",
            # An AppImage is one executable file.
            binary_glob="*.AppImage",
            env_var="PYLCSS_FREECAD_EXE",
            sha256="e2028091b1e4168ce75f62f49e9a6694932f7865911a712efed1368ee96c39b2",
        ),
        "Darwin": Release(
            name="FreeCAD",
            url="manual:download https://github.com/FreeCAD/FreeCAD/releases/latest",
            archive="",
            binary_glob="FreeCAD.app/Contents/MacOS/FreeCAD",
            env_var="PYLCSS_FREECAD_EXE",
        ),
    },
    "gmsh": {
        # PyLCSS runs this program as a separate process and exchanges files with it. The Gmsh
        # Python module and library are not installed.
        "Windows": Release(
            name="Gmsh",
            url="https://gmsh.info/bin/Windows/gmsh-4.15.2-Windows64.zip",
            archive="gmsh-4.15.2-Windows64.zip",
            binary_glob="**/gmsh.exe",
            env_var="PYLCSS_GMSH_EXE",
            sha256="a8208b56aedee3434907a893e303422acacd9003140766e09f2abbc664ba7157",
        ),
        "Linux": Release(
            name="Gmsh", url="apt:gmsh", archive="",
            binary_glob="gmsh", env_var="PYLCSS_GMSH_EXE",
        ),
        "Darwin": Release(
            name="Gmsh", url="brew:gmsh", archive="",
            binary_glob="gmsh", env_var="PYLCSS_GMSH_EXE",
        ),
    },
}

COMPONENT_LICENSES: dict[str, dict[str, str]] = {
    "openfoam": {
        "license": "GNU General Public License version 3 or later",
        "license_url": "https://www.gnu.org/licenses/gpl-3.0.html",
        "source_url": "https://dl.openfoam.com/source/v2606/OpenFOAM-v2606.tgz",
    },
    "msmpi": {
        "license": "MIT License",
        "license_url": "https://github.com/microsoft/Microsoft-MPI/blob/master/LICENSE.txt",
        "source_url": "https://github.com/microsoft/Microsoft-MPI",
    },
    "ccx": {
        "license": "GNU General Public License version 2 (upstream notices allow version 2 or later)",
        "license_url": "https://www.calculix.de/",
        "source_url": "https://www.dhondt.de/ccx_2.23.src.tar.bz2",
    },
    "opencourant": {
        "license": "GNU Affero General Public License version 3 or later",
        "license_url": (
            "https://github.com/OpenCourant/OpenCourant/blob/main/LICENSE.md"
        ),
        "source_url": (
            "https://github.com/OpenCourant/OpenCourant"
        ),
    },
    "freecad": {
        "license": "GNU Lesser General Public License version 2.1",
        "license_url": "https://github.com/FreeCAD/FreeCAD/blob/26.3/LICENSE",
        "source_url": "https://github.com/FreeCAD/FreeCAD/tree/26.3",
    },
    "gmsh": {
        "version": "4.15.2",
        "license": "GNU General Public License version 2 or later, with the upstream Gmsh exception",
        "license_url": "https://gmsh.info/doc/texinfo/gmsh.html#License",
        "source_url": "https://gmsh.info/src/gmsh-4.15.2-source.tgz",
        "source_archive": "gmsh-4.15.2-source.tgz",
        "source_sha256": "be3f66f225d27ba9fa014f07e83169285da8a051b0e8ab7103d88066b39bdd3e",
    },
}

# What each program is for, as the question before an installation shows it.
PURPOSES: dict[str, str] = {
    "openfoam": "OpenFOAM: solver for flow (CFD) studies (203 MB)",
    "msmpi": "Microsoft MPI: lets OpenFOAM use several processor cores (8 MB, asks for administrator rights)",
    "ccx": "CalculiX: solver for FEA, generative design, shape and size optimization (10 MB)",
    "opencourant": "OpenCourant: explicit solver for crash and impact (335 MB)",
    "freecad": "FreeCAD: parametric CAD program (1 GB, with its own Windows installer)",
    "gmsh": "Gmsh: mesh generator (39 MB, and 18 MB of source code on Windows)",
}


def platform_name() -> str:
    name = platform.system()
    if name not in ("Windows", "Linux", "Darwin"):
        raise SystemExit(f"Unsupported platform: {name}")
    return name


def listed_urls(key: str) -> list[str]:
    """The address of the release for this platform and those that replace it."""
    urls, release = [], SOLVERS[key].get(platform_name())
    while release is not None:
        urls.append(release.url)
        release = release.fallback
    return urls
