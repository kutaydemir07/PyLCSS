# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Install one program and find its executables."""

from __future__ import annotations

import dataclasses
import platform
import shutil
import urllib.parse
from pathlib import Path

from . import freecad, msmpi, paths
from .archives import unpack
from .downloads import DownloadError, download, matches
from .notices import is_outdated, print_license, write_notice
from .releases import COMPONENT_LICENSES, SOLVERS, Release, listed_urls, platform_name

# The user installs a program with such an address.
_BY_HAND = ("apt:", "brew:", "manual:")


def is_by_hand(release: Release) -> bool:
    return release.url.startswith(_BY_HAND)


def install(key: str, force: bool, url: str | None = None, sha256: str | None = None) -> dict[str, str]:
    """Install a program. Returns its executables by environment variable.

    *url* and *sha256* name another release than the listed one.
    """
    release = SOLVERS[key].get(platform_name())
    if release is None:
        raise SystemExit(f"There is no download of {key} for {platform_name()}.")
    if url:
        # The hash belongs to the listed release, and the file name decides how the archive is unpacked.
        name = Path(urllib.parse.unquote(urllib.parse.urlsplit(url).path)).name
        release = dataclasses.replace(
            release, url=url, archive=name or release.archive, sha256=sha256, fallback=None)
    while True:
        try:
            return _install_release(key, release, force)
        except DownloadError as error:
            if release.fallback is None:
                raise
            print(error)
            release = release.fallback
            print(f"[{release.name}] trying the second source.")


def _install_release(key: str, release: Release, force: bool) -> dict[str, str]:
    print_license(key, release)
    if is_by_hand(release):
        _print_instructions(release)
        return {}
    folder = paths.install_root() / key
    archive = folder / release.archive
    if key == "msmpi":
        return _install_message_library(key, release, archive, force)
    if archive.suffix == ".exe" and key != "openfoam":
        return _install_with_installer(key, release, archive, force)

    unpacked = folder / "unpacked"
    listed = release.url in listed_urls(key) and not is_outdated(key, folder)
    if listed and not force and release.executables(unpacked):
        print(f"[{release.name}] already installed in {unpacked}. Use --force to install it again.")
    else:
        _fetch(release, archive, force)
        if key == "openfoam":
            from .openfoam import unpack_mingw

            unpack_mingw(archive, unpacked)
        else:
            unpack(archive, unpacked)
        write_notice(key, release, folder)
    _remove_unused(key, unpacked, archive)
    if key == "gmsh" and platform.system() == "Windows":
        _fetch_gmsh_source(folder, force)
    return _executables(release, unpacked)


def _install_with_installer(key: str, release: Release, installer: Path, force: bool) -> dict[str, str]:
    """A Windows installer puts the program elsewhere, so look there first."""
    found = {} if force else freecad.find_installed(release)
    if found:
        print(f"[{release.name}] already installed: {found[release.env_var]}")
        return found
    # It runs with administrator rights, so it is checked again before every start.
    if release.sha256 is None:
        raise SystemExit(f"[{release.name}] an installer is only started if its SHA-256 value is "
                         "known. Add --sha256 <value>.")
    _fetch(release, installer, force)
    write_notice(key, release, installer.parent)
    return freecad.run_installer(release, installer)


def _install_message_library(key: str, release: Release, installer: Path, force: bool) -> dict[str, str]:
    if msmpi.is_installed() and not force:
        print(f"[{release.name}] already installed.")
        return {}
    _fetch(release, installer, force)
    write_notice(key, release, installer.parent)
    msmpi.run_installer(release, installer)
    installer.unlink(missing_ok=True)
    return {}


def _executables(release: Release, folder: Path) -> dict[str, str]:
    found = release.executables(folder)
    if not found:
        raise SystemExit(f"[{release.name}] {release.binary_glob} was not found in {folder}. The "
                         "archive may have a new folder structure.")
    for name, pattern in release.extra_globs.items():
        if name not in found:
            print(f"  ! {pattern} was not found, so {name} is not set")
    if platform.system() != "Windows":
        for path in map(Path, found.values()):
            path.chmod(path.stat().st_mode | 0o755)
    return found


def _fetch(release: Release, archive: Path, force: bool) -> None:
    """Provide the verified archive, from disk if a good copy is already there."""
    if archive.is_file() and not force:
        if release.sha256 is None or matches(archive, release.sha256):
            print(f"[{release.name}] {archive.name} is already downloaded")
            return
        print(f"[{release.name}] {archive.name} on disk does not match its SHA-256 value.")
    download(release.url, archive, release.sha256)


def _fetch_gmsh_source(folder: Path, force: bool) -> None:
    """Keep the complete source code of this version beside the Windows program."""
    legal = COMPONENT_LICENSES["gmsh"]
    source = folder / "source" / legal["source_archive"]
    if force or not source.is_file() or not matches(source, legal["source_sha256"]):
        download(legal["source_url"], source, legal["source_sha256"])


def _remove_unused(key: str, folder: Path, archive: Path) -> None:
    """Remove programs that PyLCSS does not use, and the archive that also holds them."""
    if key == "opencourant":  # its interface still has the launcher names of OpenRadioss
        unused = [path for path in folder.glob("*/*_gui") if path.is_dir()]
    elif key == "ccx":
        unused = [path for path in folder.rglob("*") if path.name.lower() == "tetgen.exe"]
    elif key == "openfoam":
        unused = []
    else:
        return
    for path in unused:
        shutil.rmtree(path) if path.is_dir() else path.unlink()
        print(f"  removed the unused program: {path.name}")
    archive.unlink(missing_ok=True)


def _print_instructions(release: Release) -> None:
    way, _, name = release.url.partition(":")
    print(f"[{release.name}] cannot be installed by this script on this platform.")
    if way == "apt":
        print(f"  Install it with your package manager, for example: sudo apt install {name}")
        print(f"  PyLCSS finds {release.binary_glob} if it is on PATH.")
    elif way == "brew":
        print(f"  Install it with Homebrew: brew install {name}")
        if release.name == "CalculiX":
            print("  CalculiX is not in the main Homebrew repository, so a third-party tap may be needed.")
    else:
        print(f"  {name}")
    print(f"  If PyLCSS does not find it, set {release.env_var} to its full path.")
