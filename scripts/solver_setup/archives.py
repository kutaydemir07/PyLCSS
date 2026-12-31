# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Unpack an archive into a folder that is replaced only once everything is unpacked."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

from . import paths


def unpack(archive: Path, folder: Path, *, extract=None) -> None:
    """Unpack beside *folder* and swap, so that it is always complete."""
    if not folder.resolve().is_relative_to(paths.install_root().resolve()):
        raise SystemExit(f"{folder} is outside {paths.install_root()}, so nothing was replaced.")
    unpacking = folder.with_name(folder.name + ".part")
    previous = folder.with_name(folder.name + ".old")
    for leftover in (unpacking, previous):
        shutil.rmtree(leftover, ignore_errors=True)
    print(f"  -> unpacking {archive.name} -> {folder}")
    unpacking.mkdir(parents=True)
    try:
        (extract or _extract)(archive, unpacking)
        if folder.exists():
            os.replace(folder, previous)
        os.replace(unpacking, folder)
    except (zipfile.BadZipFile, tarfile.TarError) as error:
        archive.unlink(missing_ok=True)
        raise SystemExit(f"{archive.name} is damaged and was deleted: {error}") from error
    except OSError as error:
        raise SystemExit(
            f"Could not unpack {archive.name}: {error}\n"
            "Close PyLCSS and all running solvers, check the free disk space "
            "and run the same command again.") from error
    finally:
        shutil.rmtree(unpacking, ignore_errors=True)
        if folder.exists():
            shutil.rmtree(previous, ignore_errors=True)


def _extract(archive: Path, folder: Path) -> None:
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as content:
            content.extractall(folder)
    elif archive.suffix == ".7z":
        _extract_7z(archive, folder)
    elif archive.suffix == ".AppImage":  # one executable file, nothing to unpack
        shutil.copy2(archive, folder / archive.name)
    elif archive.name.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")):
        with tarfile.open(archive) as content:
            content.extractall(folder, filter="data")
    else:
        raise SystemExit(f"{archive.name} has an unknown archive type.")


def _extract_7z(archive: Path, folder: Path) -> None:
    program = _seven_zip()
    if program is None:
        raise SystemExit(
            f"{archive.name} cannot be unpacked without 7-Zip. Install it from "
            "https://www.7-zip.org/ and run the same command again.")
    print(f"  -> using {program}")
    run = subprocess.run(
        [program, "x", str(archive), f"-o{folder}", "-y"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace")
    if run.returncode != 0:
        raise SystemExit(f"7-Zip could not unpack {archive.name}:\n{run.stdout}")


def _seven_zip() -> str | None:
    """The command of 7-Zip. Its setup on Windows does not add it to PATH."""
    places = [os.environ.get("PYLCSS_SEVEN_ZIP", "")]
    if platform.system() == "Windows":
        places += [r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"]
    for place in places:
        if place and Path(place).is_file():
            return place
    return shutil.which("7z") or shutil.which("7zz")
