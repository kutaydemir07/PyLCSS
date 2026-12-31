# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Unpack the programs of the verified OpenFOAM release for Windows, without running its installer."""

import mmap
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

from .archives import unpack
from .downloads import matches

# The v2606 NSIS installer stores its MSYS2 filesystem as an uncompressed 7z payload.
_PAYLOAD_SHA256 = "66a22eb8f7d5397b81eee650636de64480982d91725acbab9a31a36eb53fb432"
_ROOT = "msys64/home/ofuser/OpenFOAM/OpenFOAM-v2606"


def unpack_mingw(installer: Path, dest: Path) -> None:
    with tempfile.TemporaryDirectory(dir=installer.parent) as tmp:
        archive = Path(tmp) / "OpenFOAM-v2606.7z"
        with installer.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            start = data.find(b"7z\xbc\xaf\x27\x1c")
            if start < 0 or start + 32 > len(data):
                raise SystemExit("OpenFOAM MinGW archive missing from the installer.")
            offset, length = struct.unpack_from("<QQ", data, start + 12)
            end = start + 32 + offset + length
            if end > len(data):
                raise SystemExit("Incomplete OpenFOAM MinGW archive.")
            archive.write_bytes(memoryview(data)[start:end])
        if not matches(archive, _PAYLOAD_SHA256):
            raise SystemExit("Unexpected OpenFOAM MinGW payload. Use the listed v2606 release.")
        unpack(archive, dest, extract=extract_runtime)


def extract_runtime(archive: Path, folder: Path) -> None:
    """Windows' own tar reads 7z archives. MSYS2 and the tutorials are left out."""
    system = Path(os.environ["SystemRoot"]) / "System32"
    tar = system / "tar.exe"
    if not tar.is_file():
        raise SystemExit("The Windows tar.exe utility is required to extract OpenFOAM.")
    parts = ["etc", "etc-mingw", "platforms", "META-INFO", "LICENSE.md", "README.md"]
    run = subprocess.run(
        [str(tar), "-xf", str(archive), "-C", str(folder), "--strip-components", "5",
         *(f"{_ROOT}/{part}" for part in parts)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW,
    )
    # On non-UTF8 Windows locales libarchive reports unrelated MSYS2 names even
    # when only the OpenFOAM subtree was selected. Fail on any other diagnostic.
    ignored = {"tar.exe: Archive entry has empty or unreadable filename ... skipping",
               "tar.exe: Error exit delayed from previous errors"}
    if run.returncode and (run.returncode != 1 or not run.stderr or set(run.stderr.splitlines()) - ignored):
        raise SystemExit(f"Could not unpack OpenFOAM.\n{run.stderr[-1800:]}")
    bin_dir = folder / "platforms/win64MingwDPInt32Opt/bin"
    required = (
        "blockMesh.exe", "snappyHexMesh.exe", "extrudeMesh.exe", "checkMesh.exe", "topoSet.exe", "decomposePar.exe",
        "reconstructPar.exe", "potentialFoam.exe", "simpleFoam.exe", "pimpleFoam.exe", "buoyantSimpleFoam.exe",
        "buoyantPimpleFoam.exe", "libOpenFOAM.dll", "libPstream.dll-dummy", "libPstream.dll-msmpi")
    if not all((folder / p).exists() for p in parts) or not all((bin_dir / p).is_file() for p in required):
        raise SystemExit("The extracted OpenFOAM runtime is incomplete.")
    if not (system / "msmpi.dll").is_file():
        # The official package provides a serial alternative to the default MPI DLL.
        shutil.copyfile(bin_dir / "libPstream.dll-dummy", bin_dir / "libPstream.dll")
