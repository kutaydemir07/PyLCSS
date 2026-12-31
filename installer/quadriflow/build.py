# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Build the QuadriFlow library, which covers the surface of a topology result with quads.

One computer builds it for all systems, because the Zig compiler brings the system libraries of each::

    python -m pip install ziglang==0.15.2
    python installer/quadriflow/build.py

The libraries and the license texts go to ``pylcss``, where they are committed: updates of PyLCSS
download the source archive of GitHub. Git must be installed, because it applies ``changes.patch``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "linux-macos" / "setup"))

from common import download  # noqa: E402

BUILD = ROOT / "build" / "quadriflow"
OUTPUT = ROOT / "pylcss/cae/design_studio/topology_optimization/geometry/cad_body/quadriflow"
QUADRIFLOW = "810b7a0967c35b0dc85b4464e3835e26a756c967"
SOURCES = {
    "quadriflow": (f"https://github.com/hjwdzh/QuadriFlow/archive/{QUADRIFLOW}.tar.gz",
                   "3b222d1b4f94889f64c4e970ce6b10e4147c69f2d36a1f0d4c94989bea5b58b0"),
    "eigen": ("https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz",
              "8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72"),
}
# File name, and what the compiler needs for that system. Each runs on that version of the system or a newer one.
SYSTEMS = {
    "windows-x86_64": ("quadriflow-windows-x86_64.dll", "x86_64-windows-gnu",
                       ["-DWIN32", "-D_USE_MATH_DEFINES", "-include", "intrin.h"]),
    "linux-x86_64": ("quadriflow-linux-x86_64.so", "x86_64-linux-gnu.2.28", []),
    "macos-arm64": ("quadriflow-macos-arm64.dylib", "aarch64-macos.11.0",
                    ["-Wl,-install_name,@rpath/quadriflow-macos-arm64.dylib"]),
}
# Without the programs, the file formats and the SAT solver, which PyLCSS does not use
UNITS = [f"src/{name}.cpp" for name in (
    "adjacent-matrix", "dedge", "hierarchy", "loader", "merge-vertex", "optimizer", "parametrizer",
    "parametrizer-flip", "parametrizer-int", "parametrizer-mesh", "parametrizer-scale", "parametrizer-sing",
    "subdivide")]
LEMON = "3rd/lemon-1.3.1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=SYSTEMS, help="build the library for one system")
    options = parser.parse_args()
    source, eigen = prepare()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    systems = [options.only] if options.only else list(SYSTEMS)
    with ThreadPoolExecutor(len(systems)) as pool:
        for target in pool.map(lambda system: build(system, source), systems):
            print(f"Created {target} ({target.stat().st_size / 1e6:.1f} MB)")
    write_licenses(source, eigen)
    return 0


def prepare() -> tuple[Path, Path]:
    """The folders with the changed source of QuadriFlow and with Eigen."""
    for name, (url, sha256) in SOURCES.items():
        archive = BUILD / "cache" / f"{name}.tar.gz"
        download(url, archive, sha256)
        shutil.rmtree(BUILD / name, ignore_errors=True)
        with tarfile.open(archive) as content:
            first = content.getmembers()[0].name.split("/")[0]
            content.extractall(BUILD / "unpacked", filter="data")
        (BUILD / "unpacked" / first).rename(BUILD / name)
    source = BUILD / "quadriflow"
    # Inside this repository, git would skip files that are not part of it.
    environment = {**os.environ, "GIT_CEILING_DIRECTORIES": str(BUILD)}
    changes = (HERE / "changes.patch").read_bytes().replace(b"\r\n", b"\n")
    subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], cwd=source, input=changes, env=environment, check=True)
    config = source / LEMON / "generated" / "lemon" / "config.h"
    config.parent.mkdir(parents=True)
    config.write_text('#define LEMON_VERSION "1.3.1"\n#define LEMON_HAVE_LONG_LONG 1\n', encoding="ascii")
    shutil.copy(HERE / "interface.cpp", source / "src")
    return source, BUILD / "eigen"


def build(system: str, source: Path) -> Path:
    name, machine, options = SYSTEMS[system]
    target = OUTPUT / name
    # The texts of the assertions contain the paths of the source files. Relative ones do not name this computer.
    # EIGEN_MPL2_ONLY stops the compiler at the parts of Eigen that have the LGPL.
    subprocess.run(
        [sys.executable, "-m", "ziglang", "c++", "-target", machine, "-shared", "-O3", "-std=c++14", "-s", "-w",
         "-fvisibility=hidden", "-DEIGEN_MPL2_ONLY", *options, "-Isrc", "-I3rd/pcg32", f"-I{LEMON}",
         f"-I{LEMON}/generated", "-I../eigen", *UNITS, f"{LEMON}/lemon/base.cc", "src/interface.cpp",
         "-o", str(target)],
        cwd=source, check=True, env={**os.environ, "ZIG_GLOBAL_CACHE_DIR": str(BUILD / "zig"),
                                     "ZIG_LOCAL_CACHE_DIR": str(BUILD / "zig")})
    for extra in OUTPUT.glob("*.lib"):  # only for programs that are linked to the library
        extra.unlink(missing_ok=True)
    if str(ROOT).encode() in target.read_bytes() or str(Path.home()).encode() in target.read_bytes():
        raise SystemExit(f"{target} contains the path of a folder of this computer.")
    return target


def write_licenses(source: Path, eigen: Path) -> None:
    texts = {
        f"QuadriFlow, commit {QUADRIFLOW}, changed by installer/quadriflow/changes.patch of PyLCSS\n"
        "https://github.com/hjwdzh/QuadriFlow": source / "LICENSE.txt",
        "LEMON 1.3.1, part of the source of QuadriFlow\nhttps://lemon.cs.elte.hu/": source / LEMON / "LICENSE",
        "Eigen 3.4.0, unchanged. The source is at\nhttps://gitlab.com/libeigen/eigen/-/tree/3.4.0": eigen / "COPYING.MPL2",
    }
    generator = (source / "3rd/pcg32/pcg32/pcg32.h").read_text(encoding="utf-8").split("*/")[0].strip("/* \n")
    parts = [f"{title}\n\n{path.read_text(encoding='utf-8').strip()}" for title, path in texts.items()]
    parts.append("pcg32, part of the source of QuadriFlow. The Apache License 2.0 is in THIRD_PARTY_LICENSES/common\n\n"
                 + "\n".join(line.strip().removeprefix("*").strip() for line in generator.splitlines()))
    line = "\n\n" + 80 * "=" + "\n\n"
    (OUTPUT / "LICENSES.txt").write_text(
        "The QuadriFlow library in this folder contains these programs.\n\n" + line.join(["", *parts]).lstrip() + "\n",
        encoding="utf-8", newline="\n")


if __name__ == "__main__":
    raise SystemExit(main())
