# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Write the files in ``locks``, which fix the version and SHA-256 value of every download.

Run it after a change of ``requirements*.txt`` or of the Windows lock files, whose
versions it takes over, or to move to newer builds from conda-forge. It needs ``uv`` and
``micromamba`` on PATH and works on every system::

    python installer/linux-macos/update_locks.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import tomllib
import urllib.parse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCKS = HERE / "locks"
PYTHON = "3.12"
PARTS = {"both": "requirements.txt", "cae": "requirements-cae.txt", "mdao": "requirements-mdao.txt"}
GMSH = "4.15.2"  # as in installer/windows/gmsh-tools.json
CALCULIX = "2.23"  # as in scripts/solver_setup/releases.py
# The libraries that setup adds on Linux when the system does not have them. Only the packages
# that contain them are listed, without the ones that they need in turn.
LIBRARIES = ("libxcb", "xcb-util", "xcb-util-cursor", "xcb-util-image", "xcb-util-keysyms", "xcb-util-renderutil",
             "xcb-util-wm", "libxkbcommon", "libglu", "libopengl", "libgomp", "xorg-libxft", "xorg-libxinerama",
             "xorg-libxcursor")
# PyPI has PyTorch for Linux only with 3 GB of CUDA libraries.
TORCH = "https://download.pytorch.org/whl/cpu/torch-{version}%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"

# uv name, conda name, oldest system, and the wheels that run on it, the preferred ones first
SYSTEMS = {
    "linux-x86_64": ("x86_64-manylinux_2_34", "linux-64", {"CONDA_OVERRIDE_GLIBC": "2.34"},
                     [rf"manylinux_2_{minor}_x86_64" for minor in range(34, 4, -1)]
                     + ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "any"]),
    "macos-arm64": ("aarch64-apple-darwin", "osx-arm64", {"CONDA_OVERRIDE_OSX": "13.0"},
                    [f"macosx_{major}_{minor}_{machine}"
                     for major, minors in ((13, 1), (12, 1), (11, 1), (10, 17)) for minor in reversed(range(minors))
                     for machine in ("arm64", "universal2")] + ["any"]),
}


def run(*command: object, **environment: str) -> str:
    done = subprocess.run([str(part) for part in command], cwd=ROOT, env={**os.environ, **environment},
                          stdout=subprocess.PIPE, text=True, check=True)
    return done.stdout


def python_lock(system: str, requirements: list[str], constraints: Path | None, title: str) -> str:
    """Resolve *requirements* and name one wheel for each package, as in the Windows lock files."""
    platform, _conda, _oldest, order = SYSTEMS[system]
    solved = tomllib.loads(subprocess.run(
        ["uv", "pip", "compile", "-", *(["-c", str(constraints)] if constraints else []), "--quiet",
         "--python-version", PYTHON, "--python-platform", platform, "--format", "pylock.toml"],
        input="\n".join(requirements), cwd=ROOT, env={**os.environ, "MACOSX_DEPLOYMENT_TARGET": "13.0"},
        stdout=subprocess.PIPE, text=True, check=True).stdout)
    lines = [f"# {title}", "# Written by installer/linux-macos/update_locks.py."]
    for package in sorted(solved["packages"], key=lambda item: item["name"]):
        if "archive" in package:
            archive = package["archive"]
            lines.append(f"{package['name']} @ {archive['url']} --hash=sha256:{archive['hashes']['sha256']}")
            continue
        wheel = min(package["wheels"], key=lambda item: _rank(_file_name(item), order))
        if _rank(_file_name(wheel), order) == (len(order), 0):
            raise SystemExit(f"{package['name']} {package['version']} has no wheel for {system}.")
        lines.append(f"{package['name']}=={package['version']} --hash=sha256:{wheel['hashes']['sha256']}")
    return "\n".join(lines) + "\n"


def _file_name(wheel: dict) -> str:
    return wheel.get("name") or urllib.parse.unquote(wheel["url"].rpartition("/")[2])


def _rank(name: str, order: list[str]) -> tuple[int, int]:
    """How well a wheel fits, 0 being best: pip prefers a newer platform, then a newer Python."""
    python, abi, platform = name.removesuffix(".whl").split("-")[-3:]
    pythons = [int(minor or 0) for minor in re.findall(r"(?:cp|py)3(\d*)", python)]
    fits = (("cp312" in python and abi in ("cp312", "none", "abi3"))
            or (abi == "abi3" and min(pythons, default=99) <= 12) or (abi == "none" and "py3" in python))
    places = [order.index(item) for item in platform.split(".") if item in order]
    return (min(places), 12 - max(pythons)) if fits and places else (len(order), 0)


def conda_lock(system: str, specs: list[str], title: str, only: tuple[str, ...] | None = None) -> str:
    _platform, platform, oldest, _order = SYSTEMS[system]
    solved = json.loads(run(
        "micromamba", "create", "--yes", "--dry-run", "--json", "--no-rc", "--platform", platform,
        "--name", "pylcss-lock", "--override-channels", "--channel", "conda-forge", *specs, **oldest))
    lines = [f"# {title}", "# Written by installer/linux-macos/update_locks.py.", "@EXPLICIT"]
    lines += [f"{item['url']}#sha256:{item['sha256']}" for item in solved["actions"]["LINK"]
              if only is None or item["name"] in only]
    return "\n".join(lines) + "\n"


def requirements_of(name: str, system: str) -> list[str]:
    """The lines of a requirements file, with those of the files that it includes."""
    lines = []
    for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
        if line.startswith("-r "):
            lines += requirements_of(line[3:].strip(), system)
        elif system == "linux-x86_64" and (torch := re.fullmatch(r"torch==([\d.]+)", line.strip())):
            lines.append(f"torch @ {TORCH.format(version=torch[1])}")
        elif line.strip() and not line.startswith("#"):
            lines.append(line)
    return list(dict.fromkeys(lines))


def main() -> None:
    windows = (ROOT / "requirements-windows-py312.lock").read_text(encoding="utf-8")
    versions = LOCKS / "versions.tmp"
    versions.write_text("\n".join(re.findall(r"^(?!torch==)[\w.-]+==\S+", windows, re.M)), encoding="utf-8")
    try:
        for system in SYSTEMS:
            for parts, requirements in PARTS.items():
                text = python_lock(system, requirements_of(requirements, system), versions,
                                   f"Python {PYTHON} packages of PyLCSS for {system}: {parts}")
                (LOCKS / f"{system}-{parts}.txt").write_text(text, encoding="utf-8")
            (LOCKS / f"{system}-gmsh.txt").write_text(
                python_lock(system, [f"gmsh=={GMSH}"], None, f"Gmsh for {system}"), encoding="utf-8")
            (LOCKS / f"{system}-calculix.txt").write_text(
                conda_lock(system, [f"calculix={CALCULIX}", "libblas=*=*openblas"],
                           f"CalculiX and the libraries that it needs for {system}, from conda-forge"), encoding="utf-8")
        (LOCKS / "linux-x86_64-libraries.txt").write_text(
            conda_lock("linux-x86_64", list(LIBRARIES), "Libraries for Qt and Gmsh that a Linux system may lack, "
                       "from conda-forge", LIBRARIES), encoding="utf-8")
    finally:
        versions.unlink()


if __name__ == "__main__":
    main()
