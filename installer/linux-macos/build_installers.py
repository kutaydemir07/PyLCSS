# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Build the setup files for Linux and macOS.

Both can be built on either system, because the setup file only holds PyLCSS, Python
and the setup program; the packages are downloaded during the installation::

    python -m pip install pillow==12.3.0
    python installer/linux-macos/build_installers.py

The results are ``PyLCSS-<version>-Linux-x86_64.run`` and ``PyLCSS-<version>-macOS-arm64.run``
in the main folder, with their SHA-256 values beside them.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "setup"))

from common import download  # noqa: E402
from program_files import version  # noqa: E402

BUILD = ROOT / "build" / "linux-macos-installer"
SYSTEMS = {
    # name in the text and in the file name, uname -s, uname -m
    "linux-x86_64": ("Linux on an x86-64 processor", "Linux-x86_64", "Linux", "x86_64"),
    "macos-arm64": ("macOS on a Mac with Apple silicon", "macOS-arm64", "Darwin", "arm64"),
}
# Never shipped, as in the Windows setup: what PyLCSS or Python wrote in a source folder.
_GENERATED = shutil.ignore_patterns(
    "__pycache__", "*.pyc", "*.pyo", "*.log", "*.h5", "*.hdf5", "*.pdf", "*.tmp", "*.temp",
    "*.cad.0x*", "settings.json", "generated_models", "data_surrogate")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=SYSTEMS, help="build the setup file for one system")
    parser.add_argument("--output", type=Path, default=ROOT, help="folder of the setup files")
    options = parser.parse_args()
    for system in [options.only] if options.only else SYSTEMS:
        target = build(system, options.output)
        print(f"Created {target} ({target.stat().st_size / 1e6:.0f} MB)")
    return 0


def build(system: str, output: Path) -> Path:
    downloads = json.loads((HERE / "setup" / "downloads.json").read_text(encoding="utf-8"))
    staging = BUILD / system
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)

    copy_application(staging / "app")
    shutil.copytree(HERE / "setup", staging / "setup", ignore=_GENERATED)
    (staging / "locks").mkdir()
    for lock in sorted((HERE / "locks").glob(f"{system}-*.txt")):
        if not lock.stat().st_size:
            raise SystemExit(f"{lock} is empty. Run update_locks.py.")
        shutil.copyfile(lock, staging / "locks" / lock.name)
    draw_icons(ROOT / "pylcss" / "user_interface" / "icon.png", staging / "setup")

    python = downloads["python"]
    archive = BUILD / "cache" / f"python-{python['build']}-{system}.tar.gz"
    download(python[system]["url"], archive, python[system]["sha256"])
    # Copy the verified runtime directly between archives. Extracting it on a Windows build
    # host would lose the executable bits and may turn python3's symbolic link into a copy.
    (staging / "python").mkdir()
    (staging / "python" / "BUILD").write_text(f"{python['version']}+{python['build']}\n", encoding="utf-8", newline="\n")
    for folder, texts in downloads["licenses"].items():
        for name, entry in texts.items():
            cached = BUILD / "cache" / folder / name
            download(entry["url"], cached, entry["sha256"])
            target = staging / "licenses" / folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cached, target)
    license_path = staging / "licenses" / "bundled" / f"Python-{python['version']}" / "LICENSE.cpython.txt"
    with tarfile.open(archive) as content:
        license_file = next(entry for entry in content if Path(entry.name).match("python/lib/python3.*/LICENSE.txt"))
        license_path.write_bytes(content.extractfile(license_file).read())

    payload = BUILD / f"{system}.tar.gz"
    pack(staging, payload, archive)
    description, name, kernel, machine = SYSTEMS[system]
    number = version(ROOT)
    target = output / f"PyLCSS-{number}-{name}.run"
    write_setup(target, payload, {
        "@VERSION@": number, "@SYSTEM@": description, "@FILE@": target.name,
        "@KERNEL@": kernel, "@MACHINE@": machine})
    return target


def copy_application(target: Path) -> None:
    """The files of the Windows setup without those that are only used there."""
    listed = json.loads((ROOT / "installer" / "windows" / "app-files.json").read_text(encoding="utf-8"))
    for name in listed["directories"]:
        shutil.copytree(ROOT / name, target / name, ignore=_GENERATED)
    copies = {name: name for name in listed["files"] if "-windows-" not in name} | listed["copies"]
    for name, source in copies.items():
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source, target / name)


def draw_icons(source: Path, target: Path) -> None:
    try:
        from PIL import Image
    except ImportError:
        raise SystemExit("Pillow is missing. Install it with: python -m pip install pillow==12.3.0") from None
    logo = Image.open(source).convert("RGBA")
    logo = logo.crop(logo.getchannel("A").getbbox() or (0, 0, *logo.size))
    square = Image.new("RGBA", (1024, 1024))
    logo.thumbnail((924, 924), Image.Resampling.LANCZOS)
    if max(logo.size) < 924:  # thumbnail only makes images smaller
        scale = 924 / max(logo.size)
        logo = logo.resize((round(logo.width * scale), round(logo.height * scale)), Image.Resampling.LANCZOS)
    square.alpha_composite(logo, ((1024 - logo.width) // 2, (1024 - logo.height) // 2))
    square.save(target / "PyLCSS.icns")
    square.resize((256, 256), Image.Resampling.LANCZOS).save(target / "pylcss-256.png")


def pack(folder: Path, target: Path, runtime: Path) -> None:
    built = int(time.time())

    def plain(entry: tarfile.TarInfo) -> tarfile.TarInfo:
        """Without the user of this computer, and executable only where a program needs it."""
        entry.uid = entry.gid = 0
        entry.uname = entry.gname = ""
        entry.mtime = built
        if entry.isfile():
            entry.mode = 0o755 if entry.name.startswith("python/") and entry.mode & 0o100 else 0o644
        return entry

    with (target.open("wb") as stream, gzip.GzipFile("", "wb", 9, stream, 0) as compressed,
          tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as archive):
        for path in sorted(folder.iterdir()):
            archive.add(path, path.name, filter=plain)
        with tarfile.open(runtime) as contents:
            for entry in contents:
                if entry.name in ("python", "python/BUILD"):
                    continue
                if not entry.name.startswith("python/") or ".." in Path(entry.name).parts:
                    raise ValueError(f"Unexpected runtime path: {entry.name}")
                archive.addfile(plain(entry), contents.extractfile(entry) if entry.isfile() else None)


def write_setup(target: Path, payload: Path, values: dict[str, str]) -> None:
    content = payload.read_bytes()
    header = (HERE / "header.sh").read_text(encoding="utf-8")
    for name, value in {**values, "@SHA256@": hashlib.sha256(content).hexdigest()}.items():
        header = header.replace(name, value)
    # The length of the text contains its own length, so the number has a fixed width.
    offset = len(header.replace("@OFFSET@", "0" * 8).encode()) + 1  # tail counts from 1
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(header.replace("@OFFSET@", f"{offset:08d}").encode() + content)
    target.chmod(0o755)
    checksum = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_name(target.name + ".sha256").write_text(f"{checksum}  {target.name}\n", encoding="ascii", newline="\n")


if __name__ == "__main__":
    raise SystemExit(main())
