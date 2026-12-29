# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Start PyLCSS from the application menu, and on Linux by opening its files."""

from __future__ import annotations

import os
from pathlib import Path
import plistlib
import shutil
import subprocess
from xml.sax.saxutils import escape

from common import LINUX
from program_files import version

# What a start by hand or from another environment could bring along.
_ENVIRONMENT = """\
unset PYTHONHOME PYTHONPATH QT_PLUGIN_PATH
export PYTHONNOUSERSITE=1
"""

_LINUX_START = """\
#!/bin/sh
# Start PyLCSS. Written by the PyLCSS setup.
root=$(dirname "$(readlink -f "$0")")
""" + _ENVIRONMENT + """\
# The 3D view needs X11, which Wayland desktops offer too.
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
# Where the keyboard library looks, also if setup had to add it (shared_libraries.py).
[ -d /usr/share/X11/xkb ] && export XKB_CONFIG_ROOT="${XKB_CONFIG_ROOT:-/usr/share/X11/xkb}"
[ -d /usr/share/X11/locale ] && export XLOCALEDIR="${XLOCALEDIR:-/usr/share/X11/locale}"

# PyLCSS starts in its own folder, so files are passed on with their full path.
previous=
for argument do
    shift
    case $argument in
        -* | /*) ;;
        *) [ "$previous" != --workspace ] && [ -f "$argument" ] && argument=$PWD/$argument ;;
    esac
    set -- "$@" "$argument"
    previous=$argument
done
cd "$root/app" || exit 1

started=$(date +%s)
"$root/runtime/python/bin/python3" -m pylcss.main "$@"
code=$?
if [ "$code" -ne 0 ] && [ $(($(date +%s) - started)) -lt 30 ] && [ ! -t 2 ]; then
    text="PyLCSS could not start. Details are in ${XDG_DATA_HOME:-$HOME/.local/share}/PyLCSS/logs, \\
or start $root/PyLCSS in a terminal."
    zenity --error --title PyLCSS --text "$text" 2>/dev/null ||
        kdialog --title PyLCSS --error "$text" 2>/dev/null ||
        xmessage "$text" 2>/dev/null
fi
exit "$code"
"""

_MACOS_START = """\
#!/bin/sh
# Start PyLCSS. Written by the PyLCSS setup.
root=@ROOT@
""" + _ENVIRONMENT + """\
cd "$root/app" || exit 1
exec "$root/runtime/python/bin/python3" -m pylcss.main "$@"
"""

# Extension, MIME type, name, the part that opens it
_FILE_TYPES = (
    ("pylcss", "application/x-pylcss-project", "PyLCSS project", None),
    ("study", "application/x-pylcss-study", "PyLCSS study", "cae"),
    ("caeproj", "application/x-pylcss-cae-project", "PyLCSS CAE project", "cae"),
)


def add(root: Path, payload: Path, workspaces: tuple[str, ...]) -> str:
    """Returns how the user starts PyLCSS."""
    if LINUX:
        return _add_to_linux(root, payload, workspaces)
    return _add_to_macos(root, payload)


def _write_program(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


# -- Linux -----------------------------------------------------------------------
def _add_to_linux(root: Path, payload: Path, workspaces: tuple[str, ...]) -> str:
    start = root / "PyLCSS"
    _write_program(start, _LINUX_START)
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    types = [kind for kind in _FILE_TYPES if kind[3] in (None, *workspaces)]

    icon = data / "icons" / "hicolor" / "256x256" / "apps" / "pylcss.png"
    icon.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(payload / "setup" / "pylcss-256.png", icon)
    menu = data / "applications" / "pylcss.desktop"
    menu.parent.mkdir(parents=True, exist_ok=True)
    menu.write_text(desktop_entry(start, types, workspaces), encoding="utf-8")
    mime = data / "mime" / "packages" / "pylcss.xml"
    mime.parent.mkdir(parents=True, exist_ok=True)
    mime.write_text(mime_types(types), encoding="utf-8")
    for command in (["update-mime-database", data / "mime"],
                    ["update-desktop-database", "-q", menu.parent],
                    ["gtk-update-icon-cache", "-q", "-t", "-f", data / "icons" / "hicolor"]):
        if shutil.which(command[0]):  # otherwise the desktop looks by itself
            subprocess.run([str(part) for part in command], capture_output=True, check=False)

    link = Path.home() / ".local" / "bin" / "pylcss"
    if link.is_symlink() or not link.exists():
        link.parent.mkdir(parents=True, exist_ok=True)
        link.unlink(missing_ok=True)
        link.symlink_to(start)
    return "Open it from the application menu, or run: pylcss" if shutil.which("pylcss") else (
        "Open it from the application menu.")


def desktop_entry(start: Path, types: list[tuple], workspaces: tuple[str, ...]) -> str:
    # The rules for Exec: quotes around the path, a backslash before four characters, twice
    # because the file itself uses backslashes too, and %% for a percent sign.
    path = str(start)
    for letter in ("\\", '"', "`", "$"):
        path = path.replace(letter, "\\\\" + ("\\\\" if letter == "\\" else letter))
    command = '"{}"'.format(path.replace("%", "%%"))
    lines = [
        "[Desktop Entry]",
        "Type=Application",
        "Name=PyLCSS",
        "Comment=Engineering design, simulation and optimization",
        f"Exec={command} %f",
        "Icon=pylcss",
        "Terminal=false",
        "Categories=Science;Engineering;",
        f"MimeType={''.join(kind[1] + ';' for kind in types)}",
        "StartupWMClass=main.py",  # what Qt takes from "python -m pylcss.main"
    ]
    if len(workspaces) > 1:
        lines.append("Actions=cae;mdao;")
        for name in ("cae", "mdao"):
            lines += ["", f"[Desktop Action {name}]", f"Name=PyLCSS {name.upper()}",
                      f"Exec={command} --workspace {name}"]
    return "\n".join(lines) + "\n"


def mime_types(types: list[tuple]) -> str:
    entries = "".join(
        f'  <mime-type type="{mime}">\n    <comment>{escape(name)}</comment>\n'
        f'    <glob pattern="*.{extension}"/>\n    <icon name="pylcss"/>\n  </mime-type>\n'
        for extension, mime, name, _part in types)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<mime-info xmlns="http://www.freedesktop.org/standards/shared-mime-info">\n{entries}</mime-info>\n')


# -- macOS -----------------------------------------------------------------------
def _add_to_macos(root: Path, payload: Path) -> str:
    """Write the application on this computer, where macOS does not ask for a signature.

    It is only the entry in Applications; PyLCSS itself stays in *root*.
    """
    application = Path.home() / "Applications" / "PyLCSS.app"
    shutil.rmtree(application, ignore_errors=True)
    contents = application / "Contents"
    quoted = "'" + str(root).replace("'", "'\\''") + "'"
    _write_program(contents / "MacOS" / "PyLCSS", _MACOS_START.replace("@ROOT@", quoted))
    (contents / "Resources").mkdir()
    shutil.copyfile(payload / "setup" / "PyLCSS.icns", contents / "Resources" / "PyLCSS.icns")
    number = version(payload / "app")
    with (contents / "Info.plist").open("wb") as stream:
        plistlib.dump({
            "CFBundleName": "PyLCSS",
            "CFBundleDisplayName": "PyLCSS",
            "CFBundleIdentifier": "io.github.kutaydemir07.pylcss",
            "CFBundleExecutable": "PyLCSS",
            "CFBundleIconFile": "PyLCSS",
            "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": number,
            "CFBundleVersion": number,
            "LSApplicationCategoryType": "public.app-category.graphics-design",
            "LSMinimumSystemVersion": "13.0",
            "NSHighResolutionCapable": True,
            "NSHumanReadableCopyright": "Copyright (c) 2026 Kutay Demir",
        }, stream)
    return f"Open it from {application.parent}, or with Spotlight."
