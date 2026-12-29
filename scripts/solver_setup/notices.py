# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The license notice beside each program, which also says which release is installed."""

from __future__ import annotations

from pathlib import Path

from .releases import COMPONENT_LICENSES, Release, listed_urls

_NAME = "PYLCSS-THIRD-PARTY-NOTICE.txt"
_ARTIFACT_LINE = "Downloaded artifact: "
_CHOSEN = " (chosen with --url-override)"


def print_license(key: str, release: Release) -> None:
    legal = COMPONENT_LICENSES[key]
    print(f"[{release.name}] third-party software, not covered by the PyLCSS license.")
    print(f"  License: {legal['license']}")
    print(f"  Terms:   {legal['license_url']}")
    print(f"  Source:  {release.source_url or legal['source_url']}")


def write_notice(key: str, release: Release, folder: Path) -> None:
    legal = COMPONENT_LICENSES[key]
    lines = [
        f"{release.name}: third-party component",
        "",
        "This component is not covered by the PyLCSS license.",
        f"License: {legal['license']}",
        f"License terms: {legal['license_url']}",
        f"Corresponding source: {release.source_url or legal['source_url']}",
        f"{_ARTIFACT_LINE}{release.url}{'' if release.url in listed_urls(key) else _CHOSEN}",
        "",
        "Preserve this notice and all notices included by the upstream",
        "publisher if you redistribute the component.",
    ]
    if key == "gmsh":
        lines += [
            f"Version: {legal['version']}",
            "PyLCSS runs the unmodified Gmsh program as a separate process",
            "and exchanges CAD and mesh files with it. No Gmsh library",
            "or Python API is linked into the application.",
            "",
            "The upstream LICENSE.txt, CREDITS.txt, and other notices",
            "are in the same folder as the program.",
            f"Complete corresponding source: source/{legal['source_archive']}",
            f"Source URL: {legal['source_url']}",
            f"Source SHA-256: {legal['source_sha256']}",
        ]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / _NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")


def is_outdated(key: str, folder: Path) -> bool:
    """Whether *folder* has a release of an earlier list, not one that the user chose."""
    try:
        notice = (folder / _NAME).read_text(encoding="utf-8")
    except OSError:
        return False
    artifact = notice.partition(_ARTIFACT_LINE)[2].partition("\n")[0].strip()
    return bool(artifact) and not artifact.endswith(_CHOSEN) and artifact not in listed_urls(key)
