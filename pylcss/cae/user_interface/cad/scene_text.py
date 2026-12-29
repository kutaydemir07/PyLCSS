# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Text drawn by VTK inside the 3D view."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import vtk

from pylcss.translation import current_language
from pylcss.translation.shaping import visual_text

__all__ = ["scene_text", "use_scene_font"]

# The fonts inside VTK have Latin letters only. The first of these files that exists is used.
_FONT_FILES = {
    "ar": ("arial.ttf", "segoeui.ttf", "Arial.ttf", "DejaVuSans.ttf"),
    "zh_CN": ("msyh.ttc", "simhei.ttf", "PingFang.ttc", "NotoSansCJK-Regular.ttc"),
    "ja": ("YuGothM.ttc", "meiryo.ttc", "ヒラギノ角ゴシック W3.ttc", "NotoSansCJK-Regular.ttc"),
    "ko": ("malgun.ttf", "AppleSDGothicNeo.ttc", "NotoSansCJK-Regular.ttc"),
}
_FONT_FOLDERS = (
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
    Path("/System/Library/Fonts"),
    Path("/System/Library/Fonts/Supplemental"),
    Path("/usr/share/fonts/opentype/noto"),
    Path("/usr/share/fonts/truetype/dejavu"),
)


@lru_cache(maxsize=1)
def _font_file() -> str:
    names = _FONT_FILES.get(current_language(), ())
    files = (folder / name for name in names for folder in _FONT_FOLDERS)
    return next((str(file) for file in files if file.is_file()), "")


def scene_text(text: object) -> str:
    """*text* as VTK has to receive it."""
    return visual_text(str(text))


def use_scene_font(text_property) -> None:
    """Give a VTK text property a font that has the letters of the chosen language."""
    if _font_file():
        text_property.SetFontFamily(vtk.VTK_FONT_FILE)
        text_property.SetFontFile(_font_file())
    else:
        text_property.SetFontFamilyToArial()
