# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The pages of the user guide. The text of each page is an HTML file in the folder ``pages``."""

from __future__ import annotations

import html
import re
from pathlib import Path

from pylcss import __version__
from pylcss.translation import tr, tr_c
from pylcss.user_interface.common.theme_manager import COLORS

FOLDER = Path(__file__).with_name("pages")

SECTIONS = {
    "Getting started": ("Start here", "Installation", "Projects and files", "Interface"),
    "CAE": (
        "Studies", "Geometry and materials", "Selecting faces", "Meshing", "Supports and loads",
        "Structural and thermal FEA", "Modal analysis", "Crash", "CFD", "Shape and size", "Topology optimization",
        "Generative design", "Lattices", "Units and solvers"),
    "MDAO": ("System model", "Solution space", "Optimization", "Sensitivity analysis", "Surrogates"),
    "Support": ("Trusted files", "Troubleshooting", "About"),
}
TITLES = tuple(title for titles in SECTIONS.values() for title in titles)

# Every heading, paragraph, list entry and table cell has an entry of its own in the catalog.
TEXT_BLOCK = re.compile(r"(<(h1|h2|h3|p|li|td|th|div)(?: [^>]*)?>)(.*?)(</\2>)", re.DOTALL)
_TAG = re.compile(r"<[^>]+>")
TITLE_CONTEXT = "user guide"


def title_text(title: str) -> str:
    """The title of a page or a section. "Support" is a boundary condition elsewhere."""
    return tr_c(TITLE_CONTEXT, title)


def page_file(title: str) -> Path:
    return FOLDER / (title.lower().replace(" ", "_") + ".html")


def _translated(title: str) -> str:
    text = page_file(title).read_text(encoding="utf-8")
    text = TEXT_BLOCK.sub(lambda block: block[1] + (title_text if block[2] == "h1" else tr)(block[3]) + block[4], text)
    return text.replace("{version}", __version__)


def page_html(title: str) -> str:
    """The page in the language and the colors of the program."""
    section = next(name for name, titles in SECTIONS.items() if title in titles)
    return (f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>{_style()}</style></head><body>'
            f'<div class="crumb">{title_text(section)}</div>{_translated(title)}</body></html>')


def page_text(title: str) -> str:
    """The words of the page, for the search."""
    return html.unescape(_TAG.sub(" ", _translated(title)))


def _style() -> str:
    colors = COLORS
    boxes = {"note": "focus", "tip": "success", "caution": "warn_text", "warn": "danger"}
    return f"""
body {{ color:{colors["text_main"]}; font-size:13px; line-height:1.65; }}
.crumb {{ color:{colors["text_dim"]}; font-size:12px; margin-bottom:4px; }}
h1 {{ font-size:22px; font-weight:600; margin:0 0 14px; }}
h2 {{ font-size:16px; font-weight:600; margin:24px 0 8px; }}
h3 {{ font-size:14px; font-weight:600; margin:16px 0 6px; }}
p {{ margin:6px 0 12px; }}
ul,ol {{ margin:6px 0 14px 22px; padding:0; }}
li {{ margin:4px 0; }}
b {{ font-weight:600; }}
code,pre,kbd {{ background:{colors["bg_input"]}; font-family:'Consolas','Courier New',monospace; font-size:12px; }}
code,kbd {{ padding:2px 6px; }}
pre {{ padding:10px 14px; white-space:pre-wrap; line-height:1.45; }}
table {{ border-collapse:collapse; width:100%; margin:12px 0 16px; }}
th {{ color:{colors["text_dim"]}; text-align:left; font-weight:600; }}
th,td {{ border:1px solid {colors["border"]}; padding:8px 10px; vertical-align:top; }}
a {{ color:{colors["focus"]}; }}
""" + "".join(
        f".{name} {{ background:{colors['bg_input']}; border-left:3px solid {colors[role]};"
        " padding:10px 14px; margin:14px 0; }\n"
        for name, role in boxes.items()
    )
