# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""How the reports of the analysis pages write names, units and limits."""

from __future__ import annotations

from collections.abc import Mapping
from html import escape
from typing import Any

from pylcss.user_interface.common.text_utils import format_html
from pylcss.user_interface.report import Html, printed_number, typeset

from .name_column import says_more

__all__ = ["labelled_name", "limit_number", "printed_name", "printed_unit", "with_unit"]


def printed_name(item: Mapping[str, Any]) -> Html:
    """Name of a variable or output, with its subscript as on the plots."""
    return Html(format_html(str(item.get("display_name") or item["name"])))


def labelled_name(item: Mapping[str, Any]) -> Html:
    """The name, and what the block of the variable is called if that says more."""
    name, label = printed_name(item), str(item.get("label") or "")
    return Html(f"{name} ({escape(label)})") if says_more(label, item["name"]) else name


def printed_unit(item: Mapping[str, Any], empty: str = "\u2014") -> str:
    """Unit of a variable or output, or *empty* if it has none."""
    unit = str(item.get("unit") or "-")
    return empty if unit == "-" else typeset(unit)


def limit_number(value: float) -> str:
    """A limit that someone designs to, or "\u2014" where there is none."""
    return printed_number(float(value), digits=6)


def with_unit(item: Mapping[str, Any], value: float, *, digits: int = 5) -> str:
    """The value of a variable or output with its unit."""
    return printed_number(float(value), printed_unit(item, ""), digits=digits)
