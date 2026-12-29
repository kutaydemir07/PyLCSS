# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Dialogs that open and save the systems."""

from __future__ import annotations

import logging
from os import PathLike
from pathlib import Path
from typing import Any

from PySide6 import QtWidgets

from pylcss.mdao.system_modeling.persistence import load_systems, save_systems
from pylcss.mdao.system_modeling.system_description import describe
from pylcss.mdao.system_modeling.text_parser import text_errors
from pylcss.mdao.system_modeling.text_writer import render_text, revise_text
from pylcss.mdao.system_modeling.types import SystemRecord
from pylcss.translation import tr, tr_message, tr_n, tr_name
from pylcss.user_interface.common.code_question import ask_to_run_code
from pylcss.user_interface.common.file_saving import save_file

from .canvas import ModelGraph

logger = logging.getLogger(__name__)


def project_data(widget: Any) -> dict[str, Any]:
    """Return the product name and every system in the form that is saved."""
    manager = widget.system_manager
    return {
        "product_name": manager.product_name.text(),
        "systems": [_system_data(system) for system in manager.systems],
    }


def _system_data(system: SystemRecord) -> dict[str, Any]:
    """The blocks, and the text if it holds more than they do, such as comments."""
    data = {"name": system["name"], "graph": system["graph"].serialize_session()}
    if system.get("text"):
        described = describe(system["graph"])
        text = revise_text(system["text"], described)
        if text_errors(text):  # typed, or blocks that share a name and say so themselves
            text = system["text"]
        if text != render_text(described):
            data["text"] = text
    return data


def save_graph(widget: Any) -> str | None:
    """Ask for a file and save the systems there; returns its path if that worked."""
    product_name = widget.system_manager.product_name.text().strip() or "Product"
    path, _selected_filter = QtWidgets.QFileDialog.getSaveFileName(
        widget,
        tr("Save the systems to a file"),
        f"{product_name}.json",
        tr("Systems (*.json)"),
    )
    if not path:
        return None
    saved = save_file(widget, path, lambda path: save_graph_to_file(widget, path))
    return path if saved else None


def save_graph_to_file(widget: Any, path: str | PathLike[str]) -> None:
    widget.finish_typing()
    data = project_data(widget)
    save_systems(data["systems"], path, product_name=data["product_name"])


def choose_systems_file(parent: QtWidgets.QWidget) -> str | None:
    """Ask for a systems file to open."""
    path, _selected_filter = QtWidgets.QFileDialog.getOpenFileName(
        parent, tr("Open a systems file"), "", tr("Systems (*.json)")
    )
    return path or None


def open_graph(
    widget: Any, path: str | PathLike[str], *, trusted: bool = True
) -> bool | None:
    """Open a systems file and show a dialog if that fails.

    Returns whether its code may run, or ``None`` if nothing was opened. Before a
    file that is not ``trusted`` is opened, the person decides about its code.
    """
    try:
        product_name, records = load_systems(path)
        code = [] if trusted else _places_of_code(records)
        if code:
            run_code = ask_to_run_code(
                widget,
                "file",
                Path(path).name,
                code,
                without=tr("Without it you can look at the blocks."),
            )
            if run_code is None:
                return None
        else:
            run_code = True
        _replace_loaded_systems(widget.system_manager, product_name, records)
    except Exception as exc:
        logger.exception("Failed to load systems")
        QtWidgets.QMessageBox.critical(
            widget, tr("The file could not be read"), tr_message(exc)
        )
        return None
    return run_code


def _places_of_code(records: list[dict[str, Any]]) -> list[str]:
    """Say which blocks hold code, and which texts would bring some once they are corrected."""
    names = [
        str(node.get("name") or tr("without a name"))
        for record in records
        for node in record["graph"].get("nodes", {}).values()
        if str(node.get("custom", {}).get("code_content") or "").strip()
    ]
    texts = [
        tr("the text of the system {name}", name=tr_name(record['name']))
        for record in records
        if "function" in record.get("text", "").lower() and text_errors(record["text"])
    ]
    return [*([_listed_functions(names)] if names else []), *texts]


def _listed_functions(names: list[str]) -> str:
    shown = ", ".join(names[:6])
    if len(names) > 6:
        return tr("the functions {names} and {count} more", names=shown, count=len(names) - 6)
    return tr_n("the function {names}", "the functions {names}", len(names), names=shown)


def load_graph_from_file(widget: Any, path: str | PathLike[str]) -> None:
    product_name, records = load_systems(path)
    _replace_loaded_systems(widget.system_manager, product_name, records)


def _replace_loaded_systems(
    manager: Any, product_name: str, records: list[dict[str, Any]]
) -> None:
    """Prepare all systems before the ones on display are replaced."""

    prepared: list[SystemRecord] = []
    try:
        for record in records:
            graph = ModelGraph()
            try:
                graph.load(record["graph"])
            except Exception:
                graph.widget.deleteLater()
                raise
            prepared.append({**record, "graph": graph})
    except Exception:
        for system in prepared:
            system["graph"].widget.deleteLater()
        raise
    manager.replace_systems(prepared)
    manager.product_name.setText(product_name)


__all__ = [
    "choose_systems_file",
    "load_graph_from_file",
    "open_graph",
    "project_data",
    "save_graph",
    "save_graph_to_file",
]
