# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Save and load the systems of a model."""

from __future__ import annotations

from collections.abc import Sequence
from os import PathLike
from typing import Any

from pylcss.io_manager.project_io import atomic_json_dump, load_json_object

from .text_names import with_todays_keywords

FORMAT_VERSION = 1


def save_systems(
    systems: Sequence[dict[str, Any]],
    path: str | PathLike[str],
    *,
    product_name: str = "Product",
) -> None:
    """Check the systems and save them; an error leaves the old file as it was."""

    document = {
        "_copyright": "Copyright (c) 2026 Kutay Demir.",
        "_license": (
            "Licensed under the PolyForm Shield License 1.0.0. "
            "See LICENSE file for details."
        ),
        "format_version": FORMAT_VERSION,
        "product_name": product_name,
        "systems": list(systems),
    }
    document["systems"] = _validate_document(document)
    document["product_name"] = product_name.strip() or "Product"
    atomic_json_dump(document, path)


def load_systems(
    path: str | PathLike[str],
) -> tuple[str, list[dict[str, Any]]]:
    """Load and check a systems file without any widgets."""

    data = load_json_object(path, required_keys=("systems",))
    records = _validate_document(data)
    for record in records:
        if "text" in record:
            record["text"] = with_todays_keywords(record["text"])
    product_name = data.get("product_name", "Product")
    return product_name.strip() or "Product", records


def _validate_document(data: dict[str, Any]) -> list[dict[str, Any]]:
    version = data.get("format_version", 1)
    if version != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported system-model format {version!r}; expected {FORMAT_VERSION}."
        )
    product_name = data.get("product_name", "Product")
    if not isinstance(product_name, str):
        raise ValueError("'product_name' must be a string.")

    raw_systems = data["systems"]
    if not isinstance(raw_systems, list):
        raise ValueError("'systems' must be a list.")
    records: list[dict[str, Any]] = []
    names: set[str] = set()
    for index, system in enumerate(raw_systems):
        if not isinstance(system, dict):
            raise ValueError(f"System {index} must be an object.")
        name = system.get("name")
        session = system.get("graph")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"System {index} has no valid name.")
        normalized_name = name.strip()
        if normalized_name in names:
            raise ValueError(f"Duplicate system name: {normalized_name!r}.")
        if not isinstance(session, dict):
            raise ValueError(f"System {index} has no valid graph object.")
        names.add(normalized_name)
        record = {"name": normalized_name, "graph": session}
        text = system.get("text")
        if text is not None:
            if not isinstance(text, str):
                raise ValueError(f"The text of system {index} must be a string.")
            record["text"] = text
        records.append(record)
    return records


__all__ = ["FORMAT_VERSION", "load_systems", "save_systems"]
