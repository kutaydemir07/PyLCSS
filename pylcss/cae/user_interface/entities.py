# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Faces, edges and vertices: their words and where the parts and the viewer keep them."""

from __future__ import annotations

from pylcss.translation import tr_c, tr_n

__all__ = ["entity_count", "entity_indices", "entity_name", "entity_plural", "viewer_entities"]


def entity_name(entity: str) -> str:
    """*entity* ("Face", "Mesh Node") as a word inside a sentence."""
    names = {
        "face": tr_c("geometry", "face"),
        "edge": tr_c("geometry", "edge"),
        "vertex": tr_c("geometry", "vertex"),
        "mesh node": tr_c("geometry", "mesh node"),
        "body": tr_c("geometry", "body"),
        "solid": tr_c("geometry", "solid"),
        "point": tr_c("geometry", "point"),
    }
    key = str(entity).lower()
    return names.get(key, key)


def entity_plural(entity: str) -> str:
    """*entity* in the plural, as a word inside a sentence."""
    names = {
        "face": tr_c("geometry", "faces"),
        "edge": tr_c("geometry", "edges"),
        "vertex": tr_c("geometry", "vertices"),
        "mesh node": tr_c("geometry", "mesh nodes"),
        "body": tr_c("geometry", "bodies"),
        "point": tr_c("geometry", "points"),
    }
    key = str(entity).lower()
    return names.get(key, key)


def entity_count(count: int, entity: str) -> str:
    """A number of things, such as "1 vertex" or "3 mesh nodes"."""
    key = str(entity).lower()
    if key == "face":
        return tr_n("{count} face", "{count} faces", count)
    if key == "edge":
        return tr_n("{count} edge", "{count} edges", count)
    if key == "vertex":
        return tr_n("{count} vertex", "{count} vertices", count)
    if key == "mesh node":
        return tr_n("{count} mesh node", "{count} mesh nodes", count)
    if key == "body":
        return tr_n("{count} body", "{count} bodies", count)
    if key == "point":
        return tr_n("{count} point", "{count} points", count)
    return f"{count} {key if count == 1 else key + 's'}"


def entity_indices(viewer, entities, entity: str) -> list[int]:
    """Indices of the viewer's entities that are among the *entities* of a selection."""
    numbers = {}
    for index, shown in enumerate(viewer_entities(viewer, entity)):
        if hasattr(shown, "hashCode"):
            numbers.setdefault(shown.hashCode(), []).append((index, shown))
    return [index for item in entities
            for index, shown in numbers.get(item.hashCode(), ())[:] if item.isSame(shown)]


def viewer_entities(viewer, entity: str) -> list:
    return getattr(viewer, {"Face": "_all_occ_faces", "Edge": "_all_occ_edges",
                            "Vertex": "_all_occ_vertices"}[entity])
