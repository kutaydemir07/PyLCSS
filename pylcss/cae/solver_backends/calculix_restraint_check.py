# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Find what no support holds before CalculiX runs.

CalculiX solves a part that can move freely without an error and returns
arbitrary displacements.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.calculix_beams import check_truss_is_stiff
from pylcss.cae.solver_backends.calculix_study_model import DeckModel, DeckPart
from pylcss.cae.solver_backends.calculix_study_supports import SupportCards


def check_model_is_held(model: DeckModel, supports: SupportCards, connections: list[dict[str, Any]]) -> None:
    """Refuse a model with a part, or a separate piece of a part, that nothing holds.

    *connections* are the reports of the ties and contacts between the parts.
    """
    if not supports.held_nodes:
        raise SolverBackendError("Add at least one support.")
    held = np.unique(np.concatenate(supports.held_nodes))
    piece = _pieces(model)
    pieces_of = {part.name: np.unique(piece[_used_nodes(part)]) for part in model.parts}
    groups = _connected_groups(int(piece.max()) + 1, [
        np.concatenate((pieces_of[report["component_a"]], pieces_of[report["component_b"]])) for report in connections])
    carried = set(groups[piece[held]].tolist())
    for part in model.parts:
        pieces = pieces_of[part.name]
        loose = sum(int(group) not in carried for group in groups[pieces])
        if loose == pieces.size and len(model.parts) > 1:
            raise SolverBackendError(
                f"Nothing holds {part.name}. Give it a support or connect it to another part.")
        if loose:
            raise SolverBackendError(
                f"{part.name} consists of {pieces.size} separate pieces, and no support holds {loose} of them. "
                "Join them in CAD, make a part of each piece and connect the parts, or give every piece a support.")
        if part.is_truss:
            check_truss_is_stiff(part.points, part.blocks[0][1], {
                (node - part.node_start, axis) for node, axis in supports.held_sections
                if part.node_start <= node < part.node_start + part.node_count})


def _used_nodes(part: DeckPart) -> np.ndarray:
    return np.unique(np.concatenate([cells.ravel() for _etype, cells in part.blocks])) + part.node_start


def _pieces(model: DeckModel) -> np.ndarray:
    """The number of the separate piece that each node belongs to."""
    edges = np.concatenate([
        np.stack((cells, np.roll(cells, -1, axis=1)), axis=2).reshape(-1, 2) + part.node_start
        for part in model.parts for _etype, cells in part.blocks])
    return _components(edges, len(model.points))


def _connected_groups(count: int, joined: list[np.ndarray]) -> np.ndarray:
    """The number of the group of each piece, where the pieces of every row of *joined* belong together."""
    edges = [np.column_stack((np.full(row.size, row[0]), row)) for row in joined]
    return _components(np.concatenate(edges) if edges else np.zeros((0, 2), dtype=int), count)


def _components(edges: np.ndarray, count: int) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    links = coo_matrix((np.ones(len(edges)), edges.T), shape=(count, count))
    return connected_components(links, directed=False)[1]
