# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Correct the nodal results that CalculiX writes wrong: at gap elements, and at corner nodes in contact."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.calculix_connections import ContactSides
from pylcss.cae.solver_backends.calculix_study_model import DeckPart
from pylcss.cae.solver_backends.element_faces import faces_from_pairs

# The fields that CalculiX averages over the elements at a node, and those that PyLCSS makes of them.
_AVERAGED = (
    "stress", "stress_imag", "von_mises", "strain", "equiv_strain", "peeq", "ener", "heat_flux", "heat_flux_mag",
)
_PRESSURE, _OPENING = "contact_pressure_mpa", "contact_opening_mm"
_SHEAR = ("contact_shear1_mpa", "contact_shear2_mpa")
_SLIP = ("contact_slip1_mm", "contact_slip2_mm")


def undo_gap_averaging(result: dict[str, Any], parts: Sequence[DeckPart], gap_nodes: Sequence[np.ndarray]) -> None:
    """Take the gap elements at the nodes *gap_nodes* (from 1, one array per support) out of the averages, in place.

    CalculiX counts such an element as one with no stress, strain or heat flux. At a node that a single solid
    element shares with a gap, that halves them.
    """
    if not gap_nodes or "increments" not in result:
        return
    count = max(part.node_start + part.node_count for part in parts)
    gaps = np.bincount(np.concatenate(gap_nodes) - 1, minlength=count)
    solids = np.zeros(count)
    for part in parts:
        for _type, cells in part.blocks:
            solids += np.bincount(cells.ravel() + part.node_start, minlength=count)
    nodes = np.flatnonzero(gaps)
    rows = np.searchsorted(np.asarray(result["node_ids"]), nodes + 1)
    factor = 1.0 + gaps[nodes] / solids[nodes]
    for increment in result["increments"]:
        for name in _AVERAGED:
            if name in increment:
                increment[name][rows] = (increment[name][rows].T * factor).T


def correct_corner_stresses(result: dict[str, Any], contacts: Sequence[ContactSides]) -> None:
    """Replace the stresses at the corners of quadratic faces in node-to-surface contact, in place.

    There CalculiX lets the midside nodes carry the load. A corner node stands for nearly no area, so it
    sinks into the other part and shows up to twenty times the pressure. It gets the stress that runs
    linearly over each face through the midside nodes, averaged over the faces that share it. CalculiX
    writes nothing for a corner that comes off; under pressure it slides like the midside nodes beside it.
    """
    faces = _quadratic_faces(np.asarray(result["node_ids"]), contacts) if "increments" in result else []
    if not faces:
        return
    corners = np.unique(np.concatenate([corners.ravel() for corners, _midsides in faces]))
    for increment in result["increments"]:
        fields = increment.get("contact_fields") or {}
        if _PRESSURE not in fields:
            continue
        unwritten = np.isnan(fields[_PRESSURE])
        stresses = [fields[name] for name in (_PRESSURE, *_SHEAR) if name in fields]
        for values in stresses:
            _fill_corners(values, faces)
        pressed = fields[_PRESSURE][corners] > 0.0
        apart = corners[~pressed]
        for values in stresses:
            values[apart] = np.where(unwritten[apart], np.nan, 0.0)
        for name in (_OPENING, *_SLIP):
            if name in fields:
                _fill_unwritten(fields[name], corners[pressed], faces)
        for name, parts in (("contact_shear_mpa", _SHEAR), ("contact_slip_mm", _SLIP)):
            if all(part in fields for part in parts):
                fields[name] = np.hypot(*(fields[part] for part in parts))


def _quadratic_faces(node_ids: np.ndarray, contacts: Sequence[ContactSides]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Result rows of the corners and of the midside nodes of the slave faces, one face per row."""
    faces = []
    for contact in contacts:
        if contact.formulation != "NODE TO SURFACE":
            continue
        pairs = [(element + 1, face) for element, face in contact.slave_faces]
        for group, _index in faces_from_pairs(contact.slave.mesh, pairs):
            if group.nodes.shape[1] in (6, 8):
                rows = np.searchsorted(node_ids, group.nodes + contact.slave.node_start + 1)
                faces.append(tuple(np.hsplit(rows, 2)))
    return faces


def _fill_corners(values: np.ndarray, faces: list[tuple[np.ndarray, np.ndarray]]) -> None:
    total, count = np.zeros(values.size), np.zeros(values.size)
    for corners, midsides in faces:
        after = np.nan_to_num(values[midsides])  # Midside node i lies between the corners i and i + 1.
        before = np.roll(after, 1, axis=1)
        # At the third midside node of a triangle, or in the middle of a quadrilateral.
        opposite = np.roll(after, -1, axis=1) if corners.shape[1] == 3 else after.mean(axis=1, keepdims=True)
        np.add.at(total, corners, before + after - opposite)
        np.add.at(count, corners, 1.0)
    shared = count > 0.0
    values[shared] = total[shared] / count[shared]


def _fill_unwritten(values: np.ndarray, corners: np.ndarray, faces: list[tuple[np.ndarray, np.ndarray]]) -> None:
    """Give the *corners* without a value the mean of the midside nodes beside them."""
    total, count = np.zeros(values.size), np.zeros(values.size)
    for ends, midsides in faces:
        for beside in (midsides, np.roll(midsides, 1, axis=1)):
            written = np.isfinite(values[beside])
            np.add.at(total, ends[written], values[beside][written])
            np.add.at(count, ends[written], 1.0)
    empty = corners[np.isnan(values[corners]) & (count[corners] > 0.0)]
    values[empty] = total[empty] / count[empty]


__all__ = ["correct_corner_stresses", "undo_gap_averaging"]
