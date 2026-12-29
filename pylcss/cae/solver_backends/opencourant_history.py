# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Read the time history (T01 file) of an OpenCourant run.

The file consists of big-endian Fortran records. The header describes the global values, the parts
and the groups of contacts and rigid walls. Then every output time has the same records with one
number per value: the time, the global values, the parts, the subsets, and one record per group.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.process_utils import windows_io_path

_CHANNELS = {
    1: "internal_energy_kj",
    2: "kinetic_energy_kj",
    3: "momentum_x",
    4: "momentum_y",
    5: "momentum_z",
    6: "mass_tonne",
    7: "timestep_ms",
    8: "rotational_kinetic_energy_kj",
    9: "external_work_kj",
    11: "contact_energy_kj",
    13: "contact_elastic_energy_kj",
    14: "contact_friction_energy_kj",
    15: "contact_damping_energy_kj",
    16: "plastic_work_kj",
    17: "added_mass_tonne",
    18: "added_mass_pct",
}
_PART_CHANNELS = {1: "internal_energy_kj", 25: "eroded_elements"}
_WALL_CHANNELS = {
    1: "rigid_wall_force_x_raw",
    2: "rigid_wall_force_y_raw",
    3: "rigid_wall_force_z_raw",
}
_WALL_GROUP = 102
_SPRING_GROUP = 6
_SPRING_FORCES = (2, 3, 4)  # along the spring, and the two across it
_KN = 1000.0  # in tonne mm/ms²


class _Header:
    """The records before the first output time."""

    def __init__(self, data: bytes) -> None:
        self._records = self._read(data)
        self.end = 0
        code = self._integers()[0]
        self._title = 100 if code >= 4021 else 80 if code >= 3041 else 40
        self._next()  # date and program
        if code > 3050:
            self._next()  # length of a title
            self._next()  # units
        parts, materials, properties, subsets, groups, globals_ = self._integers()[:6]
        self.global_ids = self._integers(globals_)
        self.parts = [self._described() for _ in range(parts)]
        for _ in range(materials + properties):
            self._next()
        self.subset_values = sum(self._subset() for _ in range(subsets))
        self.groups = [self._group() for _ in range(groups)]

    def _read(self, data: bytes) -> Iterator[bytes]:
        while self.end + 8 <= len(data):
            size = int.from_bytes(data[self.end:self.end + 4], "big")
            stop = self.end + 4 + size
            if data[stop:stop + 4] != data[self.end:self.end + 4]:
                raise SolverBackendError("The time history of OpenCourant is damaged.")
            record = data[self.end + 4:stop]
            self.end = stop + 4
            yield record

    def _next(self) -> bytes:
        record = next(self._records, None)
        if record is None:
            raise SolverBackendError("The time history of OpenCourant ends before its first output time.")
        return record

    def _integers(self, count: int = 1) -> list[int]:
        """The integers of the next record; no record exists for an empty list."""
        if count == 0:
            return []
        record = self._next()
        return np.frombuffer(record, ">i4", len(record) // 4).tolist()

    def _described(self) -> tuple[str, list[int]]:
        """Title and value numbers of a part."""
        record = self._next()
        name = record[4:4 + self._title].decode("utf-8", errors="replace").strip()
        return name, self._integers(int.from_bytes(record[-4:], "big"))

    def _subset(self) -> int:
        _, _, children, parts, values = np.frombuffer(self._next(), ">i4", 5).tolist()
        for count in (children, parts, values):
            self._integers(count)
        return values

    def _group(self) -> tuple[int, list[int], list[int]]:
        """Type, members and value numbers of a group."""
        _, kind, _, members, values = np.frombuffer(self._next(), ">i4", 5).tolist()
        numbers = [int.from_bytes(self._next()[:4], "big") for _ in range(members)]
        return kind, numbers, self._integers(values)


def _force_from_impulse(time_ms: np.ndarray, impulse: np.ndarray) -> np.ndarray:
    """Central difference of an impulse; the first and last value are one-sided."""
    rows = np.arange(time_ms.size)
    after, before = np.minimum(rows + 1, time_ms.size - 1), np.maximum(rows - 1, 0)
    step = time_ms[after] - time_ms[before]
    return np.divide(impulse[after] - impulse[before], step, out=np.zeros(time_ms.size), where=step > 0.0)


def _largest_spring_forces(springs: list[int], values: list[int], record: np.ndarray) -> dict[int, tuple[float, float]]:
    """Largest tension and largest shear force of every spring in kN, by element number."""
    table = record.reshape(len(record), len(springs), len(values))
    along, *across = (_KN * table[:, :, values.index(value)] for value in _SPRING_FORCES)
    tension, shear = np.maximum(along, 0.0).max(axis=0), np.hypot(*across).max(axis=0)
    return dict(zip(springs, zip(tension.tolist(), shear.tolist())))


def read_time_history(work_dir: str | Path, job_name: str) -> dict[str, Any]:
    """Return the time in ms, the global values, the force of the rigid wall, the values of each
    part in the order of the input file, and the largest forces of the spot welds.

    The solver writes the reaction of a rigid wall as an impulse, so the force is its derivative,
    in tonne mm/ms² = 1000 kN.
    """
    path = Path(work_dir) / f"{job_name}T01"
    if not windows_io_path(path).is_file():
        raise SolverBackendError("OpenCourant wrote no time history (T01 file).")
    data = windows_io_path(path).read_bytes()
    header = _Header(data)

    part_ids = [(part, value) for part, (_, values) in enumerate(header.parts) for value in values]
    sizes = [1, len(header.global_ids), len(part_ids), header.subset_values]
    sizes += [len(members) * len(values) for _, members, values in header.groups]
    # Every record stands between two integers with its length.
    starts = 1 + np.concatenate([[0], np.cumsum([size + 2 for size in sizes if size])])
    block = int(starts[-1]) - 1
    count = (len(data) - header.end) // (4 * block)
    if count < 2:
        raise SolverBackendError("The time history of OpenCourant has fewer than two output times.")
    table = np.frombuffer(data, ">f4", count * block, header.end).reshape(count, block).astype(float)
    columns = iter(starts)
    records = [table[:, (first := int(next(columns))):first + size] if size else table[:, :0] for size in sizes]

    time_ms = records[0][:, 0]
    # A run that is stopped and continued writes one output time twice.
    keep = np.concatenate([[True], np.diff(time_ms) > 0.0])
    history: dict[str, Any] = {"time_ms": time_ms[keep].tolist()}
    for value, column in zip(header.global_ids, records[1].T):
        if value in _CHANNELS:
            history[_CHANNELS[value]] = column[keep].tolist()
    history["parts"] = [{"name": name} for name, _ in header.parts]
    for (part, value), column in zip(part_ids, records[2].T):
        if value in _PART_CHANNELS:
            history["parts"][part][_PART_CHANNELS[value]] = column[keep].tolist()
    for (kind, members, values), record in zip(header.groups, records[4:]):
        if kind == _WALL_GROUP:
            for value, column in zip(values, record.T):
                if value in _WALL_CHANNELS:
                    history[_WALL_CHANNELS[value]] = _force_from_impulse(time_ms[keep], column[keep]).tolist()
        elif kind == _SPRING_GROUP:
            history["spring_forces"] = _largest_spring_forces(members, values, record)
    return history
