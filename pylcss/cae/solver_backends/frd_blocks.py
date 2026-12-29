# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The blocks of a CalculiX ``.frd`` file, as text or binary.

The layout is in the CGX manual, chapter "Result Format". Every block starts with a line of text. In a
binary file the numbers after it have no line ends: node and element numbers with 4 bytes, coordinates
with 8 bytes and results with 4 bytes for a number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

# Element type -> VTK name and number of nodes
CELL_TYPES: dict[int, tuple[str, int]] = {
    1: ("hexahedron", 8),
    2: ("wedge", 6),
    3: ("tetra", 4),
    4: ("hexahedron20", 20),
    5: ("wedge15", 15),
    6: ("tetra10", 10),
    7: ("triangle", 3),
    8: ("triangle6", 6),
    9: ("quad", 4),
    10: ("quad8", 8),
    11: ("line", 2),
    12: ("line3", 3),
}

_BINARY_VALUES = {2: "<f4", 3: "<f8"}
_KEY_WIDTH, _NODE_WIDTH, _VALUE_WIDTH = 3, 10, 12


class NodeTable(NamedTuple):
    """Values at nodes, one row for each."""

    ids: np.ndarray
    values: np.ndarray

    def at(self, node_ids: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
        """The first *width* columns at *node_ids*, zero where there is no value, and where there is one."""
        if np.array_equal(self.ids, node_ids):
            return np.array(self.values[:, :width]), np.ones(node_ids.size, dtype=bool)
        order = np.argsort(self.ids, kind="stable")
        position = np.searchsorted(self.ids, node_ids, side="right", sorter=order) - 1
        rows = order[position] if self.ids.size else np.zeros(node_ids.size, dtype=np.int64)
        found = (position >= 0) & (self.ids[rows] == node_ids) if self.ids.size else np.zeros(node_ids.size, dtype=bool)
        values = np.zeros((node_ids.size, width))
        values[found] = self.values[rows[found], :width]
        return values, found


class Increment(NamedTuple):
    """What the header of a result block says about its increment."""

    step: int
    deck_step: int
    time: float
    ictype: int


@dataclass
class ResultBlock:
    """One nodal field of one increment."""

    increment: Increment
    name: str
    components: list[str] = field(default_factory=list)
    table: NodeTable | None = None


class _Incomplete(Exception):
    """The file ends inside a block, because CalculiX was stopped while it wrote."""


class FrdFile:
    """Reads the blocks one after the other.

    *results* leaves out the fields that are not in *wanted*. If the file ends inside a block, the last
    increment is left out, because it is not known which of its fields are missing.
    """

    def __init__(self, data: bytes, wanted: frozenset[str], *, with_elements: bool) -> None:
        self._data, self._position = data, 0
        self.nodes = NodeTable(np.zeros(0, dtype=np.int64), np.zeros((0, 3)))
        #: For each cell type the node numbers and the number of the material
        self.elements: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.results: list[ResultBlock] = []
        try:
            self._read(wanted, with_elements)
        except _Incomplete:
            last = self._increment
            self.results = [block for block in self.results if block.increment != last]

    def _read(self, wanted: frozenset[str], with_elements: bool) -> None:
        self._increment = Increment(0, 0, 0.0, 0)
        deck_step = 0
        while self._position < len(self._data):
            line = self._line()
            words = line.split()
            if not words:
                continue
            if words[0] == "9999":
                return
            if words[0] == "2C":
                self.nodes = self._table(_number(line, words, 1), 3, _number(line, words, -1))
            elif words[0] == "3C":
                self._read_elements(_number(line, words, 1), _number(line, words, -1), with_elements)
            elif words[0] == "1PSTEP":
                deck_step = _number(line, words, 3)
            elif line.startswith("  100C"):
                time, count, ictype, step, layout = result_header(line)
                self._increment = Increment(step, deck_step, time, ictype)
                self._read_result(count, layout, wanted)

    def _line(self) -> str:
        end = self._data.find(b"\n", self._position)
        if end < 0:
            raise _Incomplete
        line = self._data[self._position:end]
        self._position = end + 1
        return line.decode("ascii", errors="replace").rstrip()

    def _next_starts_with(self, key: bytes) -> bool:
        return self._data.startswith(key, self._position)

    # -- results -----------------------------------------------------------------------
    def _read_result(self, count: int, layout: int, wanted: frozenset[str]) -> None:
        line = self._line()
        block = ResultBlock(self._increment, _word(line, line.split(), 1))
        while self._next_starts_with(b" -5"):
            line = self._line()
            block.components.append(_word(line, line.split(), 1))
        # A vector also names its magnitude, which is not in the file.
        block.components = [name for name in block.components if name != "ALL"]
        if block.name in wanted:
            block.table = self._table(count, len(block.components), layout)
            self.results.append(block)
        elif layout in _BINARY_VALUES:
            self._take(count, self._record(len(block.components), layout))
        else:
            self._skip_text()

    def _table(self, count: int, width: int, layout: int) -> NodeTable:
        if layout in _BINARY_VALUES:
            records = self._take(count, self._record(width, layout))
            return NodeTable(records["id"].astype(np.int64), records["values"].astype(float))
        return self._text_table(count, width)

    @staticmethod
    def _record(width: int, layout: int) -> np.dtype:
        return np.dtype([("id", "<i4"), ("values", _BINARY_VALUES[layout], (width,))])

    def _take(self, count: int, record: np.dtype) -> np.ndarray:
        end = self._position + count * record.itemsize
        if end > len(self._data):
            raise _Incomplete
        records = np.frombuffer(self._data, dtype=record, count=count, offset=self._position)
        self._position = end
        return records

    # -- text --------------------------------------------------------------------------
    def _text_table(self, count: int, width: int) -> NodeTable:
        table = self._equal_rows(count, width)
        if table is not None:
            return table
        ids, values = [], []
        while not self._next_starts_with(b" -3"):
            line = self._line()
            if line.startswith(" -1"):
                node, numbers = _text_record(line)
                ids.append(node)
                values.append(numbers)
            elif line.startswith(" -2"):  # more than six components
                values[-1].extend(_text_record(line)[1])
        self._line()
        if any(len(numbers) < width for numbers in values):
            raise ValueError("A result block of the CalculiX FRD file has rows of different length.")
        return NodeTable(np.array(ids, dtype=np.int64),
                         np.array([numbers[:width] for numbers in values], dtype=float).reshape(-1, width))

    def _equal_rows(self, count: int, width: int) -> NodeTable | None:
        """All rows at once, if they have the usual width. CalculiX writes them so, except for odd exponents."""
        end = self._data.find(b"\n", self._position)
        length, stride = _KEY_WIDTH + _NODE_WIDTH + width * _VALUE_WIDTH, end + 1 - self._position
        size = count * stride
        if not count or stride - length not in (1, 2) or not self._data.startswith(b" -3", self._position + size):
            return None
        rows = np.frombuffer(self._data, dtype="S1", count=size, offset=self._position).reshape(count, stride)
        if not (rows[:, -1] == b"\n").all() or not (rows[:, :_KEY_WIDTH] == np.array([b" ", b"-", b"1"])).all():
            return None
        numbers = np.ascontiguousarray(rows[:, _KEY_WIDTH:length])
        try:
            ids = np.ascontiguousarray(numbers[:, :_NODE_WIDTH]).view(f"S{_NODE_WIDTH}")[:, 0].astype(np.int64)
            values = np.ascontiguousarray(numbers[:, _NODE_WIDTH:]).view(f"S{_VALUE_WIDTH}").astype(float)
        except ValueError:
            return None
        self._position += size
        self._line()
        return NodeTable(ids, values)

    def _skip_text(self) -> None:
        end = self._data.find(b"\n -3", self._position - 1)
        if end < 0:
            raise _Incomplete
        self._position = end + 1
        self._line()

    # -- elements ----------------------------------------------------------------------
    def _read_elements(self, count: int, layout: int, wanted: bool) -> None:
        if layout in _BINARY_VALUES:
            found = self._binary_elements(count)
        elif wanted:
            found = self._text_elements()
        else:
            self._skip_text()
            return
        if wanted:
            self.elements = {
                name: (np.concatenate([nodes for nodes, _material in parts]),
                       np.concatenate([material for _nodes, material in parts]))
                for name, parts in found.items()}

    def _binary_elements(self, count: int) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
        """Number, type, group, material and nodes of every element. Rows of one type follow each other."""
        found: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        while count:
            if self._position + 8 > len(self._data):
                raise _Incomplete
            kind = int(np.frombuffer(self._data, dtype="<i4", count=1, offset=self._position + 4)[0])
            name, width = _cell_type(kind)
            size = 4 * (4 + width)
            most = min(count, (len(self._data) - self._position) // size)
            if not most:
                raise _Incomplete
            rows = np.frombuffer(
                self._data, dtype="<i4", count=most * (4 + width), offset=self._position).reshape(most, 4 + width)
            others = np.flatnonzero(rows[:, 1] != kind)
            rows = rows[:others[0]] if others.size else rows
            found.setdefault(name, []).append((rows[:, 4:].astype(np.int64), rows[:, 3].astype(np.int64)))
            self._position += len(rows) * size
            count -= len(rows)
        return found

    def _text_elements(self) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
        rows: dict[str, list[tuple[list[int], int]]] = {}
        nodes: list[int] = []
        while not self._next_starts_with(b" -3"):
            line = self._line()
            words = line.split()
            if words[0] == "-1":
                name, width = _cell_type(_number(line, words, 2))
                nodes = []
                rows.setdefault(name, []).append((nodes, _number(line, words, 4)))
            else:
                nodes.extend(int(line[start:start + 10]) for start in range(3, len(line), 10))
        self._line()
        return {
            name: [(np.array([nodes for nodes, _material in found], dtype=np.int64),
                    np.array([material for _nodes, material in found], dtype=np.int64))]
            for name, found in rows.items()}


def _cell_type(kind: int) -> tuple[str, int]:
    if kind not in CELL_TYPES:
        raise ValueError(f"Unexpected CalculiX FRD element type {kind}.")
    return CELL_TYPES[kind]


def _word(line: str, words: list[str], position: int) -> str:
    try:
        return words[position].upper()
    except IndexError as error:
        raise ValueError(f"Unreadable CalculiX FRD block header: {line.strip()!r}.") from error


def _number(line: str, words: list[str], position: int) -> int:
    try:
        return int(_word(line, words, position))
    except ValueError as error:
        raise ValueError(f"Unreadable CalculiX FRD block header: {line.strip()!r}.") from error


def result_header(line: str) -> tuple[float, int, int, int, int]:
    """Time or frequency, number of nodes, analysis type, step or mode number and layout of a result block.

    The columns touch each other for large numbers, so they are read by their place.
    """
    try:
        return (_real(line[12:24]), int(line[24:36]), int(line[56:58].strip() or 0), int(line[58:63].strip() or 0),
                int(line[73:75].strip() or 1))
    except ValueError as error:
        raise ValueError(f"Unreadable CalculiX FRD block header: {line.strip()!r}.") from error


def _text_record(line: str) -> tuple[int, list[float]]:
    try:
        return (int(line[3:13].strip() or 0),
                [_real(line[start:start + 12]) for start in range(13, len(line), 12)])
    except ValueError as error:
        raise ValueError(f"Unreadable CalculiX FRD record: {line.strip()!r}.") from error


def _real(text: str) -> float:
    """A number as Fortran writes it: 1.5D-3, and 1.5-103 where the exponent has three digits."""
    text = text.strip().upper().replace("D", "E")
    if "E" not in text:
        sign = max(text.rfind("-"), text.rfind("+"))
        if sign > 0:
            text = f"{text[:sign]}E{text[sign:]}"
    return float(text)


__all__ = ["CELL_TYPES", "FrdFile", "Increment", "NodeTable", "ResultBlock", "result_header"]
