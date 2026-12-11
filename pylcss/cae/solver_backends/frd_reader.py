# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""CalculiX ``.frd`` result file reader.

CCX writes ASCII FRD by default; this parser handles the standard blocks PyLCSS
needs for visualization: nodal coordinates (block 2C), elements (block 3C), and
result groups (block ``-4`` with components in ``-5`` and per-node data in
``-1`` records terminated by ``-3``).

The engineering result subset includes displacement, stress, reaction/nodal
force (``FORC``), and strain-energy density (``ENER``).
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple, TypedDict

import numpy as np


class FrdStep(TypedDict):
    """Metadata for one result block encountered in an FRD file."""

    step: int
    name: str
    time: float


class FrdResult(TypedDict):
    """Normalized CalculiX result fields returned by :func:`read_frd`."""

    nodes: np.ndarray
    node_ids: np.ndarray
    displacement: np.ndarray
    stress: np.ndarray
    von_mises: np.ndarray
    strain: np.ndarray
    equiv_strain: np.ndarray
    stress_error_pct: np.ndarray
    nodal_force: np.ndarray
    ener: np.ndarray
    peeq: np.ndarray
    steps: list[FrdStep]
    contact_fields: dict[str, np.ndarray]
    cell_blocks: list[tuple[str, np.ndarray]]


def _to_float(token: str) -> float:
    """Parse the exponent spellings used by Fortran-based CalculiX builds."""
    normalized = token.strip().replace("D", "E").replace("d", "e")
    try:
        return float(normalized)
    except ValueError:
        # Some fixed-width Fortran writers omit the ``E`` (``1.2-003``).
        for index in range(len(normalized) - 1, 0, -1):
            if normalized[index] in "+-" and normalized[index - 1].isdigit():
                return float(normalized[:index] + "E" + normalized[index:])
        raise


def _parse_data_record(line: str) -> tuple[int, list[float]]:
    """Parse one ``-1 <node_id> <v1> <v2> ...`` data line.

    CCX writes FRD in **fixed-column** format (KEY(3) + NID(I10) + values
    in E12.5).  Adjacent values that are both negative look like
    ``-5.00000E+01-5.00000E+01`` with no separator, which breaks naive
    whitespace splitting — the split sees one giant blob and the node ends
    up with too few values (and the row gets silently dropped downstream).

    So always prefer fixed-column slicing.  We only fall back to whitespace
    splitting on truncated lines that are too short for the column layout.
    """
    body = line.rstrip("\n").rstrip("\r")
    if len(body) >= 13 and body[:3].strip() == "-1":
        try:
            node_id = int(body[3:13])
        except ValueError:
            node_id = -1
        if node_id > 0:
            values: list[float] = []
            offset = 13
            try:
                while offset + 12 <= len(body):
                    chunk = body[offset : offset + 12].strip()
                    if chunk:
                        values.append(_to_float(chunk))
                    offset += 12
                # Trailing partial column (some builds use a partial final field).
                if offset < len(body):
                    tail_chunk = body[offset:].strip()
                    if tail_chunk:
                        values.append(_to_float(tail_chunk))
            except ValueError:
                values = []
            if values:
                return node_id, values

    # Whitespace fallback for short / non-fixed-format files.
    parts = body.split()
    if len(parts) >= 2 and parts[0] == "-1":
        try:
            node_id = int(parts[1])
        except ValueError:
            return -1, []
        values = []
        for token in parts[2:]:
            try:
                values.append(float(token))
            except ValueError:
                pass
        return node_id, values

    return -1, []


class RecordBlock(NamedTuple):
    """The ``-1`` records of one FRD block, in file order.

    ``values`` is padded with NaN where a record carries fewer values than the
    widest one; ``lengths`` gives each record's own value count, so padding is
    never mistaken for data.
    """

    ids: np.ndarray
    values: np.ndarray
    lengths: np.ndarray


def _fixed_records(rows: list[str]) -> tuple[np.ndarray, np.ndarray] | None:
    """Vectorised parse of equal-width ``(A3, I10, nE12.5)`` records.

    Returns None when the rows are not all in that layout (a different width,
    another key, a value numpy cannot read such as ``1.2-003``), so the caller
    falls back to the line-by-line parser.
    """
    width = len(rows[0])
    if width < 25 or (width - 13) % 12:
        return None
    if np.any(np.fromiter(map(len, rows), dtype=np.int64, count=len(rows)) != width):
        return None
    try:
        chars = np.frombuffer("".join(rows).encode("ascii"), dtype="S1").reshape(len(rows), width)
        keys = np.ascontiguousarray(chars[:, :3]).view("S3").ravel()
        if not np.all(keys == b" -1"):
            return None
        ids = np.ascontiguousarray(chars[:, 3:13]).view("S10").ravel().astype(np.int64)
        values = (
            np.ascontiguousarray(chars[:, 13:])
            .view("S12")
            .reshape(len(rows), (width - 13) // 12)
            .astype(float)
        )
    except (UnicodeEncodeError, ValueError):
        return None
    if ids.size and ids.min() <= 0:
        return None
    return ids, values


def _fixed_block(ids: np.ndarray, values: np.ndarray, num_components: int) -> RecordBlock:
    if num_components > 0:
        values = values[:, :num_components]
    lengths = np.full(ids.size, values.shape[1], dtype=np.int64)
    return RecordBlock(ids, np.ascontiguousarray(values), lengths)


def header_count(stripped: str, position: int) -> int:
    """The integer token at *position* of a block header, or 0."""
    tokens = stripped.split()
    try:
        return max(0, int(tokens[position]))
    except (IndexError, ValueError):
        return 0


def read_record_block(
    lines: list[str], start: int, num_components: int = 0, expected: int = 0
) -> tuple[RecordBlock, int]:
    """Read the ``-1`` records from *start* to the closing ``-3`` record.

    CCX writes the ``-4`` header with N+1 components when it includes the
    synthetic ``ALL`` channel.  Data lines only carry the physical components,
    so accept any record that yields at least one value and keep up to
    ``num_components`` of them.  *expected* is the record count the block
    header announces; when the ``-3`` record sits right after that many
    lines, the block is read without scanning it line by line.  Returns the
    block and the index after ``-3``.
    """
    count = len(lines)
    end = start + expected
    if expected > 0 and end < count and lines[end].lstrip().startswith("-3"):
        fixed = _fixed_records(lines[start:end])
        if fixed is not None:
            return _fixed_block(*fixed, num_components), end + 1

    rows: list[str] = []
    idx = start
    while idx < count:
        stripped = lines[idx].lstrip()
        idx += 1
        if stripped.startswith("-3"):
            break
        if stripped.startswith("-1"):
            rows.append(lines[idx - 1])
    if not rows:
        empty = np.zeros(0, dtype=np.int64)
        return RecordBlock(empty, np.zeros((0, 0), dtype=float), empty.copy()), idx

    fixed = _fixed_records(rows)
    if fixed is not None:
        return _fixed_block(*fixed, num_components), idx

    parsed_ids: list[int] = []
    parsed_values: list[list[float]] = []
    for row in rows:
        nid, values = _parse_data_record(row)
        if nid > 0 and values:
            parsed_ids.append(nid)
            parsed_values.append(values[:num_components] if num_components > 0 else values)
    lengths = np.asarray([len(v) for v in parsed_values], dtype=np.int64)
    table = np.full((len(parsed_values), int(lengths.max()) if lengths.size else 0), np.nan)
    for row_index, values in enumerate(parsed_values):
        table[row_index, : len(values)] = values
    return RecordBlock(np.asarray(parsed_ids, dtype=np.int64), table, lengths), idx


def gather_records(block: RecordBlock | None, node_ids: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Values of *block* for *node_ids*: an ``(n, width)`` array and a found mask.

    A node is found when it has a record with at least *width* values; when a
    node appears twice the later record wins, as in the file.  Missing nodes
    read as zero.
    """
    node_ids = np.asarray(node_ids, dtype=np.int64)
    out = np.zeros((node_ids.size, width), dtype=float)
    found = np.zeros(node_ids.size, dtype=bool)
    if block is None or block.ids.size == 0 or block.values.shape[1] < width:
        return out, found
    order = np.argsort(block.ids, kind="stable")
    sorted_ids = block.ids[order]
    pos = np.searchsorted(sorted_ids, node_ids, side="right") - 1
    hit = pos >= 0
    hit[hit] = sorted_ids[pos[hit]] == node_ids[hit]
    rows = order[pos[hit]]
    usable = block.lengths[rows] >= width
    found[np.flatnonzero(hit)[usable]] = True
    out[found] = block.values[rows[usable], :width]
    return out, found


def _read_section_elements(lines, index):
    """Read expanded linear shells/beams, as written to the ASCII FRD 3C block."""
    cell_types = {1: ("hexahedron", 8), 2: ("wedge", 6)}
    blocks = {}
    while index < len(lines) and lines[index].strip() != "-3":
        header = lines[index].split()
        if len(header) < 3 or header[0] != "-1":
            raise ValueError("Invalid CalculiX FRD element header.")
        spec = cell_types.get(int(header[2]))
        if spec is None:
            raise ValueError(f"Unexpected expanded shell or beam FRD element type {header[2]}.")
        name, width = spec
        index += 1
        connectivity = []
        while index < len(lines) and lines[index].lstrip().startswith("-2"):
            record = lines[index].rstrip()
            connectivity.extend(int(record[col:col + 10]) for col in range(3, len(record), 10))
            index += 1
        if len(connectivity) != width:
            raise ValueError(f"Incomplete FRD connectivity for {name}.")
        blocks.setdefault(name, []).append(connectivity)
    return blocks, index + 1


def read_frd(
    path: str | Path, *, required_fields: tuple[str, ...] = (), read_section_elements: bool = False,
) -> FrdResult:
    """Parse a CalculiX FRD file and return the displacement and stress fields.

    Returns
    -------
    dict
        ``nodes``       : (N, 3) array of nodal coordinates in CCX node order.
        ``node_ids``    : (N,) array of 1-based CCX node ids in the same order.
        ``displacement``: (N, 3) array of nodal displacements (last step found).
        ``stress``      : (N, 6) array of nodal Cauchy stress in
                          [SXX, SYY, SZZ, SXY, SYZ, SZX] order, when present.
        ``von_mises``   : (N,) nodal Von Mises stress derived from ``stress``.
        ``nodal_force`` : (N, 3) nodal/reaction force vectors, when present.
        ``ener``        : (N,) nodal strain-energy density, when present.
        ``steps``       : metadata for every result block encountered.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    coords: RecordBlock | None = None
    last_disp: RecordBlock | None = None
    last_stress: RecordBlock | None = None
    last_strain: RecordBlock | None = None
    last_error: RecordBlock | None = None
    last_force: RecordBlock | None = None
    last_ener: RecordBlock | None = None
    last_peeq: RecordBlock | None = None
    last_contact: tuple[float, list[str], RecordBlock] | None = None
    required = {
        "DISP": (3, "displacement"),
        "STRESS": (6, "stress"),
        "STRAIN": (6, "strain"),
        "FORC": (3, "nodal force"),
        "ENER": (1, "strain-energy density"),
        "PEEQ": (1, "equivalent plastic strain"),
    }
    checked_blocks: dict[str, tuple[float, RecordBlock]] = {}
    steps: list[FrdStep] = []
    element_blocks = {}

    idx = 0
    current_block: str | None = None
    current_components: int = 0
    current_time: float = 0.0
    current_step: int = 0
    current_count: int = 0
    labels: list[str] = []

    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()
        if not stripped:
            idx += 1
            continue

        if stripped.startswith("2C"):
            coords, idx = read_record_block(lines, idx + 1, expected=header_count(stripped, 1))
            continue
        if read_section_elements and stripped.startswith("3C"):
            element_blocks, idx = _read_section_elements(lines, idx + 1)
            continue

        if stripped.startswith("100C"):
            # 100C "LANALYSIS" VALUE NUMNOD ... — value carries the step time.
            tokens = stripped.split()
            try:
                current_time = float(tokens[2])
            except (IndexError, ValueError):
                current_time = 0.0
            current_count = header_count(stripped, 3)
            current_step = len(steps) + 1
            idx += 1
            continue

        if stripped.startswith("-4"):
            tokens = stripped.split()
            current_block = tokens[1].upper() if len(tokens) >= 2 else ""
            labels = []
            try:
                current_components = int(tokens[2]) if len(tokens) >= 3 else 0
            except ValueError:
                current_components = 0
            idx += 1
            continue

        if stripped.startswith("-5"):
            if current_block == "CONTACT":
                labels.append(stripped.split()[1].upper())
            idx += 1
            continue

        if stripped.startswith("-1") and current_block:
            num_components = current_components or _guess_component_count(current_block)
            block_data, idx = read_record_block(lines, idx, num_components, current_count)
            field = current_block
            if field in {"TOSTRAIN", "MESTRAIN", "ELSTRAIN"}:
                field = "STRAIN"
            elif field == "PE" and num_components == 1:
                field = "PEEQ"
            if field in required_fields:
                checked_blocks[field] = (current_time, block_data)
            steps.append(
                {
                    "step": current_step,
                    "name": str(current_block),
                    "time": float(current_time),
                }
            )
            if current_block == "DISP":
                last_disp = block_data
            elif current_block == "STRESS":
                last_stress = block_data
            elif current_block in {"TOSTRAIN", "MESTRAIN", "ELSTRAIN"}:
                last_strain = block_data
            elif current_block == "ERROR":
                last_error = block_data
            elif current_block == "FORC":
                last_force = block_data
            elif current_block == "ENER":
                last_ener = block_data
            elif current_block == "PEEQ" or (current_block == "PE" and num_components == 1):
                last_peeq = block_data
            elif current_block == "CONTACT":
                last_contact = (current_time, labels, block_data)
            current_block = None
            current_components = 0
            continue

        idx += 1

    if coords is not None:
        keep = coords.lengths >= 3
        # The later record of a repeated node wins, as in the file.
        reversed_ids = coords.ids[keep][::-1]
        node_ids, first = np.unique(reversed_ids, return_index=True)
        nodes = np.ascontiguousarray(coords.values[keep][::-1][first, :3])
    if coords is None or node_ids.size == 0:
        raise ValueError(f"FRD file {path} contained no nodal coordinates.")

    final_time = max((step["time"] for step in steps), default=0.0)
    for field in required_fields:
        width, label = required[field]
        time, records = checked_blocks.get(field, (None, None))
        if time != final_time:
            raise ValueError(f"CalculiX FRD is missing {label} ({field}) at the final increment.")
        if not gather_records(records, node_ids, width)[1].all():
            raise ValueError(f"CalculiX FRD has incomplete {label} ({field}) at the final increment.")

    n_nodes = node_ids.size
    displacement = gather_records(last_disp, node_ids, 3)[0]

    stress = gather_records(last_stress, node_ids, 6)[0]
    von_mises = np.zeros(n_nodes, dtype=float)
    if last_stress is not None and last_stress.ids.size:
        sxx, syy, szz, sxy, syz, szx = (stress[:, k] for k in range(6))
        von_mises = np.sqrt(
            0.5
            * (
                (sxx - syy) ** 2
                + (syy - szz) ** 2
                + (szz - sxx) ** 2
                + 6.0 * (sxy**2 + syz**2 + szx**2)
            )
        )

    strain = np.zeros((0, 6), dtype=float)
    equiv_strain = np.zeros(0, dtype=float)
    if last_strain is not None and last_strain.ids.size:
        strain = gather_records(last_strain, node_ids, 6)[0]
        # CalculiX FRD TOSTRAIN stores tensorial shear components (e_xy = gamma_xy / 2).
        exx, eyy, ezz, exy, eyz, ezx = (strain[:, k] for k in range(6))
        equiv_strain = np.sqrt(
            (2.0 / 9.0)
            * ((exx - eyy) ** 2 + (eyy - ezz) ** 2 + (ezz - exx) ** 2)
            + (4.0 / 3.0) * (exy**2 + eyz**2 + ezx**2)
        )

    stress_error_pct = np.zeros(0, dtype=float)
    if last_error is not None and last_error.ids.size:
        stress_error_pct = gather_records(last_error, node_ids, 1)[0][:, 0]

    ener = gather_records(last_ener, node_ids, 1)[0][:, 0]
    nodal_force = gather_records(last_force, node_ids, 3)[0]

    peeq = np.zeros(0, dtype=float)
    if last_peeq is not None and last_peeq.ids.size:
        peeq = gather_records(last_peeq, node_ids, 1)[0][:, 0]
    contact_fields = {}
    if last_contact is not None and last_contact[0] == final_time and last_contact[1]:
        _, labels, records = last_contact
        values, present = gather_records(records, node_ids, len(labels))
        if np.any(present):
            for label, key in (("CPRESS", "contact_pressure_mpa"), ("COPEN", "contact_opening_mm")):
                if label in labels:
                    contact_fields[key] = np.where(present, values[:, labels.index(label)], np.nan)

    cell_blocks = []
    for cell_type, connectivity in element_blocks.items():
        ids = np.asarray(connectivity, dtype=int)
        positions = np.searchsorted(node_ids, ids)
        if np.any(positions >= node_ids.size) or not np.array_equal(node_ids[positions], ids):
            raise ValueError("An FRD element references a missing node.")
        cell_blocks.append((cell_type, positions))
    return {
        "nodes": nodes,
        "node_ids": node_ids,
        "displacement": displacement,
        "stress": stress,
        "von_mises": von_mises,
        "strain": strain,
        "equiv_strain": equiv_strain,
        "stress_error_pct": stress_error_pct,
        "nodal_force": nodal_force,
        "ener": ener,
        "peeq": peeq,
        "steps": steps,
        "contact_fields": contact_fields,
        "cell_blocks": cell_blocks,
    }


def _guess_component_count(block_name: str) -> int:
    """Fallback component count when CCX omits the value from the ``-4`` header."""
    return {
        "DISP": 3,
        "STRESS": 6,
        "TOSTRAIN": 6,
        "FORC": 3,
        "PE": 1,
        "PEEQ": 1,
        "ENER": 1,
        "TEMP": 1,
    }.get(block_name.upper(), 1)
