# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""CalculiX ``.frd`` result file reader (ASCII and Binary, single- and multi-increment).

Handles nodal coordinates (block 2C), elements (block 3C), and result groups
(block ``100C`` + ``-4`` / ``-5`` / ``-1`` / ``-3``) in both fixed-column ASCII
and CalculiX binary (``FORMAT=2`` / ``FORMAT=3``) formats.

Supports structural (``DISP``, ``STRESS``, ``STRAIN``, ``FORC``, ``ENER``,
``PEEQ``, ``ERROR``), contact (``CPRESS``, ``COPEN``, ``CSHEAR1/2``,
``CSLIP1/2``), thermal (``NDTEMP``/``TEMP``, ``HFL``, ``RFL``), and harmonic
imaginary (``DISPI``, ``STRESSI``) blocks across all steps and increments.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, NamedTuple, TypedDict

import numpy as np


class FrdStep(TypedDict):
    """Metadata for one result block encountered in an FRD file."""

    step: int
    name: str
    time: float


class FrdResult(TypedDict, total=False):
    """Normalized CalculiX result fields returned by :func:`read_frd`."""

    nodes: np.ndarray
    node_ids: np.ndarray
    displacement: np.ndarray
    displacement_imag: np.ndarray
    stress: np.ndarray
    stress_imag: np.ndarray
    von_mises: np.ndarray
    strain: np.ndarray
    equiv_strain: np.ndarray
    stress_error_pct: np.ndarray
    nodal_force: np.ndarray
    ener: np.ndarray
    peeq: np.ndarray
    temperature: np.ndarray
    heat_flux: np.ndarray
    heat_flux_mag: np.ndarray
    reaction_heat_flux: np.ndarray
    steps: list[FrdStep]
    increments: list[dict[str, Any]]
    contact_fields: dict[str, np.ndarray]
    cell_blocks: list[tuple[str, np.ndarray]]


# CalculiX FRD 3C element type codes -> (meshio/VTK cell name, node count).
_FRD_CELL_TYPES: dict[int, tuple[str, int]] = {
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


def _to_float(token: str) -> float:
    """Parse the exponent spellings used by Fortran-based CalculiX builds."""
    normalized = token.strip().replace("D", "E").replace("d", "e")
    try:
        return float(normalized)
    except ValueError:
        for index in range(len(normalized) - 1, 0, -1):
            if normalized[index] in "+-" and normalized[index - 1].isdigit():
                return float(normalized[:index] + "E" + normalized[index:])
        raise


def parse_100c_header(line: str) -> tuple[float, int, int, int, int]:
    """Parse a CalculiX ``100C`` result-block header using fixed-column slicing.

    Standard CalculiX fixed-width layout::

        cols  0..5  : '  100C'
        cols  6..11 : 6-char block code (e.g. 'L  105' or '  1000')
        cols 12..23 : 12-char VALUE (step time / frequency / load factor)
        cols 24..35 : 12-char NUMNOD (number of nodal records)
        cols 36..55 : 20-char TEXT
        cols 56..57 : 2-char ICTYPE (0=static, 1=time, 2=freq, 3=load)
        cols 58..62 : 5-char NUMSTP (step / mode number)
        cols 63..72 : 10-char ANALYS
        cols 73..74 : 2-char FORMAT (0/1=ASCII, 2/3=binary)

    Returns ``(value, num_nodes, ictype, num_step, fmt)``.
    Falls back cleanly to whitespace splitting on short synthetic lines.
    """
    raw = line.rstrip("\r\n")
    pos = raw.find("100C")
    value = 0.0
    num_nodes = 0
    ictype = 0
    num_step = 0
    fmt = 1

    parsed_fixed = False
    if pos >= 0:
        val_start = pos + 10
        val_end = pos + 22
        cnt_start = pos + 22
        cnt_end = pos + 34
        if len(raw) > val_start:
            val_chunk = raw[val_start:val_end].strip()
            if val_chunk:
                try:
                    value = _to_float(val_chunk)
                    parsed_fixed = True
                except ValueError:
                    parsed_fixed = False
        if parsed_fixed and len(raw) > cnt_start:
            cnt_chunk = raw[cnt_start:cnt_end].strip()
            if cnt_chunk:
                try:
                    num_nodes = max(0, int(cnt_chunk))
                except ValueError:
                    num_nodes = 0
        if parsed_fixed and len(raw) >= pos + 56:
            try:
                ictype = int(raw[pos + 54 : pos + 56].strip() or "0")
            except ValueError:
                ictype = 0
        if parsed_fixed and len(raw) >= pos + 61:
            try:
                num_step = int(raw[pos + 56 : pos + 61].strip() or "0")
            except ValueError:
                num_step = 0
        if parsed_fixed and len(raw) >= pos + 73:
            try:
                fmt = int(raw[pos + 71 : pos + 73].strip() or "1")
            except ValueError:
                fmt = 1

    if not parsed_fixed:
        tokens = raw.strip().split()
        try:
            value = _to_float(tokens[2])
        except (IndexError, ValueError):
            value = 0.0
        try:
            num_nodes = max(0, int(tokens[3]))
        except (IndexError, ValueError):
            num_nodes = 0
        try:
            fmt = int(tokens[-1]) if len(tokens) >= 7 else 1
        except ValueError:
            fmt = 1

    return value, num_nodes, ictype, num_step, fmt


def _parse_data_record(line: str) -> tuple[int, list[float]]:
    """Parse one ``-1 <node_id> <v1> <v2> ...`` fixed-column data line."""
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
                if offset < len(body):
                    tail_chunk = body[offset:].strip()
                    if tail_chunk:
                        values.append(_to_float(tail_chunk))
            except ValueError:
                values = []
            if values:
                return node_id, values

    parts = body.split()
    if len(parts) >= 2 and parts[0] == "-1":
        try:
            node_id = int(parts[1])
        except ValueError:
            return -1, []
        values = []
        for token in parts[2:]:
            try:
                values.append(_to_float(token))
            except ValueError:
                pass
        return node_id, values

    return -1, []


class RecordBlock(NamedTuple):
    """The ``-1`` records of one FRD block, in file order."""

    ids: np.ndarray
    values: np.ndarray
    lengths: np.ndarray


def _fixed_records(rows: list[str]) -> tuple[np.ndarray, np.ndarray] | None:
    """Vectorised parse of equal-width ``(A3, I10, nE12.5)`` records."""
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
    """Read the ``-1`` records from *start* to the closing ``-3`` record."""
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


def gather_records(
    block: RecordBlock | None, node_ids: np.ndarray, width: int
) -> tuple[np.ndarray, np.ndarray]:
    """Values of *block* for *node_ids*: an ``(n, width)`` array and a found mask."""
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


def _read_section_elements(lines: list[str], index: int) -> tuple[dict[str, list[list[int]]], int]:
    """Read elements from an ASCII FRD ``3C`` block (solids, shells, beams, 2D)."""
    blocks: dict[str, list[list[int]]] = {}
    while index < len(lines) and lines[index].strip() != "-3":
        header = lines[index].split()
        if len(header) < 3 or header[0] != "-1":
            raise ValueError("Invalid CalculiX FRD element header.")
        etype = int(header[2])
        spec = _FRD_CELL_TYPES.get(etype)
        if spec is None:
            raise ValueError(f"Unexpected CalculiX FRD element type {etype}.")
        name, width = spec
        index += 1
        connectivity: list[int] = []
        while index < len(lines) and lines[index].lstrip().startswith("-2"):
            record = lines[index].rstrip()
            connectivity.extend(
                int(record[col : col + 10])
                for col in range(3, len(record), 10)
                if record[col : col + 10].strip()
            )
            index += 1
        if len(connectivity) < width:
            raise ValueError(f"Incomplete FRD connectivity for {name}.")
        blocks.setdefault(name, []).append(connectivity[:width])
    return blocks, index + 1


def _compute_von_mises(stress: np.ndarray) -> np.ndarray:
    if stress.size == 0:
        return np.zeros(0, dtype=float)
    sxx, syy, szz, sxy, syz, szx = (stress[:, k] for k in range(6))
    return np.sqrt(
        np.maximum(
            0.5
            * (
                (sxx - syy) ** 2
                + (syy - szz) ** 2
                + (szz - sxx) ** 2
                + 6.0 * (sxy**2 + syz**2 + szx**2)
            ),
            0.0,
        )
    )


def _compute_equiv_strain(strain: np.ndarray) -> np.ndarray:
    if strain.size == 0:
        return np.zeros(0, dtype=float)
    exx, eyy, ezz, exy, eyz, ezx = (strain[:, k] for k in range(6))
    return np.sqrt(
        np.maximum(
            (2.0 / 9.0)
            * ((exx - eyy) ** 2 + (eyy - ezz) ** 2 + (ezz - exx) ** 2)
            + (4.0 / 3.0) * (exy**2 + eyz**2 + ezx**2),
            0.0,
        )
    )


def _extract_contact_fields(
    labels: list[str], records: RecordBlock, node_ids: np.ndarray
) -> dict[str, np.ndarray]:
    """Extract all contact fields including shear and slip magnitudes."""
    out: dict[str, np.ndarray] = {}
    if not labels:
        return out
    values, present = gather_records(records, node_ids, len(labels))
    if not np.any(present):
        return out
    mapping = (
        ("CPRESS", "contact_pressure_mpa"),
        ("COPEN", "contact_opening_mm"),
        ("CSHEAR1", "contact_shear1_mpa"),
        ("CSHEAR2", "contact_shear2_mpa"),
        ("CSLIP1", "contact_slip1_mm"),
        ("CSLIP2", "contact_slip2_mm"),
    )
    for label, key in mapping:
        if label in labels:
            out[key] = np.where(present, values[:, labels.index(label)], np.nan)
    if "contact_shear1_mpa" in out or "contact_shear2_mpa" in out:
        s1 = np.nan_to_num(out.get("contact_shear1_mpa", np.zeros(node_ids.size)), nan=0.0)
        s2 = np.nan_to_num(out.get("contact_shear2_mpa", np.zeros(node_ids.size)), nan=0.0)
        out["contact_shear_mpa"] = np.where(present, np.hypot(s1, s2), np.nan)
    if "contact_slip1_mm" in out or "contact_slip2_mm" in out:
        u1 = np.nan_to_num(out.get("contact_slip1_mm", np.zeros(node_ids.size)), nan=0.0)
        u2 = np.nan_to_num(out.get("contact_slip2_mm", np.zeros(node_ids.size)), nan=0.0)
        out["contact_slip_mm"] = np.where(present, np.hypot(u1, u2), np.nan)
    return out


def _read_binary_frd(
    raw_bytes: bytes,
    *,
    read_section_elements: bool = False,
) -> tuple[
    RecordBlock | None,
    dict[str, list[list[int]]],
    list[tuple[int, float, int, str, list[str], RecordBlock]],
]:
    """Parse a binary CalculiX FRD buffer (``FORMAT=2`` or ``FORMAT=3``)."""
    n_bytes = len(raw_bytes)
    pos = 0
    coords: RecordBlock | None = None
    element_blocks: dict[str, list[list[int]]] = {}
    raw_blocks: list[tuple[int, float, int, str, list[str], RecordBlock]] = []

    def _read_ascii_line() -> str:
        nonlocal pos
        nl = raw_bytes.find(b"\n", pos)
        if nl < 0:
            chunk = raw_bytes[pos:]
            pos = n_bytes
        else:
            chunk = raw_bytes[pos:nl]
            pos = nl + 1
        return chunk.decode("ascii", errors="replace").rstrip("\r")

    current_time = 0.0
    current_count = 0
    current_ictype = 0
    current_step = 0
    current_fmt = 2

    while pos < n_bytes:
        line = _read_ascii_line()
        stripped = line.strip()
        if not stripped or stripped == "9999":
            if stripped == "9999":
                break
            continue

        if stripped.startswith("2C"):
            tokens = stripped.split()
            n_nodes = int(tokens[1]) if len(tokens) >= 2 and tokens[1].isdigit() else 0
            fmt = int(tokens[-1]) if tokens and tokens[-1].isdigit() else 2
            if fmt in (2, 3) and n_nodes > 0:
                val_dtype = np.float64 if fmt == 3 else np.float32
                dt = np.dtype([("id", "<i4"), ("xyz", val_dtype, (3,))])
                byte_len = n_nodes * dt.itemsize
                arr = np.frombuffer(raw_bytes, dtype=dt, count=n_nodes, offset=pos)
                pos += byte_len
                ids = arr["id"].astype(np.int64)
                vals = arr["xyz"].astype(float)
                coords = RecordBlock(ids, vals, np.full(n_nodes, 3, dtype=np.int64))
            continue

        if stripped.startswith("3C"):
            tokens = stripped.split()
            n_elems = int(tokens[1]) if len(tokens) >= 2 and tokens[1].isdigit() else 0
            fmt = int(tokens[-1]) if tokens and tokens[-1].isdigit() else 2
            if fmt in (2, 3) and n_elems > 0:
                for _ in range(n_elems):
                    if pos + 16 > n_bytes:
                        break
                    _eid, etype, _grp, _mat = struct.unpack_from("<4i", raw_bytes, pos)
                    pos += 16
                    spec = _FRD_CELL_TYPES.get(etype)
                    if spec is None:
                        raise ValueError(f"Unsupported binary FRD element type {etype}.")
                    cname, width = spec
                    nodes_tuple = struct.unpack_from(f"<{width}i", raw_bytes, pos)
                    pos += 4 * width
                    if read_section_elements:
                        element_blocks.setdefault(cname, []).append(list(nodes_tuple))
            continue

        if stripped.startswith("100C"):
            current_time, current_count, current_ictype, num_step, current_fmt = (
                parse_100c_header(line)
            )
            current_step = num_step or (len(raw_blocks) + 1)
            continue

        if stripped.startswith("-4"):
            tokens = stripped.split()
            block_name = tokens[1].upper() if len(tokens) >= 2 else ""
            n_comp_hdr = int(tokens[2]) if len(tokens) >= 3 and tokens[2].isdigit() else 0
            labels: list[str] = []
            # Read all -5 component lines
            while pos < n_bytes:
                peek_nl = raw_bytes.find(b"\n", pos)
                peek_end = peek_nl if peek_nl >= 0 else n_bytes
                peek_line = raw_bytes[pos:peek_end].decode("ascii", errors="replace").strip()
                if peek_line.startswith("-5"):
                    _read_ascii_line()
                    parts = peek_line.split()
                    if len(parts) >= 2:
                        # Skip synthetic ALL component in binary payload count
                        if len(parts) >= 7 and parts[6].upper().endswith("ALL"):
                            continue
                        if parts[1].upper() == "ALL":
                            continue
                        labels.append(parts[1].upper())
                else:
                    break
            n_phys = len(labels) or max(1, n_comp_hdr - (1 if block_name in ("DISP", "FORC", "HFL") else 0))
            if current_fmt in (2, 3) and current_count > 0:
                # CalculiX binary 100C stores (int32 id, n_phys * float32) for FORMAT=2 & 3;
                # fall back to float64 if float32 does not align with the next ASCII marker.
                rec_f32 = np.dtype([("id", "<i4"), ("vals", "<f4", (n_phys,))])
                rec_f64 = np.dtype([("id", "<i4"), ("vals", "<f8", (n_phys,))])
                chosen = rec_f32
                end_f32 = pos + current_count * rec_f32.itemsize
                if current_fmt == 3 and end_f32 + 4 <= n_bytes:
                    next_head = raw_bytes[end_f32 : end_f32 + 12].lstrip()
                    if not (
                        next_head.startswith(b"100C")
                        or next_head.startswith(b"-4")
                        or next_head.startswith(b"9999")
                        or next_head.startswith(b"1P")
                    ):
                        chosen = rec_f64
                arr = np.frombuffer(raw_bytes, dtype=chosen, count=current_count, offset=pos)
                pos += current_count * chosen.itemsize
                ids = arr["id"].astype(np.int64)
                vals = arr["vals"].astype(float)
                if vals.ndim == 1:
                    vals = vals[:, None]
                rec_block = RecordBlock(ids, vals, np.full(current_count, n_phys, dtype=np.int64))
                raw_blocks.append(
                    (current_step, current_time, current_ictype, block_name, labels, rec_block)
                )
            continue

    return coords, element_blocks, raw_blocks


def _is_binary_frd(raw_bytes: bytes) -> bool:
    """Detect whether an FRD file uses binary format (``FORMAT=2`` or ``3``)."""
    # Scan only the first ~4 KB of header lines before 2C data starts.
    head = raw_bytes[:8192]
    idx = 0
    while idx < len(head):
        nl = head.find(b"\n", idx)
        if nl < 0:
            break
        line = head[idx:nl].decode("ascii", errors="replace").strip()
        idx = nl + 1
        if line.startswith("2C"):
            tokens = line.split()
            if tokens and tokens[-1] in ("2", "3"):
                return True
            return False
    return False


def _canonical_field_name(block_name: str, num_components: int) -> str:
    upper = block_name.upper()
    if upper in {"TOSTRAIN", "MESTRAIN", "ELSTRAIN", "STRAIN"}:
        return "STRAIN"
    if upper == "PE" and num_components <= 1:
        return "PEEQ"
    if upper in {"NDTEMP", "TEMP"}:
        return "TEMP"
    if upper in {"FLUX", "HFL"}:
        return "HFL"
    if upper in {"PDISP", "DISPI"}:
        return "DISPI"
    if upper in {"PSTRESS", "STRESSI"}:
        return "STRESSI"
    return upper


def _build_increment_snapshot(
    step_no: int,
    time_val: float,
    ictype: int,
    blocks: dict[str, tuple[list[str], RecordBlock]],
    node_ids: np.ndarray,
) -> dict[str, Any]:
    """Materialize one step/increment snapshot dictionary from raw FRD blocks."""
    snap: dict[str, Any] = {
        "step": int(step_no),
        "time": float(time_val),
        "ictype": int(ictype),
    }
    if "DISP" in blocks:
        snap["displacement"] = gather_records(blocks["DISP"][1], node_ids, 3)[0]
    if "DISPI" in blocks:
        snap["displacement_imag"] = gather_records(blocks["DISPI"][1], node_ids, 3)[0]
    if "STRESS" in blocks:
        st = gather_records(blocks["STRESS"][1], node_ids, 6)[0]
        snap["stress"] = st
        snap["von_mises"] = _compute_von_mises(st)
    if "STRESSI" in blocks:
        snap["stress_imag"] = gather_records(blocks["STRESSI"][1], node_ids, 6)[0]
    if "STRAIN" in blocks:
        sn = gather_records(blocks["STRAIN"][1], node_ids, 6)[0]
        snap["strain"] = sn
        snap["equiv_strain"] = _compute_equiv_strain(sn)
    if "FORC" in blocks:
        snap["nodal_force"] = gather_records(blocks["FORC"][1], node_ids, 3)[0]
    if "ENER" in blocks:
        snap["ener"] = gather_records(blocks["ENER"][1], node_ids, 1)[0][:, 0]
    if "PEEQ" in blocks:
        snap["peeq"] = gather_records(blocks["PEEQ"][1], node_ids, 1)[0][:, 0]
    if "ERROR" in blocks:
        snap["stress_error_pct"] = gather_records(blocks["ERROR"][1], node_ids, 1)[0][:, 0]
    if "TEMP" in blocks:
        snap["temperature"] = gather_records(blocks["TEMP"][1], node_ids, 1)[0][:, 0]
    if "HFL" in blocks:
        hfl = gather_records(blocks["HFL"][1], node_ids, 3)[0]
        snap["heat_flux"] = hfl
        snap["heat_flux_mag"] = np.linalg.norm(hfl, axis=1)
    if "RFL" in blocks:
        snap["reaction_heat_flux"] = gather_records(blocks["RFL"][1], node_ids, 1)[0][:, 0]
    if "CONTACT" in blocks:
        c_labels, c_rec = blocks["CONTACT"]
        c_fields = _extract_contact_fields(c_labels, c_rec, node_ids)
        if c_fields:
            snap["contact_fields"] = c_fields
    return snap


def read_frd(
    path: str | Path,
    *,
    required_fields: tuple[str, ...] = (),
    read_section_elements: bool = False,
    collect_all_increments: bool = True,
) -> FrdResult:
    """Parse an ASCII or Binary CalculiX FRD file and return normalized fields.

    Preserves all historical return keys (using the final increment) while also
    returning ``increments`` (all step/increment snapshots), full contact fields
    (including shear and slip), thermal fields (``temperature``, ``heat_flux``,
    ``reaction_heat_flux``), and harmonic imaginary fields when present.
    """
    path = Path(path)
    raw_bytes = path.read_bytes()

    required = {
        "DISP": (3, "displacement"),
        "STRESS": (6, "stress"),
        "STRAIN": (6, "strain"),
        "FORC": (3, "nodal force"),
        "ENER": (1, "strain-energy density"),
        "PEEQ": (1, "equivalent plastic strain"),
        "TEMP": (1, "temperature"),
        "HFL": (3, "heat flux"),
    }

    coords: RecordBlock | None = None
    element_blocks: dict[str, list[list[int]]] = {}
    parsed_raw_blocks: list[tuple[int, float, int, str, list[str], RecordBlock]] = []

    if _is_binary_frd(raw_bytes):
        coords, element_blocks, parsed_raw_blocks = _read_binary_frd(
            raw_bytes, read_section_elements=read_section_elements
        )
    else:
        text = raw_bytes.decode("utf-8", errors="replace")
        lines = text.splitlines()
        idx = 0
        current_block: str | None = None
        current_components = 0
        current_time = 0.0
        current_ictype = 0
        current_step = 0
        current_count = 0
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
                current_time, current_count, current_ictype, num_step, _fmt = (
                    parse_100c_header(line)
                )
                current_step = num_step or (len(parsed_raw_blocks) + 1)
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
                tokens = stripped.split()
                if len(tokens) >= 2:
                    lbl = tokens[1].upper()
                    if current_block == "CONTACT" or lbl != "ALL":
                        labels.append(lbl)
                idx += 1
                continue

            if stripped.startswith("-1") and current_block:
                num_components = current_components or _guess_component_count(current_block)
                block_data, idx = read_record_block(lines, idx, num_components, current_count)
                parsed_raw_blocks.append(
                    (
                        current_step,
                        current_time,
                        current_ictype,
                        current_block,
                        list(labels),
                        block_data,
                    )
                )
                current_block = None
                current_components = 0
                continue

            idx += 1

    if coords is not None:
        keep = coords.lengths >= 3
        reversed_ids = coords.ids[keep][::-1]
        node_ids, first = np.unique(reversed_ids, return_index=True)
        nodes = np.ascontiguousarray(coords.values[keep][::-1][first, :3])
    else:
        node_ids = np.zeros(0, dtype=np.int64)
        nodes = np.zeros((0, 3), dtype=float)
    if coords is None or node_ids.size == 0:
        raise ValueError(f"FRD file {path} contained no nodal coordinates.")

    steps: list[FrdStep] = []
    checked_blocks: dict[str, tuple[float, RecordBlock]] = {}
    last_blocks: dict[str, tuple[float, list[str], RecordBlock]] = {}
    increment_groups: list[tuple[int, float, int, dict[str, tuple[list[str], RecordBlock]]]] = []

    for step_no, time_val, ictype, raw_name, blabels, block_data in parsed_raw_blocks:
        canon = _canonical_field_name(raw_name, block_data.values.shape[1] if block_data.values.ndim == 2 else 0)
        steps.append({"step": len(steps) + 1, "name": str(raw_name), "time": float(time_val)})
        if canon in required_fields:
            checked_blocks[canon] = (time_val, block_data)
        last_blocks[canon] = (time_val, blabels, block_data)

        if collect_all_increments:
            # Group consecutive blocks sharing the same (time, ictype) into one increment
            if (
                increment_groups
                and abs(increment_groups[-1][1] - time_val) <= 1e-12
                and increment_groups[-1][2] == ictype
                and canon not in increment_groups[-1][3]
            ):
                increment_groups[-1][3][canon] = (blabels, block_data)
            else:
                increment_groups.append(
                    (step_no, time_val, ictype, {canon: (blabels, block_data)})
                )

    final_time = max((step["time"] for step in steps), default=0.0)
    for field in required_fields:
        width, label = required[field]
        ftime, records = checked_blocks.get(field, (None, None))
        if ftime != final_time:
            raise ValueError(f"CalculiX FRD is missing {label} ({field}) at the final increment.")
        if not gather_records(records, node_ids, width)[1].all():
            raise ValueError(f"CalculiX FRD has incomplete {label} ({field}) at the final increment.")

    n_nodes = node_ids.size
    displacement = (
        gather_records(last_blocks["DISP"][2], node_ids, 3)[0]
        if "DISP" in last_blocks
        else np.zeros((n_nodes, 3), dtype=float)
    )
    displacement_imag = (
        gather_records(last_blocks["DISPI"][2], node_ids, 3)[0]
        if "DISPI" in last_blocks
        else np.zeros((0, 3), dtype=float)
    )

    stress = (
        gather_records(last_blocks["STRESS"][2], node_ids, 6)[0]
        if "STRESS" in last_blocks
        else np.zeros((n_nodes, 6), dtype=float)
    )
    stress_imag = (
        gather_records(last_blocks["STRESSI"][2], node_ids, 6)[0]
        if "STRESSI" in last_blocks
        else np.zeros((0, 6), dtype=float)
    )
    von_mises = (
        _compute_von_mises(stress)
        if "STRESS" in last_blocks and last_blocks["STRESS"][2].ids.size
        else np.zeros(n_nodes, dtype=float)
    )

    strain = np.zeros((0, 6), dtype=float)
    equiv_strain = np.zeros(0, dtype=float)
    if "STRAIN" in last_blocks and last_blocks["STRAIN"][2].ids.size:
        strain = gather_records(last_blocks["STRAIN"][2], node_ids, 6)[0]
        equiv_strain = _compute_equiv_strain(strain)

    stress_error_pct = np.zeros(0, dtype=float)
    if "ERROR" in last_blocks and last_blocks["ERROR"][2].ids.size:
        stress_error_pct = gather_records(last_blocks["ERROR"][2], node_ids, 1)[0][:, 0]

    ener = (
        gather_records(last_blocks["ENER"][2], node_ids, 1)[0][:, 0]
        if "ENER" in last_blocks
        else np.zeros(n_nodes, dtype=float)
    )
    nodal_force = (
        gather_records(last_blocks["FORC"][2], node_ids, 3)[0]
        if "FORC" in last_blocks
        else np.zeros((n_nodes, 3), dtype=float)
    )

    peeq = np.zeros(0, dtype=float)
    if "PEEQ" in last_blocks and last_blocks["PEEQ"][2].ids.size:
        peeq = gather_records(last_blocks["PEEQ"][2], node_ids, 1)[0][:, 0]

    temperature = np.zeros(0, dtype=float)
    if "TEMP" in last_blocks and last_blocks["TEMP"][2].ids.size:
        temperature = gather_records(last_blocks["TEMP"][2], node_ids, 1)[0][:, 0]

    heat_flux = np.zeros((0, 3), dtype=float)
    heat_flux_mag = np.zeros(0, dtype=float)
    if "HFL" in last_blocks and last_blocks["HFL"][2].ids.size:
        heat_flux = gather_records(last_blocks["HFL"][2], node_ids, 3)[0]
        heat_flux_mag = np.linalg.norm(heat_flux, axis=1)

    reaction_heat_flux = np.zeros(0, dtype=float)
    if "RFL" in last_blocks and last_blocks["RFL"][2].ids.size:
        reaction_heat_flux = gather_records(last_blocks["RFL"][2], node_ids, 1)[0][:, 0]

    contact_fields: dict[str, np.ndarray] = {}
    if "CONTACT" in last_blocks:
        c_time, c_labels, c_rec = last_blocks["CONTACT"]
        if c_time == final_time and c_labels:
            contact_fields = _extract_contact_fields(c_labels, c_rec, node_ids)

    increments: list[dict[str, Any]] = []
    if collect_all_increments and increment_groups:
        for inc_step, inc_time, inc_ictype, grp_blocks in increment_groups:
            increments.append(
                _build_increment_snapshot(inc_step, inc_time, inc_ictype, grp_blocks, node_ids)
            )

    cell_blocks: list[tuple[str, np.ndarray]] = []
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
        "displacement_imag": displacement_imag,
        "stress": stress,
        "stress_imag": stress_imag,
        "von_mises": von_mises,
        "strain": strain,
        "equiv_strain": equiv_strain,
        "stress_error_pct": stress_error_pct,
        "nodal_force": nodal_force,
        "ener": ener,
        "peeq": peeq,
        "temperature": temperature,
        "heat_flux": heat_flux,
        "heat_flux_mag": heat_flux_mag,
        "reaction_heat_flux": reaction_heat_flux,
        "steps": steps,
        "increments": increments,
        "contact_fields": contact_fields,
        "cell_blocks": cell_blocks,
    }


def _guess_component_count(block_name: str) -> int:
    """Fallback component count when CCX omits the value from the ``-4`` header."""
    return {
        "DISP": 3,
        "DISPI": 3,
        "STRESS": 6,
        "STRESSI": 6,
        "TOSTRAIN": 6,
        "MESTRAIN": 6,
        "ELSTRAIN": 6,
        "FORC": 3,
        "PE": 1,
        "PEEQ": 1,
        "ENER": 1,
        "TEMP": 1,
        "NDTEMP": 1,
        "HFL": 3,
        "RFL": 1,
    }.get(block_name.upper(), 1)
