# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""CalculiX ``.dat`` tabular history, section-print, contact-print, and eigenvalue parser."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any


_TIME_RE = re.compile(r"time\s+([+-]?\d+(?:\.\d*)?(?:[EeDd][+-]?\d+)?)", re.IGNORECASE)
_SET_RE = re.compile(r"for\s+set\s+(\S+)\s+and\s+time", re.IGNORECASE)
_SURF_PAIR_RE = re.compile(
    r"for\s+surface\s+(\S+)\s+and\s+surface\s+(\S+)\s+and\s+time", re.IGNORECASE
)
_SURF_SINGLE_RE = re.compile(r"for\s+surface\s+(\S+)\s+and\s+time", re.IGNORECASE)


def _f(token: str) -> float:
    text = token.strip().replace("D", "E").replace("d", "e")
    try:
        return float(text)
    except ValueError:
        for idx in range(len(text) - 1, 0, -1):
            if text[idx] in "+-" and text[idx - 1].isdigit():
                return float(text[:idx] + "E" + text[idx:])
        raise


def _parse_floats(tokens: list[str]) -> list[float] | None:
    vals: list[float] = []
    for tok in tokens:
        try:
            vals.append(_f(tok))
        except ValueError:
            return None
    return vals


def parse_calculix_dat(dat_path: str | Path) -> dict[str, Any]:
    """Parse structured history and summary blocks from a CalculiX ``.dat`` file.

    Extracts:
    - ``section_forces``: ``*SECTION PRINT`` (``SOF``, ``SOM``, ``SOAREA``) per surface & time
    - ``contact_history``: ``*CONTACT PRINT`` (``CF``, ``CDIS``, ``CSTR``, ``CELS``, ``CNUM``)
    - ``node_history``: ``*NODE PRINT`` (``U``, ``RF``, ``NT``, ``RFL``) per node set & time
    - ``element_history``: ``*EL PRINT`` (``S``, ``E``, ``PEEQ``, ``ENER``, ``EVOL``, ``HFL``)
    - ``buckling_factors``: ``*BUCKLE`` buckling load factors
    - ``eigenvalues``: ``*FREQUENCY`` natural frequencies
    - ``complex_eigenvalues``: ``*COMPLEX FREQUENCY`` real/imaginary eigenvalue pairs
    - ``total_force`` / ``total_energy``: summary totals when printed with ``TOTALS=YES``
    """
    path = Path(dat_path)
    result: dict[str, Any] = {
        "section_forces": {},
        "contact_history": {},
        "node_history": {},
        "element_history": {},
        "buckling_factors": [],
        "eigenvalues": [],
        "complex_eigenvalues": [],
        "totals": [],
    }
    if not path.is_file():
        return result

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    n_lines = len(lines)
    idx = 0

    while idx < n_lines:
        raw = lines[idx]
        stripped = raw.strip()
        lower = stripped.lower()
        compact = lower.replace(" ", "")

        # 1. Buckling factor table
        if "bucklingfactor" in compact:
            idx += 1
            while idx < n_lines:
                row = lines[idx].strip()
                if not row:
                    if result["buckling_factors"]:
                        break
                    idx += 1
                    continue
                toks = row.split()
                if len(toks) >= 2 and toks[0].isdigit():
                    try:
                        mode_no = int(toks[0])
                        factor = _f(toks[1])
                        result["buckling_factors"].append(
                            {"mode": mode_no, "factor": factor}
                        )
                    except ValueError:
                        break
                    idx += 1
                    continue
                if any(k in row.lower() for k in ("mode", "no", "buckling", "factor")):
                    idx += 1
                    continue
                break
            continue

        # 2. Complex eigenvalue output (*COMPLEX FREQUENCY)
        if "complexeigenvalueoutput" in compact:
            idx += 1
            while idx < n_lines:
                row = lines[idx].strip()
                if not row:
                    if result["complex_eigenvalues"]:
                        break
                    idx += 1
                    continue
                toks = row.split()
                if len(toks) >= 5 and toks[0].isdigit():
                    vals = _parse_floats(toks[1:5])
                    if vals is not None:
                        result["complex_eigenvalues"].append(
                            {
                                "mode": int(toks[0]),
                                "eigenvalue_real": vals[0],
                                "eigenvalue_imag": vals[1],
                                "freq_rad_real": vals[2],
                                "freq_rad_imag": vals[3],
                                "freq_hz_imag": vals[3] / (2.0 * math.pi),
                            }
                        )
                        idx += 1
                        continue
                if any(k in row.lower() for k in ("mode", "real", "imag", "part", "eigenvalue", "freq", "rad", "cycles")):
                    idx += 1
                    continue
                break
            continue

        # 3. Eigenvalue output (*FREQUENCY or *COMPLEX FREQUENCY)
        if "eigenvalueoutput" in compact and "complex" not in compact:
            idx += 1
            has_eigenval_col = False
            is_complex_table = False
            got_rows = False
            while idx < n_lines:
                row = lines[idx].strip()
                if not row:
                    if got_rows:
                        break
                    idx += 1
                    continue
                toks = row.split()
                if len(toks) >= 4 and toks[0].isdigit():
                    vals = _parse_floats(toks[1:])
                    if vals is not None:
                        got_rows = True
                        if is_complex_table and len(vals) >= 3:
                            result["complex_eigenvalues"].append(
                                {
                                    "mode": int(toks[0]),
                                    "freq_rad_real": vals[0],
                                    "freq_hz_real": vals[1],
                                    "freq_rad_imag": vals[2],
                                    "freq_hz_imag": vals[3] if len(vals) >= 4 else vals[2] / (2.0 * math.pi),
                                }
                            )
                        elif len(vals) >= 3:
                            result["eigenvalues"].append(
                                {
                                    "mode": int(toks[0]),
                                    "eigenvalue": vals[0],
                                    "frequency_rad_s": vals[1],
                                    "frequency_hz": vals[2],
                                }
                            )
                        idx += 1
                        continue
                low_r = row.lower()
                if any(k in low_r for k in ("mode", "eigenvalue", "freq", "real", "imag", "rad", "cycles", "part")):
                    if "eigenvalue" in low_r:
                        has_eigenval_col = True
                    if not has_eigenval_col and "imaginary" in low_r:
                        is_complex_table = True
                    idx += 1
                    continue
                break
            continue

        # 4. *SECTION PRINT (SOF / SOM / SOAREA)
        if "statistics for surface set" in lower or (
            "for surface" in lower
            and any(k in lower for k in ("total surface force", "moment about", "area"))
        ):
            m_time = _TIME_RE.search(stripped)
            time_val = _f(m_time.group(1)) if m_time else 0.0
            m_surf = re.search(r"surface\s+(?:set\s+)?(\S+)", stripped, re.IGNORECASE)
            surf_name = m_surf.group(1).rstrip(",") if m_surf else "SURFACE"
            sec_entry = result["section_forces"].setdefault(surf_name, [])
            # Find or create entry at this time
            rec = None
            for existing in reversed(sec_entry):
                if abs(existing["time"] - time_val) <= 1e-12:
                    rec = existing
                    break
            if rec is None:
                rec = {"time": time_val}
                sec_entry.append(rec)

            idx += 1
            while idx < n_lines:
                row = lines[idx].strip()
                row_l = row.lower()
                if not row:
                    idx += 1
                    continue
                if "statistics for" in row_l or "for set" in row_l or "for surface" in row_l:
                    break
                if "total surface force" in row_l:
                    idx += 1
                    while idx < n_lines and not lines[idx].strip():
                        idx += 1
                    if idx < n_lines:
                        vals = _parse_floats(lines[idx].strip().split())
                        if vals and len(vals) >= 3:
                            rec["force"] = vals[:3]
                            rec["force_magnitude"] = math.sqrt(sum(v * v for v in vals[:3]))
                            idx += 1
                            continue
                elif "moment about origin" in row_l:
                    idx += 1
                    while idx < n_lines and not lines[idx].strip():
                        idx += 1
                    if idx < n_lines:
                        vals = _parse_floats(lines[idx].strip().split())
                        if vals and len(vals) >= 3:
                            rec["moment_origin"] = vals[:3]
                            idx += 1
                            continue
                elif "moment about" in row_l:
                    idx += 1
                    while idx < n_lines and not lines[idx].strip():
                        idx += 1
                    if idx < n_lines:
                        vals = _parse_floats(lines[idx].strip().split())
                        if vals and len(vals) >= 3:
                            rec["moment_cg"] = vals[:3]
                            rec["moment_magnitude"] = math.sqrt(sum(v * v for v in vals[:3]))
                            idx += 1
                            continue
                elif "center of gravity" in row_l:
                    idx += 1
                    while idx < n_lines and not lines[idx].strip():
                        idx += 1
                    if idx < n_lines:
                        vals = _parse_floats(lines[idx].strip().split())
                        if vals and len(vals) >= 3:
                            rec["center"] = vals[:3]
                            idx += 1
                            continue
                elif "mean normal" in row_l:
                    idx += 1
                    while idx < n_lines and not lines[idx].strip():
                        idx += 1
                    if idx < n_lines:
                        vals = _parse_floats(lines[idx].strip().split())
                        if vals and len(vals) >= 3:
                            rec["normal"] = vals[:3]
                            idx += 1
                            continue
                elif "moment about center of gravity" in row_l or "moment about" in row_l:
                    idx += 1
                    while idx < n_lines and not lines[idx].strip():
                        idx += 1
                    if idx < n_lines:
                        vals = _parse_floats(lines[idx].strip().split())
                        if vals and len(vals) >= 3:
                            rec["moment"] = vals[:3]
                            rec["moment_magnitude"] = math.sqrt(sum(v * v for v in vals[:3]))
                            idx += 1
                            continue
                elif "area" in row_l and len(row.split()) <= 5:
                    idx += 1
                    while idx < n_lines and not lines[idx].strip():
                        idx += 1
                    if idx < n_lines:
                        vals = _parse_floats(lines[idx].strip().split())
                        if vals:
                            rec["area"] = vals[0]
                            idx += 1
                            continue
                else:
                    # Single-line numeric value following a direct header
                    vals = _parse_floats(row.split())
                    if vals is None:
                        break
                    if len(vals) == 1 and "area" not in rec:
                        rec["area"] = vals[0]
                    elif len(vals) == 3 and "force" not in rec:
                        rec["force"] = vals[:3]
                        rec["force_magnitude"] = math.sqrt(sum(v * v for v in vals[:3]))
                    idx += 1
            continue

        # 5. *CONTACT PRINT (CF / CDIS / CSTR / CELS / CNUM)
        if ("total contact force" in lower or "contact elements" in lower
                or "contact spring energy" in lower
                or ("relative contact displacement" in lower)
                or ("contact stress" in lower)):
            m_time = _TIME_RE.search(stripped)
            time_val = _f(m_time.group(1)) if m_time else 0.0
            m_pair = _SURF_PAIR_RE.search(stripped)
            if m_pair:
                key = f"{m_pair.group(1)} <-> {m_pair.group(2)}"
            else:
                m_single = _SURF_SINGLE_RE.search(stripped)
                key = m_single.group(1) if m_single else "CONTACT"
            ch = result["contact_history"].setdefault(key, [])
            rec = None
            for existing in reversed(ch):
                if abs(existing["time"] - time_val) <= 1e-12:
                    rec = existing
                    break
            if rec is None:
                rec = {"time": time_val}
                ch.append(rec)

            idx += 1
            while idx < n_lines and not lines[idx].strip():
                idx += 1
            if "total contact force" in lower and idx < n_lines:
                vals = _parse_floats(lines[idx].strip().split())
                if vals and len(vals) >= 3:
                    rec["force"] = vals[:3]
                    rec["force_magnitude"] = math.sqrt(sum(v * v for v in vals[:3]))
                    idx += 1
            elif "contact spring energy" in lower and idx < n_lines:
                vals = _parse_floats(lines[idx].strip().split())
                if vals:
                    rec["energy"] = vals[0]
                    idx += 1
            elif "contact elements" in lower and idx < n_lines:
                toks = lines[idx].strip().split()
                if toks and toks[0].isdigit():
                    rec["num_contact_elements"] = int(toks[0])
                    idx += 1
            else:
                # Per-slave-node contact displacement or stress table
                rows_tbl: list[list[float]] = []
                while idx < n_lines:
                    row = lines[idx].strip()
                    if not row:
                        break
                    toks = row.split()
                    if len(toks) >= 2 and toks[0].isdigit():
                        vals = _parse_floats(toks[1:])
                        if vals is not None:
                            rows_tbl.append([float(int(toks[0])), *vals])
                            idx += 1
                            continue
                    break
                if rows_tbl:
                    tag = "cdis" if "displacement" in lower else "cstr"
                    rec[tag] = rows_tbl
            continue

        # 6. *NODE PRINT / *EL PRINT blocks: "<quantity> (...) for set <SET> and time <T>"
        m_set = _SET_RE.search(stripped)
        m_time = _TIME_RE.search(stripped)
        if m_set and m_time:
            set_name = m_set.group(1)
            time_val = _f(m_time.group(1))
            quantity = stripped[: m_set.start()].strip()
            is_element = any(
                k in lower
                for k in ("stresses", "strains", "equivalent plastic", "internal energy",
                          "volume", "heat flux", "element")
            )
            bucket = result["element_history"] if is_element else result["node_history"]
            series = bucket.setdefault(f"{set_name}:{quantity}", [])
            rows_data: list[dict[str, Any]] = []
            total_vals: list[float] | None = None
            idx += 1
            while idx < n_lines:
                row = lines[idx].strip()
                row_l = row.lower()
                if not row:
                    if rows_data or total_vals is not None:
                        idx += 1
                        break
                    idx += 1
                    continue
                if row_l.startswith("total "):
                    # Next line or same line holds total values
                    same_vals = _parse_floats(row.split()[1:])
                    if same_vals:
                        total_vals = same_vals
                    elif idx + 1 < n_lines:
                        next_vals = _parse_floats(lines[idx + 1].strip().split())
                        if next_vals:
                            total_vals = next_vals
                            idx += 1
                    idx += 1
                    break
                toks = row.split()
                if len(toks) >= 2 and toks[0].isdigit():
                    if is_element and len(toks) >= 3 and toks[1].isdigit():
                        vals = _parse_floats(toks[2:])
                        if vals is not None:
                            rows_data.append({"id": int(toks[0]), "ip": int(toks[1]), "values": vals})
                            idx += 1
                            continue
                    vals = _parse_floats(toks[1:])
                    if vals is not None:
                        rows_data.append({"id": int(toks[0]), "values": vals})
                        idx += 1
                        continue
                break
            entry: dict[str, Any] = {
                "time": time_val,
                "set": set_name,
                "quantity": quantity,
                "rows": rows_data,
            }
            if total_vals is not None:
                entry["total"] = total_vals
                result["totals"].append(
                    {"time": time_val, "set": set_name, "quantity": quantity, "values": total_vals}
                )
            series.append(entry)
            continue

        idx += 1

    return result
