# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Read the tables of a CalculiX ``.dat`` file: modes, buckling factors and the forces of node sets."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

# A title is written with a space between its letters.
_TITLES = {
    "EIGENVALUEOUTPUT": "eigenvalues",
    "PARTICIPATIONFACTORS": "participation",
    "EFFECTIVEMODALMASS": "effective_mass",
    "TOTALEFFECTIVEMASS": "totals",
    "FRACTIONOFTOTALS": "fractions",
    "BUCKLINGFACTOROUTPUT": "buckling",
}
_FORCES = re.compile(r"forces \(fx,fy,fz\) for set (\S+) and time\s+(\S+)", re.IGNORECASE)


def _number(token: str) -> float:
    """A Fortran number. With an exponent of three digits it is written without the E."""
    try:
        return float(token)
    except ValueError:
        return float(re.sub(r"(?<=\d)[dD]?([+-]\d+)$", r"E\1", token))


def _numbers(line: str) -> list[float] | None:
    """The numbers of a table row, or None for a line of text."""
    try:
        return [_number(token) for token in line.split()]
    except ValueError:
        return None


def read_dat(path: str | Path) -> dict[str, Any]:
    """The tables of a ``.dat`` file; those that it does not hold are left out.

    - ``eigenvalues``: natural frequencies, with the participation factors and effective masses in
      the directions x, y, z, rx, ry, rz. ``modal_mass_totals`` is the mass of the model in these
      directions and ``modal_mass_fractions`` the share of all modes in it.
    - ``complex_eigenvalues``: frequencies with their growth rates.
    - ``buckling_factors``
    - ``printed_forces``: for each node set a list of times with the forces of its nodes.
    """
    path = Path(path)
    found: dict[str, Any] = {}
    if not path.is_file():
        return found
    section, forces = "", []
    modes: dict[int, dict[str, Any]] = {}  # Those of the last table.
    with path.open(encoding="ascii", errors="replace") as stream:
        for line in stream:
            row = _numbers(line)
            if row == []:
                continue
            if row is None:
                title = _TITLES.get("".join(line.split()).upper())
                header = _FORCES.search(line)
                if header:
                    section, forces = "forces", []
                    found.setdefault("printed_forces", {}).setdefault(header.group(1), []).append(
                        {"time": _number(header.group(2)), "rows": forces})
                elif title:
                    section = title
                    if title == "eigenvalues":
                        modes = {}
                elif section == "forces":
                    section = ""
            elif section == "forces" and len(row) == 4:
                forces.append((int(row[0]), row[1:]))
            elif section == "eigenvalues" and len(row) == 5:
                mode = modes[int(row[0])] = {
                    "mode": int(row[0]), "eigenvalue": row[1], "frequency_rad_s": row[2], "frequency_hz": row[3]}
                found.setdefault("eigenvalues", []).append(mode)
            elif section == "eigenvalues" and len(row) == 4:
                found.setdefault("complex_eigenvalues", []).append({
                    "mode": int(row[0]), "freq_rad_real": row[1], "freq_hz_real": row[2],
                    "freq_rad_imag": row[3], "freq_hz_imag": row[3] / (2.0 * math.pi)})
            elif section == "buckling" and len(row) == 2:
                found.setdefault("buckling_factors", []).append({"mode": int(row[0]), "factor": row[1]})
            elif section in ("participation", "effective_mass") and len(row) == 7 and int(row[0]) in modes:
                modes[int(row[0])][section] = row[1:]
            elif section == "totals" and len(row) == 6:
                found["modal_mass_totals"] = row
                _add_mass_shares(modes.values(), row)
            elif section == "fractions" and len(row) == 6:
                found["modal_mass_fractions"] = row
    return found


def _add_mass_shares(modes: Any, totals: list[float]) -> None:
    """Percentages of the mass of the model. The effective masses of the found modes add up to less."""
    for mode in modes:
        if "effective_mass" in mode:
            mode["effective_mass_pct"] = [
                100.0 * mass / total if abs(total) > 1e-30 else 0.0
                for mass, total in zip(mode["effective_mass"], totals)]
