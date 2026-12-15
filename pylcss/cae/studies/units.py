# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Consistent engineering unit systems and automatic quantity conversion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class UnitSystemSpec:
    """Self-consistent FEA unit system (F = m * a, sigma = F / L^2)."""

    key: str
    label: str
    length: str
    mass: str
    time: str
    force: str
    stress: str
    density: str
    temperature: str
    power: str
    conductivity: str
    specific_heat: str
    heat_flux: str
    film_coeff: str
    # Scale factors relative to PyLCSS canonical mm-t-s-MPa-N-mW-C:
    # value_in_canonical = value_in_this_system * to_canonical[quantity]
    to_canonical: dict[str, float]


UNIT_SYSTEMS: dict[str, UnitSystemSpec] = {
    "mm-t-s-MPa-N": UnitSystemSpec(
        key="mm-t-s-MPa-N",
        label="mm, tonne, s, N, MPa, mW, °C (Default)",
        length="mm",
        mass="t",
        time="s",
        force="N",
        stress="MPa",
        density="t/mm³",
        temperature="°C",
        power="mW",
        conductivity="mW/(mm·K)",
        specific_heat="mJ/(t·K)",
        heat_flux="mW/mm²",
        film_coeff="mW/(mm²·K)",
        to_canonical={
            "length": 1.0,
            "area": 1.0,
            "volume": 1.0,
            "mass": 1.0,
            "time": 1.0,
            "force": 1.0,
            "moment": 1.0,
            "stress": 1.0,
            "pressure": 1.0,
            "density": 1.0,
            "stiffness": 1.0,
            "acceleration": 1.0,
            "velocity": 1.0,
            "frequency": 1.0,
            "temperature_delta": 1.0,
            "power": 1.0,
            "conductivity": 1.0,
            "specific_heat": 1.0,
            "heat_flux": 1.0,
            "film_coeff": 1.0,
        },
    ),
    "m-kg-s-Pa-N": UnitSystemSpec(
        key="m-kg-s-Pa-N",
        label="m, kg, s, N, Pa, W, K (SI)",
        length="m",
        mass="kg",
        time="s",
        force="N",
        stress="Pa",
        density="kg/m³",
        temperature="K",
        power="W",
        conductivity="W/(m·K)",
        specific_heat="J/(kg·K)",
        heat_flux="W/m²",
        film_coeff="W/(m²·K)",
        to_canonical={
            "length": 1e3,          # 1 m = 1000 mm
            "area": 1e6,            # 1 m² = 1e6 mm²
            "volume": 1e9,          # 1 m³ = 1e9 mm³
            "mass": 1e-3,           # 1 kg = 1e-3 tonne
            "time": 1.0,
            "force": 1.0,           # 1 N = 1 N
            "moment": 1e3,          # 1 N·m = 1000 N·mm
            "stress": 1e-6,         # 1 Pa = 1e-6 MPa
            "pressure": 1e-6,
            "density": 1e-12,       # 1 kg/m³ = 1e-12 t/mm³
            "stiffness": 1e-3,      # 1 N/m = 1e-3 N/mm
            "acceleration": 1e3,    # 1 m/s² = 1000 mm/s²
            "velocity": 1e3,        # 1 m/s = 1000 mm/s
            "frequency": 1.0,
            "temperature_delta": 1.0,
            "power": 1e3,           # 1 W = 1000 mW
            "conductivity": 1.0,    # 1 W/(m·K) = 1 mW/(mm·K)
            "specific_heat": 1e6,   # 1 J/(kg·K) = 1e6 mJ/(t·K)
            "heat_flux": 1e-3,      # 1 W/m² = 1e-3 mW/mm²
            "film_coeff": 1e-3,     # 1 W/(m²·K) = 1e-3 mW/(mm²·K)
        },
    ),
    "mm-kg-ms-GPa-kN": UnitSystemSpec(
        key="mm-kg-ms-GPa-kN",
        label="mm, kg, ms, kN, GPa, °C (Explicit / Crash)",
        length="mm",
        mass="kg",
        time="ms",
        force="kN",
        stress="GPa",
        density="kg/mm³",
        temperature="°C",
        power="W",
        conductivity="W/(mm·K)",
        specific_heat="J/(kg·K)",
        heat_flux="W/mm²",
        film_coeff="W/(mm²·K)",
        to_canonical={
            "length": 1.0,
            "area": 1.0,
            "volume": 1.0,
            "mass": 1e-3,
            "time": 1e-3,
            "force": 1e3,
            "moment": 1e3,
            "stress": 1e3,
            "pressure": 1e3,
            "density": 1e-3,
            "stiffness": 1e3,
            "acceleration": 1e6,
            "velocity": 1e3,
            "frequency": 1e3,
            "temperature_delta": 1.0,
            "power": 1e3,
            "conductivity": 1e3,
            "specific_heat": 1e6,
            "heat_flux": 1e3,
            "film_coeff": 1e3,
        },
    ),
    "in-lbf-s-psi": UnitSystemSpec(
        key="in-lbf-s-psi",
        label="in, lbf·s²/in, s, lbf, psi, °F (Imperial)",
        length="in",
        mass="slinch",
        time="s",
        force="lbf",
        stress="psi",
        density="slinch/in³",
        temperature="°F",
        power="lbf·in/s",
        conductivity="lbf/(s·°F)",
        specific_heat="in²/(s²·°F)",
        heat_flux="lbf/(in·s)",
        film_coeff="lbf/(in·s·°F)",
        to_canonical={
            "length": 25.4,
            "area": 25.4**2,
            "volume": 25.4**3,
            "mass": 0.175126835,            # 1 lbf*s^2/in = 175.126835 kg = 0.175126835 t
            "time": 1.0,
            "force": 4.4482216152605,
            "moment": 4.4482216152605 * 25.4,
            "stress": 0.006894757293168,    # 1 psi = 0.006894757 MPa
            "pressure": 0.006894757293168,
            "density": 0.175126835 / (25.4**3),
            "stiffness": 4.4482216152605 / 25.4,
            "acceleration": 25.4,
            "velocity": 25.4,
            "frequency": 1.0,
            "temperature_delta": 5.0 / 9.0,
            "power": 4.4482216152605 * 25.4,
            "conductivity": 4.4482216152605 * (9.0 / 5.0),
            "specific_heat": (25.4**2) * (9.0 / 5.0),
            "heat_flux": 4.4482216152605 / 25.4,
            "film_coeff": (4.4482216152605 / 25.4) * (9.0 / 5.0),
        },
    ),
}

UNIT_SYSTEM_KEYS = tuple(UNIT_SYSTEMS.keys())


def get_unit_system(key: str | None) -> UnitSystemSpec:
    return UNIT_SYSTEMS.get(str(key or "mm-t-s-MPa-N"), UNIT_SYSTEMS["mm-t-s-MPa-N"])


def convert_quantity(
    value: float,
    quantity: str,
    from_system: str,
    to_system: str = "mm-t-s-MPa-N",
) -> float:
    """Convert scalar *value* of *quantity* from *from_system* to *to_system*."""
    if from_system == to_system:
        return float(value)
    src = get_unit_system(from_system)
    dst = get_unit_system(to_system)
    if quantity == "temperature":
        # Convert absolute temperature via Celsius
        val_c = float(value)
        if src.temperature == "K":
            val_c = val_c - 273.15
        elif src.temperature == "°F":
            val_c = (val_c - 32.0) * (5.0 / 9.0)
        if dst.temperature == "K":
            return val_c + 273.15
        if dst.temperature == "°F":
            return val_c * (9.0 / 5.0) + 32.0
        return val_c
    f_src = src.to_canonical.get(quantity, 1.0)
    f_dst = dst.to_canonical.get(quantity, 1.0)
    return float(value) * (f_src / f_dst)


def unit_label(system: str | None, quantity: str) -> str:
    spec = get_unit_system(system)
    return {
        "length": spec.length,
        "displacement": spec.length,
        "mass": spec.mass,
        "time": spec.time,
        "force": spec.force,
        "moment": f"{spec.force}·{spec.length}",
        "stress": spec.stress,
        "pressure": spec.stress,
        "density": spec.density,
        "temperature": spec.temperature,
        "power": spec.power,
        "conductivity": spec.conductivity,
        "specific_heat": spec.specific_heat,
        "heat_flux": spec.heat_flux,
        "film_coeff": spec.film_coeff,
        "frequency": "Hz",
    }.get(quantity, "")


__all__ = [
    "UNIT_SYSTEMS",
    "UNIT_SYSTEM_KEYS",
    "UnitSystemSpec",
    "convert_quantity",
    "get_unit_system",
    "unit_label",
]
