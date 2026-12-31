# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Properties of common fluids at a temperature, and the numbers that describe a flow (SI units)."""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["ABSOLUTE_ZERO", "ATMOSPHERE", "FLUIDS", "Fluid", "fluid_at", "skin_friction"]

ABSOLUTE_ZERO = -273.15  # °C
ATMOSPHERE = 101325.0  # Pa


@dataclass(frozen=True)
class Fluid:
    """A fluid of one phase with the properties it has at the reference temperature."""

    rho: float  # kg/m³
    mu: float  # Pa·s
    cp: float  # J/(kg·K)
    conductivity: float  # W/(m·K)
    expansion: float  # 1/K, volumetric
    molar_mass: float = 0.0  # kg/kmol, only of a gas

    @property
    def nu(self) -> float:
        return self.mu / self.rho

    @property
    def prandtl(self) -> float:
        return self.mu * self.cp / self.conductivity

    @property
    def is_gas(self) -> bool:
        return self.molar_mass > 0.0

    def sound_speed(self, celsius: float) -> float:
        """Of an ideal gas, in m/s; infinite for a liquid."""
        if not self.is_gas:
            return math.inf
        specific = 8314.462618 / self.molar_mass
        return math.sqrt(self.cp / (self.cp - specific) * specific * (celsius - ABSOLUTE_ZERO))


def _air(celsius: float) -> Fluid:
    """Ideal gas at 1 atm; viscosity and conductivity after Sutherland (White, Viscous Fluid Flow)."""
    kelvin = celsius - ABSOLUTE_ZERO
    return Fluid(
        rho=ATMOSPHERE / (287.055 * kelvin),
        mu=1.458e-6 * kelvin ** 1.5 / (kelvin + 110.4),
        cp=1006.0,
        conductivity=0.0241 * (kelvin / 273.15) ** 1.5 * (273.15 + 194.0) / (kelvin + 194.0),
        expansion=1.0 / kelvin, molar_mass=28.965)


def _water_density(t: float) -> float:
    """Kell (1975), 0 to 150 °C at 1 atm."""
    return (999.83952 + 16.945176 * t - 7.9870401e-3 * t ** 2 - 46.170461e-6 * t ** 3 + 105.56302e-9 * t ** 4
            - 280.54253e-12 * t ** 5) / (1.0 + 16.879850e-3 * t)


def _water(celsius: float) -> Fluid:
    """Density after Kell, viscosity after Vogel, conductivity after Ramires et al. (1995)."""
    t, kelvin = celsius, celsius - ABSOLUTE_ZERO
    rho, share = _water_density(t), kelvin / 298.15
    return Fluid(
        rho=rho,
        mu=2.414e-5 * 10.0 ** (247.8 / (kelvin - 140.0)),
        cp=4217.4 - 3.720283 * t + 0.1412855 * t ** 2 - 2.654387e-3 * t ** 3 + 2.093236e-5 * t ** 4,
        conductivity=0.6065 * (-1.48445 + 4.12292 * share - 1.63866 * share ** 2),
        expansion=(_water_density(t - 0.5) - _water_density(t + 0.5)) / rho)


def _oil(celsius: float) -> Fluid:
    """Mineral oil ISO VG 46: 46 mm²/s at 40 °C and 6.8 mm²/s at 100 °C, between them after ASTM D341."""
    kelvin = celsius - ABSOLUTE_ZERO
    first, second = math.log10(313.15), math.log10(373.15)
    top, low = (math.log10(math.log10(value + 0.7)) for value in (46.0, 6.8))
    slope = (top - low) / (second - first)
    nu = 10.0 ** (10.0 ** (top - slope * (math.log10(kelvin) - first))) - 0.7
    rho = 875.0 * (1.0 - 7.0e-4 * (celsius - 15.0))
    return Fluid(rho=rho, mu=rho * nu * 1e-6, cp=1800.0 + 3.6 * celsius, conductivity=0.13, expansion=7.0e-4)


# Name, its properties at a temperature, and the lowest and highest temperature they hold for (°C).
FLUIDS = {
    "Air": (_air, -50.0, 500.0),
    "Water": (_water, 1.0, 99.0),
    "Hydraulic oil ISO VG 46": (_oil, 0.0, 120.0),
}


def fluid_at(name: str, celsius: float) -> Fluid:
    """The properties of a listed fluid; a ValueError outside the range they are known in."""
    properties, lowest, highest = FLUIDS[name]
    if not lowest <= celsius <= highest:
        raise ValueError(f"{name}: the temperature must be between {lowest:g} and {highest:g} °C.")
    return properties(celsius)


def skin_friction(reynolds: float) -> float:
    """Friction coefficient of a smooth wall for a first estimate: Blasius, then the 1/7 power law."""
    if reynolds <= 0.0:
        return 0.0
    if reynolds < 5e5:
        return 0.664 / math.sqrt(reynolds)
    return 0.027 / reynolds ** (1.0 / 7.0)
