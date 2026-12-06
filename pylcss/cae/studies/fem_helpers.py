# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Material presets for FEA studies."""

# Standard isotropic reference properties (E, yield_strength in MPa; density in tonne/mm^3).
# Brittle and anisotropic reference presets omit a ductile yield_strength intentionally.
MATERIAL_DATABASE = {
    'Custom': {'E': 210000.0, 'nu': 0.30, 'rho': 7.85e-9},
    'Steel (Structural)': {'E': 210000.0, 'nu': 0.30, 'rho': 7.85e-9, 'yield_strength': 250.0},
    'Steel (Stainless 304)': {'E': 193000.0, 'nu': 0.29, 'rho': 8.00e-9, 'yield_strength': 215.0},
    'Aluminum 6061-T6': {'E': 68900.0, 'nu': 0.33, 'rho': 2.70e-9, 'yield_strength': 276.0},
    'Aluminum 7075-T6': {'E': 71700.0, 'nu': 0.33, 'rho': 2.81e-9, 'yield_strength': 503.0},
    'Titanium Ti-6Al-4V': {'E': 113800.0, 'nu': 0.34, 'rho': 4.43e-9, 'yield_strength': 903.0},
    'Copper (Annealed)': {'E': 110000.0, 'nu': 0.34, 'rho': 8.96e-9, 'yield_strength': 70.0},
    'Brass': {'E': 100000.0, 'nu': 0.34, 'rho': 8.50e-9, 'yield_strength': 200.0},
    'Cast Iron (Gray)': {'E': 100000.0, 'nu': 0.26, 'rho': 7.20e-9},
    'Magnesium AZ31': {'E': 45000.0, 'nu': 0.35, 'rho': 1.77e-9, 'yield_strength': 200.0},
    'Nickel Alloy 718': {'E': 200000.0, 'nu': 0.30, 'rho': 8.19e-9, 'yield_strength': 1035.0},
    'CFRP (Quasi-Isotropic)': {'E': 70000.0, 'nu': 0.30, 'rho': 1.55e-9},
    'GFRP (E-Glass)': {'E': 25000.0, 'nu': 0.23, 'rho': 1.90e-9},
    'Concrete (Normal)': {'E': 30000.0, 'nu': 0.20, 'rho': 2.40e-9},
    'ABS Plastic': {'E': 2300.0, 'nu': 0.35, 'rho': 1.05e-9, 'yield_strength': 40.0},
    'Nylon 6/6': {'E': 2900.0, 'nu': 0.40, 'rho': 1.14e-9, 'yield_strength': 70.0},
    'PEEK': {'E': 3600.0, 'nu': 0.38, 'rho': 1.30e-9, 'yield_strength': 95.0},
    'Wood (Oak)': {'E': 12000.0, 'nu': 0.35, 'rho': 0.60e-9},
}

ANISOTROPIC_OR_BRITTLE_PRESETS = frozenset({
    'Cast Iron (Gray)',
    'CFRP (Quasi-Isotropic)',
    'GFRP (E-Glass)',
    'Concrete (Normal)',
    'Wood (Oak)',
})
