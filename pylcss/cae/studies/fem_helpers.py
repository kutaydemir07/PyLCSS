# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Material presets for FEA studies."""

# Typical isotropic values at 20 °C: E and yield_strength in MPa, density in t/mm³, thermal expansion
# alpha in 1/°C, conductivity k in mW/(mm·K) = W/(m·K), specific heat cp in mJ/(t·K). Brittle and
# anisotropic materials have no yield_strength. The thermal values are those of EN 1993-1-2 (structural
# steel), EN 1992-1-1 and EN 1992-1-2 (concrete), Special Metals (alloy 718), Victrex (PEEK 450G),
# RS PRO (nylon 66) and makeitfrom.com (all others).
MATERIAL_DATABASE = {
    "Custom": {"E": 210000.0, "nu": 0.30, "rho": 7.85e-9},
    "Steel (Structural)": {
        "E": 210000.0, "nu": 0.30, "rho": 7.85e-9, "yield_strength": 250.0, "alpha": 12e-6, "k": 53.0, "cp": 440e6},
    "Steel (Stainless 304)": {
        "E": 193000.0, "nu": 0.29, "rho": 8.00e-9, "yield_strength": 215.0, "alpha": 17e-6, "k": 16.0, "cp": 480e6},
    "Aluminum 6061-T6": {
        "E": 68900.0, "nu": 0.33, "rho": 2.70e-9, "yield_strength": 276.0, "alpha": 24e-6, "k": 170.0, "cp": 900e6},
    "Aluminum 7075-T6": {
        "E": 71700.0, "nu": 0.33, "rho": 2.81e-9, "yield_strength": 503.0, "alpha": 23e-6, "k": 130.0, "cp": 870e6},
    "Titanium Ti-6Al-4V": {
        "E": 113800.0, "nu": 0.34, "rho": 4.43e-9, "yield_strength": 903.0, "alpha": 8.9e-6, "k": 6.8, "cp": 560e6},
    "Copper (Annealed)": {
        "E": 110000.0, "nu": 0.34, "rho": 8.96e-9, "yield_strength": 70.0, "alpha": 17e-6, "k": 390.0, "cp": 390e6},
    "Brass": {
        "E": 100000.0, "nu": 0.34, "rho": 8.50e-9, "yield_strength": 200.0, "alpha": 20e-6, "k": 120.0, "cp": 390e6},
    "Cast Iron (Gray)": {"E": 100000.0, "nu": 0.26, "rho": 7.20e-9, "alpha": 11e-6, "k": 46.0, "cp": 490e6},
    "Magnesium AZ31": {
        "E": 45000.0, "nu": 0.35, "rho": 1.77e-9, "yield_strength": 200.0, "alpha": 26e-6, "k": 100.0, "cp": 990e6},
    "Nickel Alloy 718": {
        "E": 200000.0, "nu": 0.30, "rho": 8.19e-9, "yield_strength": 1035.0, "alpha": 13e-6, "k": 11.4, "cp": 435e6},
    "CFRP (Quasi-Isotropic)": {"E": 70000.0, "nu": 0.30, "rho": 1.55e-9},
    "GFRP (E-Glass)": {"E": 25000.0, "nu": 0.23, "rho": 1.90e-9},
    "Concrete (Normal)": {"E": 30000.0, "nu": 0.20, "rho": 2.40e-9, "alpha": 10e-6, "k": 1.6, "cp": 900e6},
    "ABS Plastic": {"E": 2300.0, "nu": 0.35, "rho": 1.05e-9, "yield_strength": 40.0},
    "Nylon 6/6": {
        "E": 2900.0, "nu": 0.40, "rho": 1.14e-9, "yield_strength": 70.0, "alpha": 100e-6, "k": 0.36, "cp": 1500e6},
    "PEEK": {"E": 3600.0, "nu": 0.38, "rho": 1.30e-9, "yield_strength": 95.0, "alpha": 55e-6, "k": 0.29},
    "Wood (Oak)": {"E": 12000.0, "nu": 0.35, "rho": 0.60e-9},
}

