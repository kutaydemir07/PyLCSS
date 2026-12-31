# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The cost of a part from the prices and rates of the user.

PyLCSS brings no prices. What a method charges for differs: a printer and a foundry for the volume of the part, a
milling machine for the volume that it removes, and a cutting machine for the area of the cut.
"""

from __future__ import annotations

import math
from typing import Any

from ..settings import SettingsBlock, require_number

# The unit of the rate, and whether the stock around the part has to be bought
RATE_UNITS = {
    "Additive": "cm³", "3-axis milling": "cm³", "2-axis cutting": "cm²", "Casting": "cm³"}
_FROM_STOCK = frozenset({"3-axis milling", "2-axis cutting"})


def declare_cost(settings: SettingsBlock) -> None:
    settings.create_property("estimate_cost", False, "bool")
    settings.create_property("currency", "EUR", "text")
    # Price per kg by the name of the material
    settings.create_property("material_prices", {})
    # By the method: {"fixed": cost per part, "rate": cost per cm³ or cm²}
    settings.create_property("method_costs", {})


def cost_issues(settings: SettingsBlock, materials: list[str], methods: list[str]) -> list[str]:
    """What is missing for the cost of these materials and methods."""
    if not settings.get_property("estimate_cost"):
        return []
    issues = []
    if not str(settings.get_property("currency") or "").strip():
        issues.append("Enter the currency of the prices.")
    prices = settings.get_property("material_prices") or {}
    missing = [name for name in materials if not _positive(prices.get(name))]
    if missing:
        issues.append(f"Enter the price per kg of {', '.join(missing)}.")
    rates = settings.get_property("method_costs") or {}
    missing = [name for name in methods if name in RATE_UNITS and not _positive((rates.get(name) or {}).get("rate"))]
    if missing:
        issues.append(f"Enter the rate of {', '.join(missing)}.")
    for method in methods:
        if method in RATE_UNITS:
            fixed = (rates.get(method) or {}).get("fixed", 0.0)
            if fixed != 0 and not _positive(fixed):
                issues.append(f"Fixed cost for {method} must be zero or a positive number.")
    return issues


def _positive(value: Any) -> bool:
    try:
        return math.isfinite(float(value)) and float(value) > 0.0
    except (TypeError, ValueError):
        return False


def part_cost(settings: SettingsBlock, method: str, material: dict[str, Any], measures: dict[str, float]) -> dict[str, Any] | None:
    """The cost of one part; None for a design that names no method.

    *measures* has the ``volume`` of the part, its ``stock_volume`` in mm³ and the ``cut_area`` in mm².
    """
    if not settings.get_property("estimate_cost") or method not in RATE_UNITS:
        return None
    price = require_number((settings.get_property("material_prices") or {}).get(material["name"]), "Price per kg", positive=True)
    rates = (settings.get_property("method_costs") or {}).get(method) or {}
    rate = require_number(rates.get("rate"), f"Rate of {method}", positive=True)
    fixed = require_number(rates.get("fixed") or 0.0, f"Fixed cost of {method}", minimum=0.0)
    bought = measures["stock_volume"] if method in _FROM_STOCK else measures["volume"]
    if method == "3-axis milling":
        processed = max(0.0, measures["stock_volume"] - measures["volume"]) / 1e3
    elif method == "2-axis cutting":
        processed = measures["cut_area"] / 1e2
    else:
        processed = measures["volume"] / 1e3
    bought_material = bought * material["rho"] * 1e3 * price
    return {"material": bought_material, "process": processed * rate, "fixed": fixed,
            "total": bought_material + processed * rate + fixed,
            "currency": str(settings.get_property("currency")).strip()}


__all__ = ["RATE_UNITS", "cost_issues", "declare_cost", "part_cost"]
