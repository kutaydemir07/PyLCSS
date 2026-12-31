# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The names and the values of designs, the same in cards, tables, charts and reports."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from pylcss.cae.studies.generative_design.comparison import MEETS, MISSES, UNCHECKED
from pylcss.cae.user_interface.cad.result_presentation import factor_value, format_number, metric_value
from pylcss.translation import tr, tr_message, tr_n, tr_name
from pylcss.user_interface.common.choices import shown_value
from pylcss.user_interface.common.language import listed


@dataclass(frozen=True)
class Quantity:
    """A number of a design."""

    key: str
    name: str
    unit: str = ""
    scale: float = 1.0
    # Whether less of it is better, or None if neither is
    less: bool | None = None

    def of(self, row: Mapping[str, Any]) -> float | None:
        value = row.get(self.key)
        return None if value is None else float(value) * self.scale

    def text(self, row: Mapping[str, Any]) -> str:
        value = self.of(row)
        if value is None:
            return ""
        if self.key == "safety_factor":
            return factor_value(value)
        if self.key == "elapsed_s":
            return duration(value)
        if self.key == "cost":
            return f"{value:,.2f} {row.get('currency') or ''}".rstrip()
        return metric_value(value, self.unit)

    def label(self, rows: Iterable[Mapping[str, Any]] = ()) -> str:
        """The name with its unit; the currency comes from the *rows*."""
        unit = next((row["currency"] for row in rows if row.get("currency")), "") if self.key == "cost" else self.unit
        return f"{self.name} ({unit})" if unit else self.name


QUANTITIES = (
    Quantity("mass_g", tr("Mass"), "g", less=True),
    Quantity("safety_factor", tr("Safety factor"), less=False),
    Quantity("displacement_mm", tr("Max. displacement"), "mm", less=True),
    Quantity("stress_mpa", tr("Design stress"), "MPa", less=True),
    Quantity("peak_mpa", tr("Peak nodal stress"), "MPa"),
    Quantity("cost", tr("Cost per part"), less=True),
    Quantity("volume_cm3", tr("Volume"), "cm³", less=True),
    Quantity("share_of_space", tr("Volume fraction"), "%", 100.0),
    Quantity("stock_use", tr("Stock utilization"), "%", 100.0),
    Quantity("surface_area_cm2", tr("Surface area"), "cm²"),
    Quantity("overhang_area_cm2", tr("Overhanging surface"), "cm²", less=True),
    Quantity("build_height_mm", tr("Build height"), "mm", less=True),
    Quantity("elapsed_s", tr("Calculation time"), "s"),
)
BY_KEY = {quantity.key: quantity for quantity in QUANTITIES}


def known_quantities(rows: Iterable[Mapping[str, Any]]) -> list[Quantity]:
    """The quantities that at least one of the designs has."""
    rows = list(rows)
    return [quantity for quantity in QUANTITIES if any(row.get(quantity.key) is not None for row in rows)]


def duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 60:
        return tr("{seconds} s", seconds=seconds)
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return tr("{minutes} min {seconds} s", minutes=minutes, seconds=seconds)
    hours, minutes = divmod(minutes, 60)
    return tr("{hours} h {minutes} min", hours=hours, minutes=minutes)


def design_name(name: str) -> str:
    return tr("Design {number}", number=name.rpartition(" ")[2])


def material_name(name: str) -> str:
    return shown_value(name)


def method_text(method: str, directions: Iterable[str] = ()) -> str:
    """A method with its directions, such as "Additive, +Z"."""
    return listed([shown_value(method), *directions])


def target_text(target: float | None, unit: str) -> str:
    """The allowed mass of a design, or an empty text for the lightest one."""
    if target is None:
        return ""
    amount = format_number(target)
    return tr("up to {share}% of the design space", share=amount) if unit.startswith("%") else tr(
        "up to {mass}", mass=f"{amount} {unit}")


def described(row: Mapping[str, Any]) -> str:
    """What makes this design different from the others, in one line."""
    return listed([text for text in (material_name(row["material"]), method_text(row["method"], row["directions"]),
                                     target_text(row["target"], row["target_unit"])) if text])


STATE_NAMES = {
    MEETS: tr("Meets limits"), MISSES: tr("Outside limits"), UNCHECKED: tr("Unverified"),
    "Waiting": tr("Waiting"), "Running": tr("Running"), "Finished": tr("Finished"), "Failed": tr("Failed"),
    "Stopped": tr("Stopped"),
}
STATE_TONES = {MEETS: "good", MISSES: "warning", UNCHECKED: "warning", "Failed": "bad"}
BEST_NAMES = {
    "Lightest": tr("Lightest"), "Smallest displacement": tr("Smallest displacement"),
    "Highest safety factor": tr("Highest safety factor"), "Lowest cost": tr("Lowest cost"),
}


def reason_texts(row: Mapping[str, Any]) -> list[str]:
    return [tr_message(reason) for reason in row.get("reasons") or ()]


def value_rows_of(row: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """The values of a design with the limits beside them, for the settings column and the report."""
    limits, rows = row["requirements"], []
    for quantity in known_quantities([row]):
        text = quantity.text(row)
        if quantity.key == "safety_factor" and limits["safety_factor"]:
            text = tr("{value} (required {limit})", value=text, limit=format_number(limits["safety_factor"]))
        elif quantity.key == "displacement_mm" and limits["displacement_mm"]:
            text = tr("{value} (allowed {limit})", value=text, limit=metric_value(limits["displacement_mm"], "mm"))
        rows.append((quantity.name, text, _MEANINGS.get(quantity.key, "")))
    if row.get("size_mm"):
        rows.append((tr("Size"), " × ".join(format_number(side) for side in row["size_mm"]) + " mm", ""))
    if row.get("stress_case"):
        rows.append((tr("Governing stress case"), tr_name(row["stress_case"]), ""))
    if row.get("stress_body"):
        rows.append((tr("Highest stress in"), tr_name(row["stress_body"]), tr(
            "The optimization does not change this body. A higher stress than allowed needs a stronger body.")))
    if row.get("displacement_case"):
        rows.append((tr("Governing displacement case"), tr_name(row["displacement_case"]), ""))
    return rows


_MEANINGS = {
    "stress_mpa": tr("Von Mises stress used for the yield check. The analysis can exclude nodes near supports "
                     "and sharp edges. Review the peak nodal stress separately."),
    "peak_mpa": tr("Highest nodal von Mises stress across all load cases, including local peaks."),
    "stock_use": tr("Volume of the part compared with the smallest block around it."),
    "overhang_area_cm2": tr("Downward surface that is flatter than the overhang angle and needs supports. The surface "
                            "on the build plate does not count."),
}


def cost_rows(row: Mapping[str, Any]) -> list[tuple[str, str]]:
    items = row.get("cost_items")
    if not items:
        return []
    names = (("material", tr("Material")), ("process", tr("Processing")), ("fixed", tr("Fixed cost")))
    return [(name, f"{items[key]:,.2f} {items['currency']}") for key, name in names if items[key]]


def criteria_text(study: Any) -> str:
    """The goal and the number of designs of a study, such as "Minimize mass, 6 designs"."""
    from pylcss.cae.studies.generative_design.plan import design_list
    from pylcss.cae.studies.settings import StudyError

    goal = shown_value(study.solver.get_property("goal"))
    try:
        return listed((goal, count_text(len(design_list(study)))))
    except StudyError:
        return goal


def best_design_text(row: Mapping[str, Any]) -> str:
    """A design with its mass, such as "Design 3, 182 g"."""
    return listed((design_name(row["name"]), BY_KEY["mass_g"].text(row)))


def count_text(count: int) -> str:
    return tr_n("{count} design", "{count} designs", count)


__all__ = ["BEST_NAMES", "BY_KEY", "QUANTITIES", "Quantity", "STATE_NAMES", "STATE_TONES", "best_design_text",
           "cost_rows", "count_text", "criteria_text", "described", "design_name", "duration", "known_quantities",
           "material_name", "method_text", "reason_texts", "target_text", "value_rows_of"]
