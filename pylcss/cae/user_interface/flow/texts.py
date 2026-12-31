# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Names, numbers and verdicts of a flow result as they are written on screen and in the report."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from pylcss.cae.solver_backends.openfoam.case import LAMINAR
from pylcss.cae.user_interface.cad.result_presentation import format_number
from pylcss.translation import tr, tr_c, tr_message, tr_name
from pylcss.user_interface.common.choices import shown_value
from pylcss.user_interface.common.language import dotted

__all__ = ["by_interest", "check_rows", "ended_text", "field_name", "flow_status", "key_rows", "large_number", "main_rows", "mesh_rows", "model_rows", "opening_rows",
           "quantity_name", "quantity_text", "wall_rows"]

_FIELDS = {
    "Velocity": tr("Velocity"),
    "Velocity X": tr("Velocity X"),
    "Velocity Y": tr("Velocity Y"),
    "Velocity Z": tr("Velocity Z"),
    "Pressure": tr("Pressure"),
    "Total pressure": tr("Total pressure"),
    "Pressure coefficient": tr("Pressure coefficient"),
    "Temperature": tr("Temperature"),
    "Turbulent kinetic energy": tr("Turbulent kinetic energy"),
    "Turbulent viscosity": tr("Turbulent viscosity"),
    "Specific dissipation rate": tr("Specific dissipation rate"),
    "Dissipation rate": tr("Dissipation rate"),
    "Vorticity": tr("Vorticity"),
    "Q-criterion": tr("Q-criterion"),
    "Wall shear stress": tr("Wall shear stress"),
    "y+": "y+",
    "Heat flux": tr("Heat flux into the fluid"),
}
_QUANTITIES = {
    "Mass flow": tr("Mass flow"),
    "Mean pressure": tr("Mean pressure"),
    "Mean temperature": tr("Mean temperature"),
    "Total pressure loss": tr("Total pressure loss"),
    "Heat into the fluid": tr("Heat into the fluid"),
    "Mean wall temperature": tr("Mean wall temperature"),
    "Drag": tr_c("force", "Drag"),  # without the context it is what the mouse does
    "Lift": tr("Lift"),
    "Side force": tr("Side force"),
    "Drag coefficient": tr("Drag coefficient"),
    "Lift coefficient": tr("Lift coefficient"),
    "Side force coefficient": tr("Side force coefficient"),
    "Torque": tr("Torque"),
    **{f"Force {axis}": tr("Force {axis}", axis=axis) for axis in "XYZ"},
    **{f"Force on the walls, {axis}": tr("Force on the walls, {axis}", axis=axis) for axis in "XYZ"},
}
# The first words of the keys, the most interesting ones first.
_BY_INTEREST = ("drag coefficient", "lift coefficient", "side coefficient", "drag", "lift", "side", "torque", "loss", "heat",
                "temperature", "wall", "flow", "pressure", "force")
_ENDED = {
    "residuals": tr("Residuals below the limit"),
    "values": tr("Results no longer change"),
    "user": tr("Stopped by the user"),
    "limit": tr("Maximum iterations reached"),
    "time": tr("End time reached"),
}


def field_name(field: str) -> str:
    return _FIELDS.get(field, field)


def quantity_name(row: dict[str, Any]) -> str:
    """Title and place, such as "Mass flow into the region, Outlet 1"."""
    title = _QUANTITIES.get(row["title"], row["title"])
    return f"{title}, {tr_name(row['subject'])}" if row.get("subject") else title


def quantity_text(row: dict[str, Any]) -> str:
    """Value with unit; "±" gives how far it still swings."""
    value, swing = float(row["value"]), float(row.get("swing") or 0.0)
    text = format_number(value)
    if swing > 0.0:
        text += f" ± {swing:.2g}"
    return f"{text} {row['unit']}".rstrip()


def flow_status(payload: dict[str, Any]) -> str:
    """"good" or "warning"."""
    return "warning" if any(check["status"] != "good" for check in payload.get("checks") or ()) else "good"


def ended_text(payload: dict[str, Any]) -> str:
    """Why the run ended, and after how much."""
    reason = _ENDED.get(str(payload.get("ended_by")), "")
    if payload.get("steady"):
        return dotted(tr("{count} iterations", count=payload["steps"]), reason)
    return dotted(f"{format_number(payload['solution']['time'])} s", reason)


def key_rows(payload: dict[str, Any], *, kinds: Iterable[str] | None = None) -> list[tuple[str, str]]:
    """The quantities of the result with their values. *kinds* are the first words of the keys."""
    kinds = None if kinds is None else tuple(kinds)
    return [(quantity_name(row), quantity_text(row)) for row in payload.get("summary") or ()
            if kinds is None or row["key"].split(":")[0] in kinds]


def main_rows(payload: dict[str, Any], most: int | None = 8) -> list[tuple[str, str]]:
    """What people run the study for: forces of a body in a stream, or the loss and what passes the openings."""
    return [(quantity_name(row), quantity_text(row)) for row in by_interest(payload.get("summary") or ())][:most]


def by_interest(quantities: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The quantities that people look for first at the top."""
    def rank(row: dict[str, Any]) -> int:
        kind = row["key"].split(":")[0]
        return _BY_INTEREST.index(kind) if kind in _BY_INTEREST else len(_BY_INTEREST)

    return sorted(quantities, key=rank)


def large_number(value: float) -> str:
    """A Reynolds or Rayleigh number: "14,700" or "2.3e+06"."""
    return format_number(float(f"{value:.3g}"))


def model_rows(payload: dict[str, Any]) -> list[tuple[str, str]]:
    """What was calculated."""
    rows = [(tr("Flow"), tr("Steady") if payload["steady"] else tr("Transient")),
            (tr("Turbulence"), shown_value(payload["turbulence"]))]
    if payload["turbulence"] != LAMINAR:
        rows.append((tr("Near-wall treatment"), tr("Resolved") if payload["resolved_walls"] else tr("Wall functions")))
    if payload.get("natural"):
        rows.append((tr("Rayleigh number"), large_number(payload["rayleigh"])))
    else:
        rows += [(tr("Reynolds number"), large_number(payload["reynolds"])),
                 (tr("Reference velocity"), f"{format_number(payload['speed'])} m/s")]
    rows += [(tr("Reference length"), f"{format_number(payload['length_mm'])} mm"),
             (tr("Density"), f"{format_number(payload['rho'])} kg/m³"),
             (tr("Kinematic viscosity"), f"{payload['nu']:.3g} m²/s")]
    reference = payload.get("reference") or {}
    if reference.get("area"):
        rows.append((tr("Reference area"), f"{format_number(1e6 * reference['area'])} mm²"))
    if reference.get("mirror"):
        rows.append((tr("Symmetry"), tr("Forces are given for the whole part")))
    rows += [(tr("Solver"), f"OpenFOAM, {payload['solver']}"), (tr("End of the run"), ended_text(payload))]
    return rows


def mesh_rows(payload: dict[str, Any]) -> list[tuple[str, str]]:
    mesh = payload["mesh"]
    rows = [(tr("Cells"), f"{mesh['cells']:,}")]
    if mesh.get("max_non_orthogonality") is not None:
        rows.append((tr("Maximum non-orthogonality"), f"{mesh['max_non_orthogonality']:.0f}°"))
    if mesh.get("max_skewness") is not None:
        rows.append((tr("Maximum skewness"), f"{mesh['max_skewness']:.1f}"))
    for name, layers in (payload.get("layers") or {}).items():
        rows.append((tr("Wall layers, {name}", name=tr_name(name)), tr(
            "{built} of {wanted:.0f}, {thickness} mm thick", built=f"{layers['layers']:.1f}".removesuffix(".0"),
            wanted=layers["wanted"],
            thickness=format_number(layers["thickness_mm"]))))
    return rows


def check_rows(payload: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    """``(check, value, limit, verdict)``; the verdict says what to do."""
    return [(tr_message(check["title"]), tr_message(check["value"]), tr_message(check["limit"]),
             tr("Good") if check["status"] == "good" else tr_message(check["advice"])) for check in payload.get("checks") or ()]


def opening_rows(payload: dict[str, Any]) -> list[tuple[str, ...]]:
    """One row for each inlet, outlet and opening: flow, pressure and temperature."""
    rows: dict[str, dict[str, str]] = {}
    for row in payload.get("summary") or ():
        kind = row["key"].split(":")[0]
        if kind in {"flow", "pressure", "temperature"} and row.get("subject"):
            rows.setdefault(row["subject"], {})[kind] = format_number(float(row["value"]))
    return [(tr_name(name), *(values.get(kind, "") for kind in ("flow", "pressure", "temperature")))
            for name, values in rows.items()]


def wall_rows(payload: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    """``(wall, area, mean y+, largest y+)``."""
    return [(tr_name(wall["name"]), f"{format_number(wall['area_mm2'])} mm²",
             *((f"{wall['y_plus']['average']:.3g}", f"{wall['y_plus']['max']:.3g}") if wall["y_plus"] else ("", "")))
            for wall in payload.get("walls") or () if not wall["outer"]]
