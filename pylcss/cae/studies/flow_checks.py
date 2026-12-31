# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Whether a flow result can be trusted: mesh, convergence, balances and the assumptions of the model."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.openfoam.monitors import TURBULENCE_RESIDUALS

__all__ = ["flow_checks", "has_converged"]

GOOD, WARNING = "good", "warning"


def _check(title: str, value: str, limit: str, fulfilled: bool, advice: str) -> dict[str, str]:
    return {"title": title, "value": value, "limit": limit, "status": GOOD if fulfilled else WARNING,
            "advice": "" if fulfilled else advice}


def flow_checks(payload: dict[str, Any]) -> list[dict[str, str]]:
    """Every check with its value, its limit and, if it fails, what to do about it."""
    return [*_mesh(payload), *_convergence(payload), *_balances(payload), *_near_wall(payload), *_model(payload)]


def has_converged(payload: dict[str, Any]) -> bool:
    """Whether a steady run got to a flow that no longer changes. A transient run has no such end."""
    return not payload["steady"] or all(check["status"] == GOOD for check in _convergence(payload))


def _large(number: float) -> str:
    return f"{float(f'{number:.3g}'):,.0f}" if number < 1e6 else f"{number:.3g}"


def _mesh(payload: dict[str, Any]) -> list[dict[str, str]]:
    mesh = payload["mesh"]
    checks = [_check("Failed mesh checks", str(mesh["failed_checks"]), "0", mesh["failed_checks"] == 0,
                     "The mesh has faulty cells. Use smaller cells at the walls or fewer layers.")]
    if (angle := mesh.get("max_non_orthogonality")) is not None:
        checks.append(_check("Maximum non-orthogonality", f"{angle:.0f}°", "70°", angle <= 70.0,
                             "Some cells are strongly non-orthogonal. Use smaller cells at the walls."))
    if (skewness := mesh.get("max_skewness")) is not None:
        checks.append(_check("Maximum skewness", f"{skewness:.1f}", "4", skewness <= 4.0,
                             "Some cells are strongly skewed. Use smaller cells at the walls."))
    outside = {patch["name"] for patch in payload["patches"].values() if patch["outer"]}  # as the ground, far from the part
    if layers := {name: item for name, item in payload["layers"].items() if name not in outside}:
        faces = sum(item["faces"] for item in layers.values())
        share = sum(item["faces"] * min(item["layers"] / max(item["wanted"], 1.0), 1.0) for item in layers.values()) / faces
        checks.append(_check("Wall layer coverage", f"{100.0 * share:.0f} %", "80 %", share >= 0.8,
                             "Wall layers are missing in places. Use smaller cells at the walls or a thicker first layer."))
    return checks


def _convergence(payload: dict[str, Any]) -> list[dict[str, str]]:
    velocity = payload["solution"]["fields"]["Velocity"]
    sizes = np.sqrt(np.mean(np.square(velocity, dtype=float), axis=0))
    # The residual of a direction in which hardly anything flows compares noise with noise.
    weights = {f"U{axis}": float(size / max(sizes.max(), 1e-300)) for axis, size in zip("xyz", sizes)}
    finals = {name: float(rows[-1, 1]) * weights.get(name, 1.0) for name, rows in payload["residuals"].items()
              if len(rows) and name not in TURBULENCE_RESIDUALS}
    checks = []
    if payload["steady"]:  # in a transient run they say how much one time step changes
        advice = "The equations are not solved well yet. Allow more iterations, or choose conservative relaxation."
        pressure = [value for name, value in finals.items() if name.startswith("p")]
        others = [value for name, value in finals.items() if not name.startswith("p")]
        if others:
            checks.append(_check("Final residual", f"{max(others):.1e}", "1e-3", max(others) <= 1e-3, advice))
        if pressure:
            checks.append(_check("Final pressure residual", f"{max(pressure):.1e}", "1e-2", max(pressure) <= 1e-2, advice))
    if payload["steady"]:
        moving = []
        for item in payload["quantities"]:
            rows = len(item["values"])
            tail = item["values"][-min(100, max(rows // 4, 10)):, 1]
            size = max(abs(float(tail.mean())), item["scale"])
            moving.append(float(np.ptp(tail)) / size if size else 0.0)
        if moving:
            checks.append(_check("Change over the last iterations", f"{100.0 * max(moving):.2g} %", "1 %",
                                 max(moving) <= 0.01,
                                 "The results still change. Allow more iterations; if they swing forever, the flow is "
                                 "unsteady and needs a transient study."))
    return checks


def _values(payload: dict[str, Any], key: str) -> list[dict[str, Any]]:
    return [row for row in payload["summary"] if row["key"].startswith(key + ":")]


def _balances(payload: dict[str, Any]) -> list[dict[str, str]]:
    flows = _values(payload, "flow")
    checks = []
    if len(flows) > 1:
        entering = sum(max(row["value"], 0.0) for row in flows)
        error = abs(sum(row["value"] for row in flows)) / max(entering, 1e-30)
        checks.append(_check("Mass imbalance", f"{100.0 * error:.2g} %", "0.5 %", error <= 0.005,
                             "Inflow and outflow do not match yet. Allow more iterations."))
    if payload["heat"] and (sources := _values(payload, "heat")):
        warmth = {row["subject"]: row["value"] for row in _values(payload, "temperature")}
        reference = float(np.mean(list(warmth.values()))) if warmth else 0.0
        carried = sum(row["value"] * payload["cp"] * (warmth[row["subject"]] - reference)
                      for row in flows if row["subject"] in warmth)
        supplied = sum(row["value"] for row in sources)
        size = max(sum(abs(row["value"]) for row in sources), 1e-12)
        error = abs(supplied + carried) / size
        checks.append(_check("Heat imbalance", f"{100.0 * error:.2g} %", "2 %", error <= 0.02,
                             "The heat balance is not closed yet. Allow more iterations."))
    return checks


def _near_wall(payload: dict[str, Any]) -> list[dict[str, str]]:
    walls = [wall for wall in payload["walls"] if wall["y_plus"] and not wall["outer"]]
    if not walls:
        return []
    areas = np.array([wall["area_mm2"] for wall in walls])

    def over_the_walls(name: str) -> float:
        return float(np.average([wall["y_plus"][name] for wall in walls], weights=areas))

    mean = over_the_walls("average")
    if payload["resolved_walls"]:
        share = over_the_walls("share_below_5")
        return [_check("Wall area with y+ below 5", f"{100.0 * share:.0f} %", "95 %", share >= 0.95,
                       "The first layer is too thick to resolve the flow at the wall. Make the first layer thinner.")]
    share = over_the_walls("share_below_300")
    return [_check("Mean y+ at the walls", f"{mean:.0f}", "30–300", 25.0 <= mean <= 300.0,
                   "The first cells are too high for wall functions. Make the first layer thinner." if mean > 300.0 else
                   "The first cells are too low for wall functions. Make the first layer thicker, or resolve the walls."),
            _check("Wall area with y+ below 300", f"{100.0 * share:.0f} %", "95 %", share >= 0.95,
                   "The first cells are too high for wall functions. Make the first layer thinner.")]


def _model(payload: dict[str, Any]) -> list[dict[str, str]]:
    checks = [_check("Mach number", f"{payload['mach']:.2f}", "0.3", payload["mach"] <= 0.3,
                     "Above Mach 0.3 the density changes with the speed, which this model leaves out.")] if (
        payload["mach"] > 0.05) else []
    reynolds = payload["reynolds"]
    laminar = payload["turbulence"] == "Laminar"
    limit = 5e5 if payload["external"] else 2300.0
    if payload["natural"]:
        rayleigh = payload["rayleigh"]
        if laminar:
            checks.append(_check("Rayleigh number of the laminar flow", f"{rayleigh:.2g}", "1e9", rayleigh <= 1e9,
                                 "At this Rayleigh number the flow becomes turbulent. Choose a turbulence model."))
        return checks
    if laminar:
        checks.append(_check("Reynolds number of the laminar flow", _large(reynolds), _large(limit), reynolds <= limit,
                             "At this Reynolds number the flow becomes turbulent. Choose a turbulence model."))
    elif not laminar and not payload["external"]:
        checks.append(_check("Reynolds number of the turbulent flow", _large(reynolds), "≥ 2,300", reynolds >= 2300.0,
                             "At this Reynolds number the flow stays laminar. Choose laminar flow."))
    if share := payload["reference"].get("blockage"):
        checks.append(_check("Blockage", f"{100.0 * share:.1f} %", "5 %", share <= 0.05,
                             "The sides of the region disturb the flow. Make the region wider."))
    return checks
