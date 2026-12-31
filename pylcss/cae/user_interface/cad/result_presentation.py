# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Short texts, values and notes for the results."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.translation import percentage, tr, tr_message, tr_name
from pylcss.user_interface.common.language import dotted


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def analysis_label(data: dict[str, Any]) -> str:
    kind = str(data.get("type") or "").lower()
    if str(data.get("backend") or "").lower() == "opencourant":
        return tr("Crash")
    if kind == "topopt_voxel":
        if data.get("study_kind") == "lattice_infill":
            return tr("Lattice infill")
        if data.get("generated_lattice"):
            return tr("Generated lattice")
        if data.get("lattice_optimization"):
            return tr("Lattice optimization")
        return tr("Topology optimization")
    return {"fea": tr("FEA"), "external_solver": tr("FEA"),
            "modal": tr("Modal analysis"), "crash": tr("Crash"), "cfd": tr("Flow")}.get(kind, "Results")


def run_status(data: dict[str, Any]) -> str:
    if data.get("generated_lattice") or data.get("study_kind") == "lattice_infill":
        return tr("Generated")
    status = str(data.get("external_status") or data.get("engine_status") or "").lower()
    if status == "failed_with_results":
        return tr("Partial results")
    if data.get("error") or any(word in status for word in ("fail", "error", "abort")):
        return tr("Failed")
    if "timeout" in status or "timed_out" in status:
        return tr("Timed out")
    if "cancel" in status:
        return tr("Cancelled")
    if status in {"deck_written", "deck_staged", "prepared"}:
        return tr("Input prepared")
    if status in {"queued", "running", "not_run", "not_started"}:
        return {"queued": tr("Queued"), "running": tr("Running"), "not_run": tr("Not run"), "not_started": tr("Not started")}[status]
    if "missing" in status or "unavailable" in status:
        return tr("Results unavailable")
    if data.get("stopped"):
        return tr("Stopped by user")
    # A linear static solve has no iterations to converge.
    linear = (str(data.get("type") or "") in {"fea", "external_solver"}
              and str(data.get("analysis_type") or "Linear") == "Linear")
    if data.get("converged") is not None and not (linear and data["converged"]):
        return tr("Converged") if data["converged"] else tr("Not converged")
    return tr("Completed")




def shown_increment(data: dict[str, Any]) -> str | None:
    """Label of the load increment, time step or frequency whose fields are shown."""
    increments = data.get("increments") or []
    index = data.get("active_increment")
    if data.get("type") == "modal" or len(increments) < 2 or index is None or not 0 <= int(index) < len(increments):
        return None
    return increments[int(index)].get("label")


def fea_context_rows(data: dict[str, Any], *, include_case: bool = True) -> list[tuple[str, str]]:
    rows = []
    if data.get("study_name"):
        rows.append((tr("Study"), tr_name(data["study_name"])))
    if include_case and data.get("load_case"):
        rows.append((tr("Load case"), tr_message(data["load_case"])))
    if shown_increment(data):
        rows.append((tr("Fields shown"), tr_message(shown_increment(data))))
    missed_ties = int(_mapping(data.get("tie_diagnostics")).get("missed_node_count") or 0)
    if missed_ties:
        rows.append((tr("Assembly interfaces"), tr("{missed_ties:,} untied secondary nodes · Review",
                                               missed_ties=missed_ties)))
    return rows


def result_state_rows(data: dict[str, Any]) -> list[tuple[str, str]]:
    if data.get("type") == "crash" or str(data.get("backend") or "").lower() == "opencourant":
        return crash_status_rows(data)
    rows = [(tr("Status"), run_status(data))]
    if data.get("type") in {"fea", "external_solver", "modal"}:
        rows.extend(fea_context_rows(data))
        optimization = _mapping(data.get("shape_opt"))
        if optimization:
            rows.append((tr("Optimization"), tr_message(optimization.get("status") or "Completed")))
            rows.append((tr("Analyzed trials"), f"{optimization.get('valid_evaluations', '—')} / "
                                        f"{optimization.get('evaluations', '—')}"))
    quality = _mapping(data.get("quality"))
    quality_status = str(data.get("quality_status") or quality.get("status") or "").lower()
    if quality_status in {"pass", "warning", "fail", "unverified", "not_evaluated"}:
        rows.append((tr("Numerical checks"), {"pass": tr("Passed"), "warning": tr("Review"), "fail": tr("Failed"), "unverified": tr("Incomplete"), "not_evaluated": tr("Not evaluated")}[quality_status]))
    return rows


def crash_status_rows(data: dict[str, Any]) -> list[tuple[str, str]]:
    from .crash_tables import crash_status, status_text

    rows = [(tr("Status"), run_status(data))]
    if data.get("type") == "crash":
        rows.append((tr("Solution checks"), status_text(crash_status(data))))
    return rows


def fea_result(data: dict[str, Any]) -> dict[str, Any]:
    """Return the optimization result and its FEA check separately."""
    if data.get("type") == "topopt_voxel":
        return _mapping(data.get("validation"))
    if data.get("type") in {"fea", "external_solver"}:
        return data
    return {}


def is_fea(data: dict[str, Any]) -> bool:
    """Whether the result is that of an analysis alone, without an optimization around it."""
    return data.get("type") in {"fea", "external_solver", "modal"} and not data.get("shape_opt")


def unit_text(unit: str) -> str:
    """One spelling per unit: N·mm, not "N·mm" or "N-mm"."""
    return unit.replace("N·mm", "N·mm").replace("N-mm", "N·mm")


def format_number(number: float) -> str:
    """Engineering display: 1,648.4, 22.07, 0.01711; scientific only below 1e-3 or from 1e6."""
    magnitude = abs(number)
    if magnitude < 1e-12:  # rounding error of a solver
        return "0"
    if magnitude < 1e-3 or magnitude >= 1e6:
        return f"{number:.3g}"
    digits = int(np.floor(np.log10(magnitude))) + 1
    decimals = max(0, (5 if magnitude >= 1e3 else 4) - digits)
    text = f"{number:,.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def metric_value(value: Any, unit: str = "", scale: float = 1.0) -> str:
    if value is None:
        return "—"
    try:
        number = float(value) * scale
    except (TypeError, ValueError):
        return tr_message(value)
    if not np.isfinite(number):
        return "—"
    if unit == "%":
        if 0 < abs(number) < 0.001:
            return "<" + percentage("0.001%")
        if 0 < abs(number) < 0.05:
            return percentage(f"{number:.3g}%")
        return percentage(f"{number:.1f}%")
    return f"{format_number(number)} {unit_text(unit)}".strip()


def factor_value(factor: Any) -> str:
    """A safety factor. Far above any requirement its number says nothing more."""
    return "> 100" if factor is not None and float(factor) > 100.0 else metric_value(factor)


def _peak(data: dict, key: str, *scalar_keys: str, vector: bool = False):
    for name in scalar_keys:
        if data.get(name) is not None:
            return data[name]
    values = data.get(key)
    if values is None:
        return None
    array = np.asarray(values, dtype=float)
    if vector and array.size:
        array = np.linalg.norm(array.reshape(-1, 3), axis=1)
    array = array[np.isfinite(array)]
    return float(np.max(array)) if array.size else None


def result_metric_sections(data: dict[str, Any]) -> list[tuple[str, list[tuple[str, str, str]]]]:
    """The main results with their units, for the overview, the tables and copying."""
    if data.get("type") == "topopt_voxel":
        from pylcss.cae.user_interface.topology.tables import result_sections

        return result_sections(data)
    sections = []

    def add(rows, label, value, unit="", meaning="", scale=1.0):
        if value is not None:
            rows.append((label, metric_value(value, unit, scale), meaning))

    analysis = fea_result(data)
    if analysis:
        from .fea_quantities import fea_quantities

        rows = [(quantity.label, dotted(quantity.text, quantity.note), quantity.meaning)
                for quantity in fea_quantities(analysis)]
        add(rows, tr("Structural compliance"), analysis.get("compliance"), "N·mm",
            tr("F·u, the applied loads times their displacements. In a linear analysis it is twice "
               "the strain energy."))
        if rows:
            thermal = analysis.get("analysis_type") == "Heat Transfer"
            sections.append((tr("Thermal results") if thermal else tr("Structural results"), rows))

    return sections


def result_notices(data: dict[str, Any]) -> list[str]:
    notices = []
    if data.get("fea_analysis_error"):
        notices.append(tr("FEA: {tr_message}", tr_message=tr_message(data["fea_analysis_error"])))
    if (
        data.get("type") == "fea" and "peak_increments" not in data and len(data.get("increments") or []) > 1
        and data.get("analysis_type") in {
            "Dynamic", "Modal Dynamic", "Steady-State Dynamics", "Linear Buckling", "Modal", "Multi-Step",
        }
    ):
        notices.append(
            tr("This result was saved by an earlier version, which gave the last increment as the peak, counted the "
               "static state as a mode shape and stored the wrong harmonic phase. Run the study again.")
        )
    for warning in data.get("warnings") or []:
        if isinstance(warning, str) and warning and tr_message(warning) not in notices:
            notices.append(tr_message(warning))
    return notices


