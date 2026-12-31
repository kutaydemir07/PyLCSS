# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The PDF report of a CAE study.

``build_report`` puts the main results, warnings, 3D views, charts, tables and the model
setup together. It needs no window, so it can run beside the user interface; only the
pictures of the 3D view (``capture_viewer_snapshots``) have to be taken before.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pylcss.cae.user_interface.cad.fea_probe import ProbeReading
from pylcss.cae.user_interface.cad.result_presentation import analysis_label, result_notices
from pylcss.cae.user_interface.generative.report import design_facts, designs_picture, designs_section
from pylcss.translation import tr, tr_message, tr_name
from pylcss.user_interface.report import Facts, Figure, Report, Section, typeset, write_report
from pylcss.user_interface.report.charts import draw_charts

from .mesh_convergence_view import convergence_notice
from .report_charts import result_charts
from .report_pictures import capture_viewer_snapshots, render_offscreen_snapshots, reported_increment
from .report_results import header_facts, result_blocks, result_cards, run_blocks
from .report_setup import setup_blocks

__all__ = ["build_report", "capture_viewer_snapshots", "export_simulation_report_pdf", "report_kind"]

_FEA_KINDS = {
    "Static Structural": tr("Static structural analysis"),
    "Modal": tr("Modal analysis"),
    "Linear Buckling": tr("Linear buckling analysis"),
    "Heat Transfer": tr("Heat transfer analysis"),
    "Coupled Thermo-Mechanical": tr("Coupled thermo-mechanical analysis"),
    "Uncoupled Thermo-Mechanical": tr("Uncoupled thermo-mechanical analysis"),
    "Dynamic": tr("Dynamic analysis"),
    "Modal Dynamic": tr("Modal dynamics analysis"),
    "Steady-State Dynamics": tr("Harmonic response analysis"),
    "Complex Frequency": tr("Complex frequency analysis"),
    "Submodel": tr("Submodel analysis"),
    "Slip Wear": tr("Sliding wear analysis"),
    "Multi-Step": tr("Multi-step analysis"),
}


def report_kind(study: Any, payload: Mapping[str, Any]) -> str:
    """What was calculated, such as "Linear buckling analysis"."""
    kind = str(getattr(study, "kind", "") or "")
    if kind == "generative":
        return tr("Generative design")
    if kind in {"shape_opt", "size_opt"}:
        return tr("Shape optimization") if kind == "shape_opt" else tr("Size optimization")
    if str(payload.get("type") or "") in {"fea", "external_solver"}:
        asked = study.solver.get_property("analysis_type") if kind == "fea" else None
        return _FEA_KINDS.get(str(asked or payload.get("analysis_type") or ""), _FEA_KINDS["Static Structural"])
    if kind == "cfd":
        return tr("Flow analysis")
    return analysis_label(dict(payload))


def _warnings(payload: Mapping[str, Any], study_result: Any) -> list[str]:
    data = dict(payload)
    notices = [tr_message(check["advice"]) for check in data.get("checks") or [] if check["status"] != "good"
               ] if data.get("type") == "cfd" else list(result_notices(data))
    if data.get("mesh_convergence"):
        notices.append(convergence_notice(data["mesh_convergence"]))
    if data.get("design"):
        notices += [tr_message(text) for text in data.get("warnings", [])]
    else:
        notices += [tr_message(text) for text in getattr(study_result, "warnings", None) or []]
    run = data.get("shape_opt")
    notices += [tr_message(text) for text in run.get("notes") or []] if isinstance(run, Mapping) else []
    return list(dict.fromkeys(typeset(str(notice)) for notice in notices if notice))


def build_report(
    study: Any,
    payload: Mapping[str, Any],
    *,
    study_result: Any = None,
    probe: ProbeReading | None = None,
    snapshots: Sequence[Figure] = (),
    designs: Sequence[Figure] = (),
) -> Report:
    """The report of one result; without *snapshots* the model is drawn without a window.

    *designs* are the pictures of all designs of a generative study.
    """
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError("There is no result to report. Run the study first.")
    design = payload.get("design")
    several = not design and (study_result is None or len(study_result.results) > 1)
    case = tr_name(payload.get("load_case") or "") if several else ""
    views = list(snapshots) or render_offscreen_snapshots(payload)
    setup = setup_blocks(study, payload)
    description = str(getattr(study, "description", "") or "").strip()
    if description:
        setup.insert(0, Facts(tr("Study"), [(tr("Description"), description)]))
    sections = [
        Section(tr("3D views"), views),
        Section(tr("Charts"), draw_charts(result_charts(payload, probe))),
        *(designs_section(study_result, design["name"], list(designs)) if design and study_result is not None else []),
        Section(tr("Results"), [*(design_facts(design) if design else []),
                                *result_blocks(payload, study_result=study_result, probe=probe)]),
        Section(tr("Model setup"), setup),
        Section(tr("Run and checks"), run_blocks(payload, study_result=study_result)),
    ]
    return Report(
        report_kind(study, payload),
        tr_name(getattr(study, "name", "") or payload.get("study_name") or tr("Simulation")),
        facts=header_facts(payload, case=case, study_result=study_result),
        cards=result_cards(payload),
        warnings=_warnings(payload, study_result),
        sections=[section for section in sections if section.blocks],
    )


def export_simulation_report_pdf(
    pdf_path: str | Path,
    study: Any,
    payload: Mapping[str, Any],
    *,
    study_result: Any = None,
    probe: ProbeReading | None = None,
    viewer: Any = None,
    snapshots: Sequence[Figure] | None = None,
) -> Path:
    """Write the PDF report of a study and return its path."""
    payload = reported_increment(payload, viewer)
    if snapshots is None:
        snapshots = capture_viewer_snapshots(viewer, payload)
    designs = designs_picture(study_result.results, payload["bounds"]) if payload.get("design") and study_result else []
    return write_report(pdf_path, build_report(
        study, payload, study_result=study_result, probe=probe, snapshots=snapshots, designs=designs))
