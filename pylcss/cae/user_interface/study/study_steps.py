# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""What the step list says about a study: the steps, their state and one line each."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from pylcss.cae.studies.conditions import LoadSettings, SupportSettings
from pylcss.cae.studies.model import Study
from pylcss.cae.studies.study_items import DESIGN_SPACE
from pylcss.cae.studies.value_labels import value_label
from pylcss.cae.user_interface.cad.fea_quantities import Quantity, fea_quantities, stress_error
from pylcss.cae.user_interface.cad.optimization_run import OptimizationRun
from pylcss.cae.user_interface.cad.result_presentation import factor_value, metric_value
from pylcss.cae.user_interface.entities import entity_count
from pylcss.cae.user_interface.flow import steps as flow_steps
from pylcss.cae.user_interface.generative.values import best_design_text, criteria_text
from pylcss.cae.user_interface.topology.layout import minimizes_mass
from pylcss.translation import mid_sentence, tr, tr_n, tr_name
from pylcss.user_interface.common.choices import shown_value
from pylcss.user_interface.common.language import listed

from .mesh_convergence_view import convergence_quantity

__all__ = [
    "Row",
    "Step",
    "condition_label",
    "geometry_text",
    "has_connections",
    "issue_key",
    "load_text",
    "needs_pick",
    "study_steps",
    "support_text",
]

ANALYSIS_TITLES = {
    "fea": tr("Analysis"),
    "crash": tr("Analysis"),
    "cfd": tr("Analysis"),
    "topopt": tr("Optimization"),
    "generative": tr("Design criteria"),
    "shape_opt": tr("Optimization"),
    "size_opt": tr("Optimization"),
    "lattice": tr("Lattice"),
}


@dataclass
class Row:
    """One line below an open step."""

    title: str
    key: tuple | None = None
    # The kind of item that a click adds; such a row has no page of its own.
    adds: str | None = None
    attention: bool = False
    muted: bool = False


@dataclass
class Step:
    title: str
    key: tuple
    state: str
    summary: str
    rows: list[Row] = field(default_factory=list)


def has_connections(study: Study | None) -> bool:
    """Whether the study joins several parts."""
    return study is not None and len(study.parts) > 1 and study.uses_calculix


def connections_label(study: Study) -> str:
    solver = study.solver
    kind = str(solver.get_property("assembly_connection") or "")
    kind = tr("Bonded") if kind == "Automatic Bonded" else value_label(kind)
    pairs = len(solver.get_property("contact_pairs") or [])
    text = tr("Connections: {kind}", kind=mid_sentence(tr(kind))) if kind else tr("Connections")
    return listed((text, tr_n("{count} pair", "{count} pairs", pairs))) if pairs else text


def condition_label(condition) -> str:
    detail = value_label(condition.type_name()) if isinstance(condition, (SupportSettings, LoadSettings)) else ""
    name = condition.name()
    text = tr_name(name)
    # A default name already says the type ("Force 2", "Fixed Support").
    if detail and not condition.has_default_name() and detail.lower() not in name.lower():
        text = listed((text, mid_sentence(tr(detail))))
    if not condition.is_enabled():
        text = tr("{name} (suppressed)", name=text)
    return text


def needs_pick(condition) -> bool:
    return condition.needs_selection() and condition.selection.lacks_picks()


def issue_key(study: Study, issue: str) -> tuple | None:
    """The outline key of the item that *issue* is about."""
    if study.kind == "cfd":
        return flow_steps.issue_step(study, issue)
    for kind, conditions in (("support", study.supports), ("load", study.loads)):
        for condition in conditions:
            if issue.startswith(f"{condition.name()}:"):
                return kind, condition
    if issue.startswith(("Add a part", "Select exactly one source part", f"A {study.title} study has",
                         "Give one body the role", "Only one body can be")):
        return "parts", None
    if issue.startswith("Add a support") or "needs a support" in issue:
        return "supports", None
    if issue.startswith(("Add a load", "Add at least one load")) or "needs a load" in issue:
        return "loads", None
    if issue.startswith(("Load case", "Every load case")):
        return "load_cases", None
    if issue.startswith("Connections:") and has_connections(study):
        return "connections", None
    if issue.startswith("Impact") and study.impact is not None:
        return "impact", study.impact
    if issue.startswith(("Connections:", "Solver:", "Modal", "Optimization:", "Spot welds")):
        return "solver", None
    if issue.startswith("Mesh"):
        return "mesh", None
    part = next((p for p in study.parts if issue.startswith(f"{p.name}:")), None)
    return ("part", part) if part is not None else None


# Kinds of outline key that belong to each step.
_STEP_KINDS = {
    "geometry": {"parts", "part", "connections", "selection_sets", "selection_set", "coordinate_system"},
    "region": {"region"},
    "fluid": {"fluid"},
    "boundaries": {"boundaries", "boundary"},
    "mesh": {"mesh"},
    "supports": {"supports", "support"},
    "loads": {"loads", "load", "load_cases"},
    "impact": {"impact"},
    "solver": {"solver"},
}


def load_text(load: LoadSettings) -> str:
    """Type and size of a load, such as "Pressure, 4 MPa"."""
    kind = load.type_name()
    value = None
    if kind == "Pressure":
        value = f"{float(load.get_property('pressure') or 0.0):g} MPa"
    elif kind == "Force":
        try:
            if str(load.get_property("force_definition")) == "Components":
                parts = [float(load.get_property(f"force_{axis}") or 0.0) for axis in "xyz"]
                size = sum(part * part for part in parts) ** 0.5
            else:
                size = abs(float(load.get_property("force_magnitude") or 0.0))
            value = f"{size / 1e6:g} MN" if size >= 1e6 else f"{size:,.6g} N"
        except (TypeError, ValueError):
            value = None
    elif kind == "Gravity":
        value = shown_value(load.get_property("gravity_direction") or "")
    return listed((shown_value(kind), value)) if value else shown_value(kind)


def _where(condition) -> str:
    count = len(condition.selection.picked_indices())
    if not count:
        return ""
    return entity_count(count, str(condition.selection.get_property("entity_type") or "Face"))


def support_text(support: SupportSettings) -> str:
    """Type and place of a support, such as "Fixed, 4 faces"."""
    return listed(text for text in (shown_value(support.type_name()), _where(support)) if text)


def geometry_text(study: Study, part) -> str:
    """Material of *part*, or how its geometry is made when it has none."""
    if study.kind == "generative" and part.role != DESIGN_SPACE:
        return shown_value(part.role)
    if not study.uses_material:
        return shown_value(part.geometry.source)
    preset = str(part.material.get_property("preset") or "")
    return shown_value(preset).split(" (")[0] if preset and preset != "Custom" else tr("Custom material")


def _geometry_text(study: Study) -> str:
    if not study.parts:
        return tr("Add a body") if study.kind == "generative" else tr("Add a part")
    if len(study.parts) > 1:
        return (tr_n("{count} body", "{count} bodies", len(study.parts)) if study.kind == "generative"
                else tr_n("{count} part", "{count} parts", len(study.parts)))
    part = study.parts[0]
    return listed((tr_name(part.name), mid_sentence(geometry_text(study, part))))


def _analysis_text(study: Study) -> str:
    solver = study.solver
    if study.kind == "fea":
        kind = str(solver.get_property("analysis_type") or "Static Structural")
        if kind == "Modal":
            modes = int(solver.get_property("num_modes") or 0)
            return tr_n("Modal, {count} mode", "Modal, {count} modes", modes)
        return shown_value(kind)
    if study.kind == "crash":
        return tr("Explicit dynamics")
    if study.kind == "cfd":
        return flow_steps.solver_text(solver)
    if study.kind == "lattice":
        return tr("Unit cells and density")
    if study.kind in {"shape_opt", "size_opt"}:
        count = len(solver.enabled_variables())
        return tr_n("{count} design variable", "{count} design variables", count)
    if study.kind == "generative":
        return criteria_text(study)
    return tr("Minimize mass") if minimizes_mass(solver) else tr("Maximize stiffness")


def _answers(payload: dict) -> list[Quantity]:
    return fea_quantities(payload) if payload.get("type") in {"fea", "external_solver", "modal"} else []


def _result_text(study: Study, payload: dict) -> str:
    """The first answer of the analysis, such as "Safety factor 2.62"."""
    if study.kind == "cfd":
        return flow_steps.result_text(payload)
    if payload.get("design"):
        return best_design_text(payload["design"])
    if payload.get("shape_opt"):
        run = OptimizationRun(payload["shape_opt"])
        if run.objective is not None:
            value = metric_value(run.objective.of(run.selected), run.objective.unit)
            return f"{value} ({run.change_text(run.objective)})"
    answers = _answers(payload)
    if not answers:
        return tr("Finished")
    factor = payload.get("minimum_yield_safety_factor", payload.get("min_safety_factor"))
    if factor is not None and payload.get("analysis_type") != "Linear Buckling":
        return tr("Safety factor {factor}", factor=factor_value(factor))
    return listed((answers[0].text, mid_sentence(answers[0].note))) if payload["type"] == "modal" else (
        tr("{label}: {value}", label=answers[0].label, value=answers[0].text))


def study_steps(
    study: Study,
    *,
    issues: Sequence[str],
    mesh_elements: int | None = None,
    hidden_parts: Sequence[str] = (),
    result: dict | None = None,
    has_result: bool = False,
    result_note: str = "",
    running: bool = False,
) -> list[Step]:
    """Describe every step of *study* in the order of the work."""
    modal = study.kind == "fea" and study.solver.is_modal
    problem_kinds = {key[0] for key in (issue_key(study, issue) for issue in issues) if key}
    problem_items = [key[1] for key in (issue_key(study, issue) for issue in issues) if key and key[1] is not None]

    def state(step: str, empty: bool) -> str:
        if empty:
            return "todo"
        return "attention" if problem_kinds & _STEP_KINDS[step] else "done"

    acting = [*study.acting_supports(), *study.acting_loads()]

    def condition_rows(kind: str, conditions) -> list[Row]:
        return [
            Row(condition_label(item), (kind, item),
                attention=(item in acting and needs_pick(item)) or any(item is problem for problem in problem_items),
                muted=item not in acting)
            for item in conditions
        ]

    steps = []
    geometry_key = ("part", study.parts[0]) if len(study.parts) == 1 else ("parts", None)
    rows = []
    if len(study.parts) > 1:
        for part in study.parts:
            hidden = part.name in hidden_parts
            name = tr_name(part.name)
            if study.kind == "generative" and shown_value(part.role) not in name:
                name = listed((name, mid_sentence(shown_value(part.role))))
            rows.append(Row(tr("{name} (hidden)", name=name) if hidden else name, ("part", part),
                            attention=any(part is problem for problem in problem_items), muted=hidden))
    if not study.single_part:
        rows.append(Row(tr("+ Add body") if study.kind == "generative" else tr("+ Add part"), adds="part"))
    if has_connections(study):
        rows.append(Row(connections_label(study), ("connections", None)))
    if study.uses_calculix or study.selection_sets:
        rows.extend(Row(tr_name(name), ("selection_set", name)) for name in study.selection_sets)
        rows.append(Row(tr("+ Name a selection"), adds="selection_set"))
    rows.extend(Row(tr_name(entry["name"]), ("coordinate_system", entry["name"])) for entry in study.coordinate_systems)
    steps.append(Step(tr("Geometry"), geometry_key, state("geometry", not study.parts), _geometry_text(study), rows))

    if study.kind == "cfd":
        solver = study.solver
        boundaries = [
            Row(tr_name(item.name()) if item.is_enabled() else tr("{name} (suppressed)", name=tr_name(item.name())),
                ("boundary", item), attention=any(item is problem for problem in problem_items),
                muted=not item.is_enabled())
            for item in study.boundaries]
        # Without a condition a body in a stream has plain walls; a flow through a region needs its openings.
        empty = not boundaries and not solver.is_external
        steps += [
            Step(tr("Flow region"), ("region", None), state("region", False), flow_steps.region_text(solver)),
            Step(tr("Fluid"), ("fluid", None), state("fluid", False), flow_steps.fluid_text(solver)),
            Step(tr("Boundary conditions"), ("boundaries", None), state("boundaries", empty),
                 flow_steps.boundaries_text(study), [*boundaries, Row(tr("+ Add boundary condition"), adds="boundary")]),
            Step(tr("Mesh"), ("mesh", None), state("mesh", False), flow_steps.mesh_text(solver, mesh_elements)),
        ]

    if study.uses_mesh:
        size = f"{float(study.mesh.get_property('element_size') or 0.0):g} mm"
        kind = str(study.mesh.get_property("mesh_type") or "")
        text = (tr("{count:,} elements, {size}", count=mesh_elements, size=size) if mesh_elements
                else listed((shown_value(kind), size)))
        steps.append(Step(tr("Mesh"), ("mesh", None), state("mesh", False), text))

    if study.uses_supports:
        count = len(study.supports)
        if count == 1:
            support = study.supports[0]
            text = listed(part for part in (tr_name(support.name()), _where(support)) if part)
        elif count:
            text = tr_n("{count} support", "{count} supports", count)
        else:
            text = tr("Optional") if modal else tr("None yet")
        empty_state = "optional" if modal else "todo"
        current = empty_state if not count else state("supports", False)
        steps.append(Step(tr("Supports"), ("supports", None), current, text,
                          [*condition_rows("support", study.supports), Row(tr("+ Add support"), adds="support")]))

    if study.uses_loads and (not modal or study.solver.get_property("prestressed_modal")):
        count = len(study.loads)
        cases = len(study.load_cases)
        if count == 1:
            text = load_text(study.loads[0])
        else:
            text = tr_n("{count} load", "{count} loads", count) if count else tr("None yet")
        if cases > 1:
            text = listed((text, tr_n("{count} load case", "{count} load cases", cases)))
        rows = [*condition_rows("load", study.loads), Row(tr("+ Add load"), adds="load")]
        if not modal and study.kind in {"fea", "topopt", "generative", "shape_opt", "size_opt"} and (count or cases):
            rows.append(Row(tr("Load cases ({cases})", cases=cases) if cases else tr("Load cases"), ("load_cases", None)))
        steps.append(Step(tr("Loads"), ("loads", None), state("loads", not count), text, rows))

    if study.impact is not None:
        speed = sum(float(study.impact.get_property(f"velocity_{axis}") or 0.0) ** 2 for axis in "xyz") ** 0.5
        attention = needs_pick(study.impact) or "impact" in problem_kinds
        steps.append(Step(tr("Impact"), ("impact", study.impact), "attention" if attention else "done",
                          f"{speed:g} m/s"))

    steps.append(Step(ANALYSIS_TITLES[study.kind], ("solver", None), state("solver", False), _analysis_text(study)))

    if running:
        steps.append(Step(tr("Results"), ("results", None), "running", tr("Running")))
    elif not has_result:
        steps.append(Step(tr("Results"), ("results", None), "todo", tr("Not run yet")))
    else:
        result = result or {}
        doubtful = stress_error(result) is not None or any(quantity.alert for quantity in _answers(result)) or bool(
            result.get("mesh_convergence") and convergence_quantity(result["mesh_convergence"]).alert)
        steps.append(Step(tr("Results"), ("results", None), "attention" if result_note or doubtful else "done",
                          result_note or _result_text(study, result)))
    return steps
