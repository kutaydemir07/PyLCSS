# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The model setup of a CAE report: every setting that applies, named as on the pages."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pylcss.cae.design_studio.topology_optimization.geometry.non_design import read_non_design_regions
from pylcss.cae.studies.geometry import GeometrySettings
from pylcss.cae.studies.model import Study
from pylcss.cae.studies.settings import SettingsBlock
from pylcss.cae.studies.shell_mesh import element_count
from pylcss.cae.studies.solvers import THERMAL_ANALYSES
from pylcss.cae.user_interface.cad.result_presentation import fea_result
from pylcss.cae.user_interface.flow.tables import flow_setup_blocks
from pylcss.cae.user_interface.generative.layout import criteria_layout
from pylcss.cae.user_interface.lattice.infill_layout import infill_layout
from pylcss.cae.user_interface.lattice.optimization_form import cell_layout
from pylcss.cae.user_interface.entities import entity_count, entity_name, entity_plural
from pylcss.cae.user_interface.number_input import unit_of_label
from pylcss.cae.user_interface.topology.layout import is_solid, topology_layout
from pylcss.translation import tr, tr_message, tr_name
from pylcss.user_interface.common.choices import shown_value
from pylcss.user_interface.common.language import listed
from pylcss.user_interface.report import Facts, Table, typeset

from . import layouts
from .analysis_steps import UNTIMED_STEP_TYPES
from .forms import Field, Section

# Where a run writes its files and how long it may take say nothing about the model.
_NOT_REPORTED = frozenset({
    "external_work_dir", "external_timeout_s", "parameter_timeout_s", "code", "parameters",
    "force_definition",
})
# Listed only when they differ from the default.
_USUAL = frozenset({"csys_name", "orientation_csys", "centered"})
# Vectors whose zero components are left out as long as one component is not zero.
_VECTORS = ("force", "moment", "edge_load", "body_force", "velocity", "vector_angle")
# What the pairs of numbers of a curve are.
_CURVES = {"flow_curve": tr("Flow curve: plastic strain, true stress in MPa")}
_LISTED_POINTS = 12


def number_text(value: Any, unit: str = "") -> str:
    """A setting with all its digits: "210,000 MPa", "1.2×10⁻⁵ 1/°C"."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value if value is not None else "—")
    if not np.isfinite(number):
        return "—"
    number = float(f"{number:.12g}")  # 7850, not 7850.000000000001, after a change of units
    text = f"{int(number):,}" if number == int(number) and abs(number) < 1e12 else f"{number:.6g}"
    return typeset(f"{text}{'' if unit == '°' else ' '}{unit}" if unit else text)


def _shown_fields(block: SettingsBlock, layout: Iterable[Field | Section]) -> list[tuple[Field, bool]]:
    """The fields that apply now, and whether their section starts closed on the page."""
    fields: list[tuple[Field, bool]] = []
    for item in layout:
        if isinstance(item, Section):
            if item.visible is None or item.visible(block):
                closed = item.starts_closed(block)
                fields.extend((field, closed) for field in item.fields)
        else:
            fields.append((item, False))
    return [(field, closed) for field, closed in fields
            if block.spec(field.name) is not None and (field.visible is None or field.visible(block))]


def _points_text(value: Any, scale: float = 1.0) -> str:
    """The rows of a curve or table setting, or their number when there are many.

    *scale* turns the values after the first column into the unit of the label.
    """
    if isinstance(value, str):
        return value.strip()
    rows = [row if isinstance(row, (list, tuple)) else [row] for row in value or []]
    if len(rows) > _LISTED_POINTS:
        return tr("{rows_count} points", rows_count=len(rows))
    if scale != 1.0:
        rows = [[row[0], *(float(item) * scale for item in row[1:])] for row in rows]
    return "; ".join(", ".join(number_text(item) for item in row) for row in rows)


def _value_text(block: SettingsBlock, field: Field, unit: str) -> str:
    declared = block.spec(field.name)
    value = block.get_property(field.name)
    if field.text is not None:
        return typeset(field.text(block))
    if declared.widget_type in {"bool", "checkbox"}:
        return tr("On") if value else tr("Off")
    if declared.widget_type == "combo" or declared.items or field.items:
        labels = field.labels or {}
        return typeset(str(labels.get(str(value), shown_value(value))))
    if declared.widget_type in {"float", "int"}:
        try:
            number = float(value or 0.0) * field.scale
        except (TypeError, ValueError):
            return str(value)
        return field.special_zero if _is_special(block, field) else number_text(number, unit)
    if declared.widget_type == "file":
        return Path(str(value)).name if value else "—"
    if isinstance(value, (list, tuple)):
        return _points_text(value, field.scale)
    return str(value if value not in (None, "") else "—")


def _is_special(block: SettingsBlock, field: Field) -> bool:
    """Whether the page shows a word such as "Off" instead of the number."""
    if field.special_zero is None:
        return False
    # A spin box shows it at its lowest value, a number field at zero.
    special = float(field.minimum or 0.0) if block.spec(field.name).widget_type == "int" else 0.0
    try:
        return float(block.get_property(field.name) or 0.0) == special
    except (TypeError, ValueError):
        return False


def _is_zero_component(block: SettingsBlock, name: str) -> bool:
    stem, _, axis = name.rpartition("_")
    if stem not in _VECTORS or axis not in {"x", "y", "z"}:
        return False
    try:
        size = {letter: float(block.get_property(f"{stem}_{letter}") or 0.0) for letter in "xyz"}
    except (TypeError, ValueError):
        return False
    return size[axis] == 0.0 and any(size.values())


def setting_rows(block: SettingsBlock, layout: Iterable[Field | Section],
                 *, skip: Sequence[str] = ()) -> list[tuple[str, str]]:
    """Name and value of every setting that applies, as the page of *block* shows them.

    A section that starts closed on the page lists only what differs from its default.
    """
    rows: list[tuple[str, str]] = []
    for field, closed in _shown_fields(block, layout):
        name = field.name
        value = block.get_property(name)
        if name in _NOT_REPORTED or name in skip or _is_zero_component(block, name):
            continue
        if re.fullmatch(r"(displacement|rotation)_[xyz]_enabled", name):
            continue  # The value of a prescribed direction follows in its own row.
        if isinstance(value, (list, tuple)) and value and isinstance(value[0], Mapping):
            continue  # Steps, welds and contact pairs have their own tables.
        if (closed or name in _USUAL) and value == block.spec(name).default:
            continue
        if value in (None, "", []) or (field.special_zero == tr("Off") and _is_special(block, field)):
            continue
        label = field.label
        unit = unit_of_label(label)
        text = label[:label.rindex("(")].strip() if unit else label
        rows.append((_CURVES.get(name, text), _value_text(block, field, unit)))
    return rows


def _lines(rows: Iterable[tuple[str, str]]) -> str:
    return "\n".join(f"{name}: {value}" for name, value in rows) or "—"


# -- parts --------------------------------------------------------------------

def geometry_text(study: Study, geometry: SettingsBlock) -> str:
    get = geometry.get_property
    source = str(get("source") or "Box")
    if source == "Box":
        text = tr("Box, {length} × {width} × {height} mm", length=number_text(get("length_x")),
                  width=number_text(get("width_y")), height=number_text(get("height_z")))
    elif source == "Cylinder":
        text = tr("Cylinder, Ø{diameter} × {length} mm, axis {axis}", diameter=number_text(get("diameter")),
                  length=number_text(get("length")), axis=get("axis") or "Z")
    elif source == "Tube":
        text = tr("Tube, {width} × {height} × {wall} mm, length {length} mm, axis {axis}",
                  width=number_text(get("tube_width")), height=number_text(get("tube_height")),
                  wall=number_text(get("wall_thickness")), length=number_text(get("length")), axis=get("axis") or "Z")
    else:
        rows = setting_rows(geometry, layouts.geometry_layout(study), skip=("source", "filepath", "centered"))
        path = str(get("filepath") or "") if source not in {"CadQuery Script", "Plate Surface", "Beam Centerline"} else ""
        text = "\n".join([shown_value(source), *([Path(path).name] if path else []),
                          *(f"{name}: {value}" for name, value in rows)])
    return text


def _parameters(geometry: GeometrySettings) -> list[tuple[str, str]]:
    """The dimensions that a script or FreeCAD part reads, one ``name = value`` a line."""
    pairs = (line.partition("=") for line in str(geometry.get_property("parameters") or "").splitlines())
    return [(name.strip(), number_text(value.strip())) for name, sign, value in pairs
            if sign and geometry.uses_parameter(name.strip())]


def _body_blocks(study: Any, material: Mapping[str, Any] | None) -> list[Facts | Table]:
    """The bodies of a generative study with their roles, and the material of the reported design."""
    blocks: list[Facts | Table] = [Table(tr("Bodies"), [tr("Body"), tr("Role"), tr("Geometry")], [
        [tr_name(part.name), shown_value(part.role), geometry_text(study, part.geometry)] for part in study.parts])]
    blocks += [Facts(tr("Parameters of {name}", name=tr_name(part.name)), values)
               for part in study.parts if (values := _parameters(part.geometry))]
    if material:
        rows = [(tr("Material"), shown_value(material["name"])),
                (tr("Young's modulus (MPa)"), number_text(material["E"])),
                (tr("Poisson's ratio"), number_text(material["nu"])),
                (tr("Density (kg/m³)"), number_text(material["rho"] * 1e12))]
        if material.get("yield_strength"):
            rows.append((tr("Yield strength (MPa)"), number_text(material["yield_strength"])))
        blocks.append(Facts(tr("Material"), rows))
    return blocks


def _part_blocks(study: Any, design_material=None) -> list[Facts | Table]:
    parts = list(study.parts)
    if not parts:
        return []
    if study.kind == "generative":
        return _body_blocks(study, design_material)
    sections = [layouts.section_of(study, part) for part in parts] if study.uses_mesh else []
    titles = list(dict.fromkeys(section[0] for section in sections if section))
    headers = [tr("Part"), tr("Geometry"), *([tr("Material")] if study.uses_material else []),
               *titles]
    rows = []
    for number, part in enumerate(parts):
        row = [tr_name(part.name), geometry_text(study, part.geometry)]
        if study.uses_material:
            row.append(shown_value(part.material.get_property("preset") or "Custom"))
        if titles:
            _title, settings, fields = sections[number]
            row.append(_lines(setting_rows(settings, fields)))
        rows.append(row)
    blocks: list[Facts | Table] = [Table(tr("Parts"), headers, rows)]
    for part in parts:
        if values := _parameters(part.geometry):
            blocks.append(Facts(tr("Parameters of {name}", name=tr_name(part.name)), values))
    if study.uses_material:
        materials: dict[tuple, list[str]] = {}
        for part in parts:
            materials.setdefault(tuple(setting_rows(part.material, layouts.material_layout(study))), []).append(tr_name(part.name))
        for values, names in materials.items():
            blocks.append(Facts(tr("Material"), values if len(materials) == 1
                                else [(tr("Parts"), listed(names)), *values]))
    return blocks


# -- mesh ---------------------------------------------------------------------

def _mesh_facts(study: Any, payload: Mapping[str, Any]) -> Facts | None:
    rows = setting_rows(study.mesh, layouts.mesh_layout(study)) if study.uses_mesh else []
    rows += [
        (tr("Element size of {name}", name=tr_name(control.name)), number_text(control.size_mm, "mm")) for control in study.mesh_controls
    ]
    mesh = (fea_result(dict(payload)) or payload).get("mesh")
    if mesh is not None and hasattr(mesh, "p") and hasattr(mesh, "t"):
        rows += [(tr("Nodes"), f"{np.shape(mesh.p)[1]:,}"), (tr("Elements"), f"{element_count(mesh):,}")]
    return Facts(tr("Mesh"), rows) if rows else None


# -- supports and loads -------------------------------------------------------

def selection_text(selection: Any) -> str:
    if selection is None:
        return "—"
    get = selection.get_property
    part = str(get("part") or "").strip()
    method = str(get("selector_type") or "").strip()
    entity = str(get("entity_type") or "Face")

    def point(*names: str) -> str:
        return "(" + ", ".join(number_text(get(name)) for name in names) + ") mm"

    if method == "Direction":
        direction = str(get("direction") or "").strip()
        text = tr("{entity} rule {direction}", entity=entity_name(entity), direction=direction)
        if direction[:1] in {"<", ">"} and direction[1:].upper() in {"X", "Y", "Z"}:
            text = tr("outermost {entity} in {direction}", entity=entity_name(entity),
                      direction=("-" if direction[0] == "<" else "+") + direction[1:].upper())
    elif method == "Coordinate Range":
        text = str(get("range_expr") or "")
    elif method == "Mesh Condition":
        text = str(get("condition") or "")
    elif method == "Tag":
        text = tr("{entity} tag “{tag}”", entity=entity_name(entity), tag=get("tag"))
    elif method == "Index":
        text = tr("{entity} index {index}", entity=entity_name(entity), index=get("face_index"))
    elif method == "NearestToPoint":
        text = tr("{entity} nearest to {point}", entity=entity_name(entity), point=point("near_x", "near_y", "near_z"))
    elif method == "Box":
        text = tr("{entities} in the box {start} to {end}", entities=entity_plural(entity),
                  start=point("box_min_x", "box_min_y", "box_min_z"), end=point("box_max_x", "box_max_y", "box_max_z"))
    elif method == "Largest Area":
        text = tr("{entity} with the largest area", entity=entity_name(entity))
    elif method == "Picked":
        count = len(selection.picked_indices())
        text = tr("{items} picked", items=entity_count(count, entity)) if count else tr("None")
    else:
        text = shown_value(method) or tr("All")
    return f"{tr_name(part)}: {text}" if part else text


def _condition_row(condition: Any, layout: Sequence[Field | Section], type_field: str) -> list[str]:
    labels = next((field.labels for field in layout
                   if isinstance(field, Field) and field.name == type_field), None) or {}
    kind = str(condition.get_property(type_field))
    placed = condition.needs_selection()
    return [tr_name(condition.name()), tr(labels[kind]) if kind in labels else shown_value(kind),
            _lines(setting_rows(condition, layout, skip=(type_field,))),
            selection_text(condition.selection) if placed else tr("Every part")]


def _active(conditions: Iterable[Any]) -> list[Any]:
    return [condition for condition in conditions if condition.get_property("enabled") is not False]


def _condition_blocks(study: Any) -> list[Facts | Table]:
    blocks: list[Facts | Table] = []
    if supports := _active(study.supports):
        layout = layouts.support_layout(study)
        blocks.append(Table(tr("Supports"), [tr("Name"), tr("Type"), tr("Values"), tr("Applies to")],
                            [_condition_row(support, layout, "support_type") for support in supports]))
    cases = list(study.load_cases)
    if loads := _active(study.loads):
        layout = layouts.load_layout(study)
        rows = [_condition_row(load, layout, "load_type") for load in loads]
        headers = [tr("Name"), tr("Type"), tr("Values"), tr("Applies to")]
        if len(cases) > 1:
            headers.append(tr("Load cases"))
            for row, load in zip(rows, loads):
                names = [tr_name(case.name) for case in cases if load.name() in case.loads and case.applies(load.name())]
                row.append(tr("All") if len(names) == len(cases) else "\n".join(names) or tr("None"))
        blocks.append(Table(tr("Loads"), headers, rows))
    if len(cases) > 1:
        weighted = study.kind in {"topopt", "generative"}
        blocks.append(Table(tr("Load cases"), [tr("Load case"), tr("Loads"), *([tr("Weight")] if weighted else [])], [
            [tr_name(case.name), listed(tr_message(case.load_text(name)) for name in case.loads) or "—",
             *([number_text(case.weight)] if weighted else [])] for case in cases]))
    if study.kind == "crash" and study.impact is not None:
        impact = study.impact
        rows = setting_rows(impact, layouts.impact_layout())
        if impact.needs_selection():
            rows.append((tr("Impact face"), selection_text(impact.selection)))
        blocks.append(Facts(tr("Impact"), rows))
    return blocks


# -- solver -------------------------------------------------------------------

def _topology_layout(study: Any) -> list[Field]:
    kind, *others = [field for section in topology_layout(study)
                     if section.visible is None or section.visible(study.solver) for field in section.fields]
    return [kind, *(cell_layout() if not is_solid(study.solver) else []), *others]


def _table_of(title: str, headers: Sequence[str], rows: Iterable[Sequence[str]]) -> list[Table]:
    rows = [list(row) for row in rows]
    return [Table(title, headers, rows)] if rows else []


def _entries(block: SettingsBlock, name: str) -> list[Mapping[str, Any]]:
    return [entry for entry in block.get_property(name) or [] if isinstance(entry, Mapping)]


def _step_row(step: Mapping[str, Any]) -> list[str]:
    """One step of a Multi-Step analysis; "—" for what its type does not have."""
    kind = str(step.get("step_type") or "Static")
    timed = kind not in UNTIMED_STEP_TYPES
    steady = bool(step.get("steady_state", True)) if kind in THERMAL_ANALYSES else None
    bends = bool(step.get("nlgeom")) if timed and kind != "Heat Transfer" else None
    return [
        tr_name(step.get("name") or "—"), shown_value(kind),
        number_text(step.get("time_period") or 1.0, "s") if timed and not steady else "—",
        *("—" if value is None else tr("On") if value else tr("Off") for value in (bends, steady))]


def _solver_blocks(study: Any) -> list[Facts | Table]:
    solver = study.solver
    kind = study.kind
    if kind == "fea":
        blocks: list[Facts | Table] = [Facts(tr("Analysis settings"), setting_rows(solver, layouts.fea_solver_layout(study)))]
        if str(solver.get_property("analysis_type")) == "Multi-Step":
            blocks += _table_of(
                tr("Analysis steps"),
                [tr("Step"), tr("Type"), tr("Duration"), tr("Large deflection"), tr("Steady state")],
                map(_step_row, _entries(solver, "analysis_steps")))
    elif kind == "crash":
        rows = setting_rows(solver, layouts.crash_solver_layout(study))
        rows += setting_rows(solver, layouts.crash_filter_layout(study))
        blocks = [Facts(tr("Analysis settings"), rows)]
        blocks += _table_of(tr("Spot welds"), [tr("Parts"), tr("Pitch"), tr("Diameter"), tr("Normal failure"), tr("Shear failure")], (
            [" – ".join(tr_name(name) for name in weld.get("parts") or []), number_text(weld.get("pitch_mm"), "mm"),
             number_text(weld.get("diameter_mm"), "mm"),
             number_text(weld["normal_failure_kN"], "kN") if weld.get("normal_failure_kN") else tr("None"),
             number_text(weld["shear_failure_kN"], "kN") if weld.get("shear_failure_kN") else tr("None")]
            for weld in _entries(solver, "spot_welds")))
    elif kind in {"shape_opt", "size_opt"}:
        blocks = [Facts(tr("Optimization settings"), setting_rows(solver, layouts.shape_opt_solver_layout(study)))]
    elif kind == "topopt":
        blocks = [Facts(tr("Optimization settings"), setting_rows(solver, _topology_layout(study)))]
    elif kind == "generative":
        blocks = [Facts(tr("Design criteria"), setting_rows(solver, [
            field for section in criteria_layout(study) for field in section.fields]))]
    else:
        blocks = [Facts(tr("Lattice settings"), setting_rows(solver, infill_layout()))]
    if kind in {"topopt", "generative", "lattice"} and solver.get_property("non_design_enabled"):
        regions = read_non_design_regions(solver.get_property("non_design_regions") or "[]")
        blocks += _table_of(tr("Non-design regions"), [tr("Region"), tr("Layer thickness"), tr("Faces")], (
            [tr_name(region.get("name") or f"Region {index}"), number_text(region["thickness_mm"], "mm"),
             str(len(region["face_indices"]))]
            for index, region in enumerate(regions, start=1)))
    if len(study.parts) > 1 and solver.has_property("assembly_connection"):
        blocks.append(Facts(tr("Connections"), setting_rows(solver, layouts.connections_layout(study))))
        blocks += _table_of(tr("Pair overrides"), [tr("Parts"), tr("Type"), tr("Friction")], (
            [" – ".join(tr_name(name) for name in pair.get("parts") or []), shown_value(pair.get("type") or "—"),
             number_text(pair["friction"]) if pair.get("type") == "Frictional" and pair.get("friction") is not None else "—"]
            for pair in _entries(solver, "contact_pairs")))
    return [block for block in blocks if block.rows]


def setup_blocks(study: Any, payload: Mapping[str, Any]) -> list[Facts | Table]:
    """Parts, materials, mesh, supports, loads and solver settings of *study*."""
    if study is None:
        return []
    if study.kind == "cfd":
        return flow_setup_blocks(study)
    mesh = _mesh_facts(study, payload)
    return [*_part_blocks(study, payload.get("design_material")), *([mesh] if mesh else []), *_condition_blocks(study), *_solver_blocks(study)]
