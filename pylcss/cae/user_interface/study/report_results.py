# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The main results, tables and checks of a CAE report."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from pylcss.cae.solver_backends.calculix_increments import nodal_values, physical_increments
from pylcss.cae.user_interface.cad.fea_probe import ProbeReading
from pylcss.cae.user_interface.cad.fea_quantities import fea_quantities
from pylcss.cae.user_interface.cad.crash_tables import crash_check_rows, crash_measures, crash_part_rows, spot_weld_rows
from pylcss.cae.user_interface.cad.optimization_run import (
    OptimizationRun,
    comparison_columns,
    comparison_rows,
    trial_columns,
    trial_rows,
    variable_columns,
    variable_rows,
)
from pylcss.cae.user_interface.cad.result_presentation import (
    _peak,
    factor_value,
    fea_result,
    format_number,
    is_fea,
    metric_value,
    result_metric_sections,
    result_state_rows,
    run_status,
    shown_increment,
)
from pylcss.cae.user_interface.flow.tables import flow_blocks, flow_cards, flow_run_blocks
from pylcss.cae.user_interface.generative.report import design_cards
from pylcss.cae.user_interface.generative.values import described
from pylcss.cae.user_interface.lattice.results import geometry_rows
from pylcss.cae.user_interface.study.mesh_convergence_view import convergence_table
from pylcss.cae.user_interface.study.mesh_summary import quality_rows
from pylcss.cae.user_interface.topology.results import design_volume_and_mass, objective, run_outcome
from pylcss.cae.user_interface.topology.tables import case_tables, iteration_tables
from pylcss.translation import mid_sentence, tr, tr_message, tr_name
from pylcss.user_interface.common.choices import shown_value
from pylcss.user_interface.report import Card, Facts, Table, typeset


_FORCE_HEADERS = (tr("Fx (N)"), tr("Fy (N)"), tr("Fz (N)"), tr("|F| (N)"),
                  tr("Mx (N·mm)"), tr("My (N·mm)"), tr("Mz (N·mm)"), tr("|M| (N·mm)"))
_LISTED_INCREMENTS = 30
_MOST_CARDS = 4


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _rows(value: Any) -> list[Mapping[str, Any]]:
    return [row for row in value or [] if isinstance(row, Mapping)]


def _text(value: Any, unit: str = "", scale: float = 1.0) -> str:
    """A result with its unit, or "—" when there is none."""
    return typeset(metric_value(value, unit, scale))


def _change(value: Any) -> str:
    return tr("{value:+.1f}% against the baseline", value=float(value)) if value is not None else ""


# -- main results ---------------------------------------------------------------

def result_cards(payload: Mapping[str, Any]) -> list[Card]:
    """The values that answer the question of this analysis."""
    data = dict(payload)
    kind = str(data.get("type") or "").lower()
    if kind == "cfd":
        return flow_cards(data)
    if data.get("shape_opt"):
        return _optimization_cards(data)
    if kind == "crash" or str(data.get("backend") or "").lower() == "opencourant":
        return _crash_cards(data)
    if data.get("design"):
        return design_cards(data["design"])
    if kind == "topopt_voxel":
        return _lattice_cards(data) if data.get("study_kind") == "lattice_infill" else _topology_cards(data)
    return _fea_cards(data)


def _optimization_cards(data: Mapping[str, Any]) -> list[Card]:
    """The objective, the results with a limit, and others up to four."""
    run = OptimizationRun(_mapping(data["shape_opt"]))
    return [
        Card(response.name, _text(response.of(run.selected), response.unit),
             tr("Limit {value}", value=f"{response.limit_text()} {response.unit}".strip()) if response.limit
             else run.change_text(response))
        for response in run.responses[:4]]


def _crash_cards(data: Mapping[str, Any]) -> list[Card]:
    efficiency, specific = data.get("crush_force_efficiency"), data.get("specific_energy_absorption")
    return [
        Card(tr("Peak crushing force"), _text(data.get("peak_force"), "kN"), tr("At the rigid wall, filtered")),
        Card(tr("Mean crushing force"), _text(data.get("mean_force"), "kN"),
             tr("{value} of the peak force", value=_text(efficiency, '%', 100)) if efficiency is not None else ""),
        Card(tr("Absorbed energy"), _text(data.get("absorbed_energy_kj"), "kJ"),
             tr("{value} of structure", value=_text(specific, 'kJ/kg')) if specific is not None else ""),
        Card(tr("Crush distance"), _text(data.get("crush_distance"), "mm"),
             tr("Peak deceleration {value}", value=_text(data['peak_acceleration_g'], 'g'))
             if data.get("peak_acceleration_g") is not None else ""),
    ]


def _lattice_cards(data: Mapping[str, Any]) -> list[Card]:
    infill, measured = _mapping(data.get("lattice_infill")), _mapping(_mapping(data.get("recovered_shape")).get("lattice_diagnostics"))
    values = {label: value for label, value, _meaning in geometry_rows(data)}
    built = _mapping(infill.get("built_member"))
    return [
        Card(tr("Unit cell"), shown_value(infill.get("pattern") or "—"),
             tr("Cell size {value}", value=values[tr("Cell size")]) if tr("Cell size") in values else ""),
        Card(tr("Relative density"), _text(infill.get("achieved_relative_density"), "%", 100.0),
             tr("Target {value}", value=_text(infill.get("requested_relative_density"), "%", 100.0))),
        Card(tr("Thinnest strut") if built.get("label") == "Strut diameter" else tr("Thinnest wall"),
             _text(measured.get("min_wall_thickness_mm"), "mm"), tr("Median {value}", value=_text(built.get("value"), "mm"))),
        Card(tr("Volume"), _text(data.get("volume"), "mm³")),
    ]


def _topology_cards(data: Mapping[str, Any]) -> list[Card]:
    source, analysis = _mapping(data.get("topology_source")) or data, fea_result(dict(data))
    name, value = objective(source)
    cards = [Card(name, typeset(value), tr("{count} iterations, {outcome}", count=int(source.get("iterations") or 0),
                                           outcome=mid_sentence(run_outcome(source)[0])))]
    if source.get("objective_mode") != "minimum_mass":
        cards.append(Card(tr("Volume fraction"), _text(data.get("final_vol_frac"), "%", 100.0),
                          tr("Maximum {value}", value=_text(data.get("target_vol_frac"), "%", 100.0))))
    cards.append(Card(tr("Mass"), _text(design_volume_and_mass(data)[1], "kg", 1000.0)))
    if analysis:
        cards.append(Card(tr("Maximum von Mises stress"), _text(_peak(analysis, "stress", "peak_stress_nodal"), "MPa"),
                          tr("FEA of the lattice") if data.get("generated_lattice") else tr("FEA of the CAD body")))
    return cards


def _fea_cards(data: Mapping[str, Any]) -> list[Card]:
    main = [quantity for quantity in fea_quantities(data) if quantity.main]
    # The mass closes the line, whatever had to be left out before it.
    shown = main if len(main) <= _MOST_CARDS else [*main[:_MOST_CARDS - 1], main[-1]]
    return [Card(quantity.label, typeset(quantity.text), quantity.note) for quantity in shown]


# -- tables ---------------------------------------------------------------------

def result_blocks(payload: Mapping[str, Any], *, study_result: Any = None,
                  probe: ProbeReading | None = None) -> list[Facts | Table]:
    """All tables of the results, the comparisons first and long lists last."""
    data = dict(payload)
    detail = fea_result(data) or data
    crash = str(data.get("type") or "").lower() == "crash" or str(data.get("backend") or "").lower() == "opencourant"
    if data.get("type") == "cfd":
        return flow_blocks(data) + _probe_tables(probe)
    blocks: list[Facts | Table] = []
    run = _mapping(data.get("shape_opt"))
    if run:
        blocks += _optimization_tables(run, _mapping(data.get("cad_verification") or run.get("verification")), data)
    blocks += _case_tables(data, study_result)
    if is_fea(data):
        blocks.insert(0, _quantity_table(data))
    else:
        blocks += [_section_table(title, rows) for title, rows in result_metric_sections(data)]
    blocks += _mode_tables(data) + _increment_tables(detail)
    if crash:
        blocks += _crash_tables(data)
    blocks += _assembly_tables(detail) + _reaction_tables(detail) + _heat_flow_tables(detail) + _bolt_tables(detail)
    if data.get("type") == "topopt_voxel":
        blocks += case_tables(data)
    blocks += _mesh_tables(data, detail)
    if run:
        blocks += _trial_tables(run)
    blocks += _probe_tables(probe)
    return [block for block in blocks if block.rows]


def _probe_tables(probe: ProbeReading | None) -> list[Table]:
    if probe is None:
        return []
    return [Table(tr("Probe"), [tr("Point"), "X (mm)", "Y (mm)", "Z (mm)", probe.title], [
        [f"P{number}", *_position(point), _known(value)]
        for number, (point, value) in enumerate(zip(probe.points, probe.values), start=1)])]


def _position(point: Sequence[float]) -> list[str]:
    """Coordinates to a thousandth of a millimeter."""
    return [format_number(round(float(value), 3)) for value in point]


def _known(value: float) -> str:
    return format_number(value) if np.isfinite(value) else "—"


def probe_line_table(probe: ProbeReading | None) -> list[Table]:
    """The values along the line through the probed points."""
    if probe is None or not len(probe.places):
        return []
    return [Table(tr("Probe line"), [tr("Distance (mm)"), "X (mm)", "Y (mm)", "Z (mm)", probe.title], [
        [format_number(distance), *_position(place), _known(value)]
        for distance, place, value in zip(probe.distances, probe.places, probe.line_values)])]


def _section_table(title: str, rows: Sequence[tuple[str, str, str]]) -> Table:
    """Names and values, with a column for notes if a row has one."""
    if not any(note for _name, _value, note in rows):
        return Table(title, [tr("Quantity"), tr("Value")], [[name, typeset(value)] for name, value, _note in rows])
    return Table(title, [tr("Quantity"), tr("Value"), tr("Note")],
                 [[name, typeset(value), typeset(note)] for name, value, note in rows])


def _quantity_table(data: Mapping[str, Any]) -> Table:
    quantities = fea_quantities(data)
    if not any(quantity.note for quantity in quantities):
        return Table(tr("Summary"), [tr("Quantity"), tr("Value")],
                     [[quantity.label, typeset(quantity.text)] for quantity in quantities])
    return Table(tr("Summary"), [tr("Quantity"), tr("Value"), tr("Note")],
                 [[quantity.label, typeset(quantity.text), quantity.note] for quantity in quantities])


def _optimization_tables(stored: Mapping[str, Any], verification: Mapping[str, Any], data: Mapping[str, Any]) -> list[Table]:
    run = OptimizationRun(stored)
    tables = [
        Table(tr("Baseline and selected design"), comparison_columns(), comparison_rows(run)),
        Table(tr("Design variables"), variable_columns(run), variable_rows(run)),
    ]
    tables.append(Table(
        tr("Limits on regions and load cases"), [tr("Load case"), tr("Region"), tr("Response"), tr("Value"), tr("Limit")], [
            [tr_name(row.get("case") or "—"), tr_name(row.get("scope") or "—"), tr(row.get("response") or "—"),
             _text(row.get("value"), str(row.get("unit") or "")), _text(row.get("limit"), str(row.get("unit") or ""))]
            for row in _rows(verification.get("scoped_responses") or data.get("scoped_responses"))]))
    tables.append(Table(
        tr("FEA of the exported STEP file"),
        [tr("Load case"), tr("Stress metric"), tr("Maximum stress"), tr("Maximum displacement"), tr("Mass"), tr("Untied nodes")], [
            [tr_name(row.get("case") or "—"), _text(row.get("stress_mpa"), "MPa"), _text(row.get("peak_stress_mpa"), "MPa"),
             _text(row.get("displacement_mm"), "mm"), _text(row.get("mass_kg"), "kg"), str(row.get("untied_nodes") or 0)]
            for row in _rows(verification.get("results"))]))
    return tables


def _trial_tables(stored: Mapping[str, Any]) -> list[Table]:
    run = OptimizationRun(stored)
    return [Table(tr("Trials"), trial_columns(run), trial_rows(run), note=tr("★ marks the selected design."))]


def _case_tables(data: Mapping[str, Any], study_result: Any) -> list[Table]:
    cases = _rows(data.get("case_comparison"))
    results = getattr(study_result, "results", None) or {}
    if data.get("design"):  # the other results are designs, not load cases
        return []
    if not cases and len(results) > 1:
        cases = [{
            "name": name,
            "peak_stress_mpa": _peak(result, "stress", "peak_stress_nodal"),
            "peak_displacement_mm": _peak(result, "displacement", "peak_displacement", vector=True),
            "min_safety_factor": result.get("minimum_yield_safety_factor", result.get("min_safety_factor")),
        } for name, result in results.items() if isinstance(result, dict) and not result.get("is_envelope")]
    if len(cases) < 2:
        return []
    return [Table(tr("Load cases"), [tr("Load case"), tr("Maximum stress"), tr("Maximum displacement"), tr("Minimum safety factor")], [
        [tr_name(case.get("name") or "—"), _text(case.get("peak_stress_mpa"), "MPa"),
         _text(case.get("peak_displacement_mm"), "mm"), typeset(factor_value(case.get("min_safety_factor")))] for case in cases])]


def _share(value: float) -> str:
    """A share of the mass; rounding errors of the solver are zero."""
    return "0" if abs(value) < 0.005 else f"{value:.2f}"


def _mode_tables(data: Mapping[str, Any]) -> list[Table]:
    modes = _rows(data.get("modes"))
    factors = [mode for mode in modes if mode.get("buckling_factor") is not None]
    if factors:
        return [Table(tr("Buckling modes"), [tr("Mode"), tr("Buckling load factor")],
                      [[str(mode["mode"]), _text(mode["buckling_factor"])] for mode in factors],
                      note=tr("The factor multiplies the applied loads. Below 1 the part buckles under the applied loads."))]
    tables = []
    if not data.get("complex_eigenvalues"):
        # A response made of modes has no mode shapes of its own, only their frequencies.
        modes = modes or _rows(data.get("eigenvalues"))
    if modes:
        rows = [[str(mode["mode"]), _text(mode.get("frequency_hz"))] for mode in modes]
        headers = [tr("Mode"), tr("Frequency (Hz)")]
        note = ""
        if any(mode.get("effective_mass_pct") for mode in modes):
            headers += [tr("Mass X (%)"), tr("Mass Y (%)"), tr("Mass Z (%)"), tr("Sum X (%)"), tr("Sum Y (%)"), tr("Sum Z (%)")]
            total = np.zeros(3)
            for row, mode in zip(rows, modes):
                shares = np.asarray((list(mode.get("effective_mass_pct") or []) + [0.0] * 3)[:3], dtype=float)
                total = total + shares
                row.extend(_share(value) for value in (*shares, *total))
            note = tr("Effective mass of each mode and its running sum, as shares of the whole mass.")
        tables.append(Table(tr("Natural frequencies"), headers, rows, note=note))
    tables.append(Table(tr("Complex modes"), [tr("Mode"), tr("Frequency (Hz)"), tr("Imaginary part (Hz)")], [
        [str(index), _text(mode.get("freq_hz_real")), _text(mode.get("freq_hz_imag"))]
        for index, mode in enumerate(_rows(data.get("complex_eigenvalues")), start=1)]))
    return tables


def _increment_tables(analysis: Mapping[str, Any]) -> list[Table]:
    """The largest values of every load step, time or frequency."""
    increments = list(analysis.get("increments") or [])
    increments = [increments[index] for index in physical_increments(increments)]
    if not 2 <= len(increments) <= _LISTED_INCREMENTS:
        return []
    columns = []
    for key, title, unit in (
        ("von_mises", tr("Maximum stress"), "MPa"), ("displacement_mag", tr("Maximum displacement"), "mm"),
        ("temperature", tr("Maximum temperature"), "°C"), ("peeq", tr("Maximum plastic strain"), ""),
    ):
        largest = [float(np.nanmax(field)) if field is not None and np.size(field) else None
                   for field in (nodal_values(snap, key) for snap in increments)]
        if any(value is not None for value in largest):
            columns.append((title, unit, largest))
    first = {"frequency": tr("Frequency"), "time": tr("Time")}.get(str(increments[0].get("kind")), tr("Load step"))
    return [Table(tr("Results of all steps"), [first, *(title for title, _unit, _largest in columns)], [
        [tr_message(snap.get("label") or index + 1), *(_text(largest[index], unit) for _title, unit, largest in columns)]
        for index, snap in enumerate(increments)])]


def _crash_tables(data: Mapping[str, Any]) -> list[Table]:
    return [
        Facts(tr("Crash results"), [(measure.title, typeset(measure.text)) for measure in crash_measures(data)]),
        Table(tr("Parts"), *crash_part_rows(data)),
        Table(tr("Spot welds"), *spot_weld_rows(data)),
    ]


def _assembly_tables(analysis: Mapping[str, Any]) -> list[Table]:
    return [
        Table(tr("Parts"), [tr("Part"), tr("Material"), tr("Elements"), tr("Maximum stress"), tr("Yield safety factor")], [
            [tr_name(part.get("name") or "—"), shown_value(part.get("material") or "—"),
             f"{int(part['elements']):,}" if part.get("elements") is not None else "—",
             _text(part.get("peak_stress_mpa"), "MPa"), typeset(factor_value(part.get("yield_safety_factor")))]
            for part in _rows(analysis.get("components"))]),
        Table(tr("Connections"), [tr("Parts"), tr("Type"), tr("Search tolerance"), tr("Gap"), tr("Set by")], [
            [f"{tr_name(pair.get('component_a', '—'))} – {tr_name(pair.get('component_b', '—'))}",
             tr_message(pair.get("label") or "Bonded"),
             _text(pair.get("search_tolerance_mm"), "mm"), _text(pair.get("bounding_box_gap_mm"), "mm"),
             tr("User") if pair.get("review_status") == "user_defined" else tr("Automatic search")]
            for pair in _rows(analysis.get("connections"))]),
    ]


def _reaction_tables(analysis: Mapping[str, Any]) -> list[Table]:
    if analysis.get("reaction_force") is None:
        return []
    total_force = np.asarray(analysis["reaction_force"], dtype=float).reshape(-1)
    total_moment = np.asarray(analysis.get("reaction_moment", [np.nan] * 3), dtype=float).reshape(-1)
    if total_force.size < 3:
        return []
    supports = _rows(analysis.get("support_reactions"))
    forces = [[support.get(key) for key in ("fx", "fy", "fz", "resultant_n")] for support in supports]
    forces.append([*total_force[:3], np.linalg.norm(total_force[:3])])
    moments = [[support.get(key) for key in (
        "mx_centroid", "my_centroid", "mz_centroid", "resultant_moment_centroid_nmm")] for support in supports]
    moments.append([*total_moment[:3], np.linalg.norm(total_moment[:3])] if total_moment.size >= 3 else [None] * 4)
    names = [tr_name(support.get("name") or "Support") + (" *" if support.get("shared_dofs") else "") for support in supports]
    note = tr("The moment of a support is about the centroid of its nodes, the moment of the total about the global origin.")
    moment = shown_increment(dict(analysis))
    if moment:
        note += " " + tr("These are the reactions at {moment}.", moment=tr_message(moment))
    if any(name.endswith(" *") for name in names):
        note += " " + tr("* Shares nodes with another support, so the split between them is not unique. The total is.")
    return [Table(
        tr("Support reactions"),
        [tr("Support"), *_FORCE_HEADERS],
        [[name, *force, *moment] for name, force, moment
         in zip([*names, tr("Total")], _components(forces), _components(moments))], note=note)]


def _bolt_tables(analysis: Mapping[str, Any]) -> list[Table]:
    return [Table(tr("Bolt forces"), [tr("Bolt"), tr("Pretension force (N)"), tr("Force under load (N)")], [
        [tr_name(bolt["name"]), typeset(format_number(bolt["pretension_n"])), typeset(format_number(bolt["force_n"]))]
        for bolt in _rows(analysis.get("bolt_forces"))])]


def _heat_flow_tables(analysis: Mapping[str, Any]) -> list[Table]:
    flows = _rows(analysis.get("heat_flows"))
    return [Table(tr("Heat flow through supports"), [tr("Support"), tr("Heat flow (W)")], [
        [tr_name(flow["name"]), typeset(format_number(1e-3 * flow["power_mw"]))] for flow in flows],
        note=tr("Positive: into the part."))] if flows else []


def _components(rows: Sequence[Sequence[Any]]) -> list[list[str]]:
    """Forces or moments as texts; what is only rounding error against the largest is zero."""
    known = [abs(float(value)) for row in rows for value in row if value is not None and np.isfinite(value)]
    noise = 1e-5 * max(known, default=0.0)  # CalculiX writes six digits per node
    return [["—" if value is None or not np.isfinite(value) else "0" if abs(value) <= noise
             else typeset(format_number(float(value))) for value in row] for row in rows]


def solver_history(payload: Mapping[str, Any]) -> list[Table]:
    """How the run reached the end: the iterations of an optimization or the increments of the solver. For the
    screen only.
    """
    if payload.get("type") == "topopt_voxel":
        return iteration_tables(payload)
    if payload.get("type") == "cfd":
        return flow_run_blocks(payload)
    detail = fea_result(dict(payload)) or payload
    rows = _rows(detail.get("step_summary"))
    if len(rows) < 2:
        return []
    return [Table(tr("Solver increments"), [
        tr("Step"), tr("Increment"), tr("Attempt"), tr("Iterations"), tr("Increment size (s)"), tr("Time (s)"), tr("Converged"),
    ], [[
        str(row["step"]), str(row["increment"]), str(row["attempt"]).rstrip("U"), str(row["iterations"]),
        format_number(row["increment_size"]), format_number(row["total_time"]),
        tr("Yes") if row["converged"] else tr("No"),
    ] for row in rows])]


def _mesh_tables(data: Mapping[str, Any], analysis: Mapping[str, Any]) -> list[Facts | Table]:
    blocks: list[Facts | Table] = []
    if data.get("mesh_convergence"):
        blocks.append(convergence_table(data["mesh_convergence"]))
    quality = analysis.get("mesh_quality")
    if quality is None:
        quality = getattr(analysis.get("mesh"), "quality_report", None)
    rows = quality_rows(quality) if isinstance(quality, Mapping) else []
    if rows:
        blocks.append(Facts(tr("Mesh quality"), rows))
    return blocks


# -- state of the run -----------------------------------------------------------

def run_blocks(payload: Mapping[str, Any], *, study_result: Any = None) -> list[Facts | Table]:
    """What the head of the report does not say about the run: its state, and the checks of its numbers."""
    data = dict(payload)
    if data.get("type") == "cfd":
        return flow_run_blocks(data)
    rows = [(name, str(value)) for name, value in result_state_rows(data) if name != tr("Study")]
    run = _mapping(data.get("shape_opt"))
    if run:
        rows.append((tr("Reason of the stop"), tr_message(run.get("stop_reason") or "—")))
        rows.append((tr("Trials that meet the limits"), str(run.get("feasible_evaluations") or 0)))
    head = {name for name, _value in header_facts(payload, case="*", study_result=study_result)}
    blocks: list[Facts | Table] = [Facts(tr("Run status"), [row for row in rows if row[0] not in head])]
    blocks.append(Table(tr("Solution checks"), *crash_check_rows(data)))
    return [block for block in blocks if block.rows]


def header_facts(payload: Mapping[str, Any], *, case: str = "", study_result: Any = None) -> list[tuple[str, str]]:
    """Load case, state, solver and run time, for the head of the first page."""
    data = dict(payload)
    facts = []
    if data.get("design"):
        facts.append((tr("Design"), described(data["design"])))
    if data.get("is_envelope"):
        facts.append((tr("Load case"), tr("Envelope of all load cases")))
    elif case:
        facts.append((tr("Load case"), case))
    facts.append((tr("Status"), run_status(data)))
    if data.get("type") == "cfd":
        facts.append((tr("Solver"), f"OpenFOAM, {data['solver']}"))
    elif data.get("backend"):
        facts.append((tr("Solver"), str(data["backend"])))
    if getattr(study_result, "elapsed_s", None) is not None:
        facts.append((tr("Run time"), _text(study_result.elapsed_s, "s")))
    return facts
