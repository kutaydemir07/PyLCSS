# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Short result labels and observed states shared by CAE result views."""

from __future__ import annotations

from typing import Any

import numpy as np


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def analysis_label(data: dict[str, Any]) -> str:
    kind = str(data.get("type") or "").lower()
    if str(data.get("backend") or "").lower() == "opencourant":
        return "Crash / Impact"
    if kind == "topopt_voxel":
        if data.get("study_kind") == "lattice_infill":
            return "Lattice Infill"
        if data.get("generated_lattice"):
            return "Generated Lattice"
        if data.get("lattice_optimization"):
            return "Lattice Optimization"
        return "Topology Optimization"
    return {"fea": "Structural FEA", "external_solver": "Structural FEA",
            "modal": "Modal Analysis", "crash": "Crash / Impact"}.get(kind, "Results")


def run_status(data: dict[str, Any]) -> str:
    if data.get("generated_lattice") or data.get("study_kind") == "lattice_infill":
        return "Generated"
    status = str(data.get("external_status") or data.get("engine_status") or "").lower()
    if status == "failed_with_results":
        return "Partial results"
    if data.get("error") or any(word in status for word in ("fail", "error", "abort")):
        return "Failed"
    if "timeout" in status or "timed_out" in status:
        return "Timed out"
    if "cancel" in status:
        return "Cancelled"
    if status in {"deck_written", "deck_staged", "prepared"}:
        return "Input prepared"
    if status in {"queued", "running", "not_run", "not_started"}:
        return {"queued": "Queued", "running": "Running", "not_run": "Not run", "not_started": "Not started"}[status]
    if "missing" in status or "unavailable" in status:
        return "Results unavailable"
    # A linear static solve has no iterations to converge.
    linear = (str(data.get("type") or "") in {"fea", "external_solver"}
              and str(data.get("analysis_type") or "Linear") == "Linear")
    if data.get("converged") is not None and not (linear and data["converged"]):
        return "Converged" if data["converged"] else "Not converged"
    return "Completed"


def fea_context_rows(data: dict[str, Any], *, include_case: bool = True) -> list[tuple[str, str]]:
    rows = []
    if data.get("study_name"):
        rows.append(("Study", str(data["study_name"])))
    if include_case and data.get("load_case"):
        rows.append(("Load case", str(data["load_case"])))
    if data.get("is_envelope"):
        rows.append(("Shape", "Undeformed. Envelope values can come from different load cases."))
        if data.get("peak_stress_case"):
            rows.append(("Case with peak stress", data["peak_stress_case"]))
        if data.get("peak_displacement_case"):
            rows.append(("Case with peak displacement", data["peak_displacement_case"]))
    if data.get("stress_location") == "nodal_extrapolated":
        rows.append(("Stress recovery", "Extrapolated to nodes"))
    if data.get("stress_location") == "expanded_section":
        rows.append(("Elements", str(data.get("structural_elements") or "")))
        rows.append(("Stress recovery", "Extrapolated on the expanded section"))
    if data.get("type") == "modal" and data.get("modes"):
        rows.append(("Mode shape amplitude", "Relative"))
    missed_ties = int(_mapping(data.get("tie_diagnostics")).get("missed_node_count") or 0)
    if missed_ties:
        rows.append(("Assembly interfaces", f"{missed_ties:,} untied secondary nodes · Review"))
    comparison = _mapping(data.get("mesh_comparison"))
    if comparison:
        rows.append(("Nearest-node stress", f"{comparison['baseline']['stress_mpa']:.3g} → "
                                            f"{comparison['stress_mpa']:.3g} MPa"))
        rows.append(("Offset from reference point", f"{comparison['distance_mm']:.3g} mm"))
    return rows


def result_state_rows(data: dict[str, Any]) -> list[tuple[str, str]]:
    if data.get("type") == "crash" or str(data.get("backend") or "").lower() == "opencourant":
        return crash_status_rows(data)
    rows = [("Status", run_status(data))]
    if data.get("type") in {"fea", "external_solver", "modal"}:
        rows.extend(fea_context_rows(data))
        optimization = _mapping(data.get("shape_opt"))
        if optimization:
            rows.append(("Optimization", str(optimization.get("status") or "Completed")))
            rows.append(("Valid trials", f"{optimization.get('valid_evaluations', '—')} / "
                                        f"{optimization.get('evaluations', '—')}"))
    if data.get("type") == "topopt_voxel":
        status = str(data.get("fea_analysis_status") or "").lower()
        analysis = fea_result(data)
        if data.get("fea_analysis_error") or data.get("validation_error"):
            rows.append(("FEA analysis", "Failed"))
        elif status in {"running", "cancelled", "failed"}:
            rows.append(("FEA analysis", status.title()))
        elif analysis:
            rows.append(("FEA analysis", run_status(analysis)))
        else:
            rows.append(("FEA analysis", "Not run"))
    cad = _mapping(data.get("cad_reconstruction"))
    if data.get("cad_error") or cad.get("failed"):
        rows.append(("CAD", "Conversion failed"))
    elif cad.get("paper_pipeline") and cad.get("is_solid") is False:
        rows.append(("CAD", "Surface model — solid construction incomplete"))
    elif cad.get("valid") is False:
        rows.append(("CAD", "Built — review topology" if cad.get("paper_pipeline") else "Invalid solid"))
    elif cad.get("valid") is True:
        rows.append(("CAD", "Complete"))
    cad_checks = str(cad.get("validation_status") or "").lower()
    if cad_checks in {"not_run", "reported", "unverified"}:
        rows.append(("CAD checks", {
            "not_run": "Not run", "reported": "Reported", "unverified": "Not run",
        }[cad_checks]))
    if cad.get("warnings"):
        warnings = cad["warnings"]
        count = len(warnings) if isinstance(warnings, (list, tuple)) else 1
        rows.append(("CAD notes", f"{count} to review"))
    manufacturing = _mapping(data.get("manufacturing"))
    surface = _mapping(manufacturing.get("surface_quality") or _mapping(data.get("recovered_shape")).get("surface_quality"))
    if (surface.get("is_watertight", surface.get("watertight")) is False
            or surface.get("self_intersecting_faces") or surface.get("nonmanifold_edges")):
        rows.append(("Geometry", "Invalid surface"))
    quality = _mapping(data.get("quality"))
    quality_status = str(quality.get("numerical_status") or data.get("quality_status") or quality.get("status") or "").lower()
    if quality_status in {"pass", "warning", "fail", "unverified", "not_evaluated"}:
        rows.append(("Numerical checks", {"pass": "Passed", "warning": "Review", "fail": "Failed", "unverified": "Incomplete", "not_evaluated": "Not evaluated"}[quality_status]))
    validation = _mapping(data.get("validation_summary"))
    if validation.get("error"):
        rows.append(("Validation", "Failed"))
    elif validation.get("converged") is False:
        rows.append(("FEA mesh convergence", "Not converged"))
    return rows


def crash_status_rows(data: dict[str, Any]) -> list[tuple[str, str]]:
    quality = _mapping(data.get("quality"))
    checks = {row.get("id"): row.get("status") for row in quality.get("checks", [])}
    labels = {
        "pass": "Passed", "warning": "Review", "fail": "Failed",
        "unverified": "Unverified", "not_evaluated": "Not evaluated",
    }
    completion = run_status(data)
    if checks.get("analysis_duration") == "fail" or checks.get("solver_model_check") == "fail":
        completion = "Incomplete"
    return [
        ("Solver completion", completion),
        ("Numerical quality", labels.get(quality.get("numerical_status"), "Not evaluated")),
        ("Event and filters", labels.get(quality.get("measurement_status"), "Not evaluated")),
        ("Physical validation", labels.get(quality.get("physical_validation_status"), "Unverified")),
    ]


def fea_result(data: dict[str, Any]) -> dict[str, Any]:
    """Keep the optimization solve and the independent FEA payload distinct."""
    if data.get("type") == "topopt_voxel":
        return _mapping(data.get("validation"))
    if data.get("type") in {"fea", "external_solver"}:
        return data
    return {}


def is_lattice_result(data: dict[str, Any]) -> bool:
    options = data.get("structure_options")
    mode = options.get("mode", "solid") if isinstance(options, dict) else getattr(options, "mode", "solid")
    return data.get("type") == "topopt_voxel" and bool(
        data.get("generated_lattice") or data.get("study_kind") == "lattice_infill"
        or mode != "solid"
    )


def unit_text(unit: str) -> str:
    """One spelling per unit: N·mm, not "N mm" or "N-mm"."""
    return unit.replace("N mm", "N·mm").replace("N-mm", "N·mm")


def format_number(number: float) -> str:
    """Engineering display: 1,648.4, 22.07, 0.01711; scientific only below 1e-3 or from 1e6."""
    if number == 0.0:
        return "0"
    magnitude = abs(number)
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
        return str(value)
    if not np.isfinite(number):
        return "—"
    if unit == "%":
        if 0 < abs(number) < 0.05:
            return f"{number:.3g}%"
        return f"{number:.1f}%"
    return f"{format_number(number)} {unit_text(unit)}".strip()


def lattice_material_rows(data: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Comparable material fractions at each stage of the lattice study."""
    from pylcss.cae.design_studio.topology_optimization.verification.quality_gate import volume_limit_met

    generated = bool(data.get("generated_lattice"))
    source = _mapping(data.get("topology_source")) if generated else data
    requested = source.get("target_vol_frac", data.get("target_vol_frac"))
    optimized = source.get("final_vol_frac")
    built = data.get("final_vol_frac")
    fraction = built if generated else optimized
    status = volume_limit_met(fraction, requested, allow_solver_tolerance=not generated)
    if status is True:
        check = "Passed within tolerance" if float(fraction) > float(requested) else "Passed"
    else:
        check = "Failed" if status is False else "Unavailable"
    rows = [
        ("Volume limit", metric_value(requested, "%", 100), "Maximum material fraction in the original design space."),
        ("Optimized material fraction", metric_value(optimized, "%", 100), "Material fraction of the homogenized optimization model."),
    ]
    if generated:
        rows.append(("Generated material fraction", metric_value(built, "%", 100), "Material fraction measured from the generated geometry."))
    rows.append((
        "Volume limit check",
        check,
        "The generated material fraction must meet the requested limit." if generated else
        "Solver tolerance is 1% of the requested limit, with a minimum of 0.01 percentage points.",
    ))
    return rows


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


def lattice_infill_metrics(data: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Values shared by the infill summary and detailed result views."""
    infill = _mapping(data.get("lattice_infill"))
    recovered = _mapping(data.get("recovered_shape"))
    manufacturing = _mapping(data.get("manufacturing"))
    surface = _mapping(recovered.get("surface_quality") or manufacturing.get("surface_quality"))
    sizing = _mapping(recovered.get("lattice_sizing") or manufacturing.get("lattice_sizing"))
    member = _mapping(infill.get("built_member"))
    gate = _mapping(data.get("quality_gate"))
    check_status = "Review required" if gate.get("failed_checks") else "Passed"
    if "base_failed_checks" not in gate:
        check_status = "Unavailable"
    rows = [("Geometry checks", check_status, "Mesh geometry checks for the generated lattice.")]

    def add(label, value, unit="", meaning="", scale=1.):
        if value is not None:
            rows.append((label, metric_value(value, unit, scale), meaning))

    add("Unit cell", infill.get("pattern"))
    target = infill.get("requested_relative_density")
    achieved = sizing.get("mesh_relative_density", infill.get("achieved_relative_density"))
    grading = _mapping(infill.get("grading") or sizing.get("grading"))
    if grading:
        add("Density grading", grading.get("mode"), "",
            f"Graded from {100 * float(grading.get('minimum_density', 0)):.0f}% to "
            f"{100 * float(grading.get('maximum_density', 0)):.0f}%; each region is sized locally.")
        add("Mean requested density", target, "%",
            "Mean of the requested density field over the source body.", 100)
    else:
        add("Target relative density", target, "%",
            "Target solid volume divided by source body volume, including any shell.", 100)
    add("Achieved relative density", achieved, "%",
        "Material volume of the generated mesh divided by source envelope volume.", 100)
    if achieved is not None and target is not None and abs(achieved - target) > .01:
        add("Density difference", f"{100 * (achieved - target):+.1f} percentage points")
    add("Cell size", infill.get("cell_size"), "mm")
    cell_grading = _mapping(infill.get("cell_size_grading") or sizing.get("cell_size_grading"))
    if cell_grading:
        add("Cell-size grading", cell_grading.get("mode"), "",
            f"From {float(cell_grading.get('smallest_cell_mm', 0)):.3g} to "
            f"{float(cell_grading.get('largest_cell_mm', 0)):.3g} mm, by least-squares cell coordinates.")
        add("Cell-size error (RMS)", cell_grading.get("cell_size_error_rms"), "%",
            "A cell size that varies across a cell axis cannot be met exactly. RMS over the part's box of "
            "the relative difference between the built and the requested cell shape; "
            f"95th percentile {100 * float(cell_grading.get('cell_size_error_p95', 0)):.1f}%.", 100)
    if infill.get("pitch_coarsened"):
        add("Requested cell size", infill.get("requested_cell_size"), "mm")
    add("Solid material volume", recovered.get("volume", infill.get("solid_volume")), "mm³",
        "Volume enclosed by the mesh, with cavities subtracted.")
    if manufacturing.get("mass"):
        add("Estimated mass", manufacturing["mass"], "kg", scale=1000.)
    if member:
        add(member.get("label", "Member size"), member.get("value"), "mm",
            member.get("description", "Dimension of the fitted periodic cell away from clipped ends."))
    stochastic = _mapping(infill.get("stochastic_cell") or sizing.get("stochastic_cell"))
    if stochastic.get("voronoi_cells"):
        add("Voronoi cells", stochastic.get("voronoi_cells"), "",
            f"Seed {stochastic.get('voronoi_random_seed', '')}, after centroidal relaxation.")
        add("Mean Voronoi cell size", stochastic.get("voronoi_mean_cell_size_mm"), "mm",
            "Cube root of the mean cell volume.")
        add("Voronoi strut diameter", stochastic.get("voronoi_strut_diameter_mm"), "mm",
            "Mean strut diameter, calibrated on this foam and its density fit.")
    if stochastic.get("mesh_lattice_struts"):
        add("Lattice mesh", stochastic.get("mesh_lattice_source"))
        add("Mesh lattice struts", stochastic.get("mesh_lattice_struts"), "",
            f"{stochastic.get('mesh_lattice_nodes', 0):,} nodes.")
        add("Mean strut length", stochastic.get("mesh_lattice_mean_strut_length_mm"), "mm")
        add("Mesh lattice strut diameter", stochastic.get("mesh_lattice_strut_diameter_mm"), "mm",
            "Mean strut diameter, calibrated on this network and its density fit.")
    remesh = _mapping(infill.get("surface_remesh"))
    if remesh:
        if remesh.get("applied"):
            add("Surface remesh", f"{int(remesh.get('source_faces', 0)):,} → {int(remesh.get('faces', 0)):,} triangles", "",
                f"Triangles with an angle under 15°: {100 * float(remesh.get('source_sliver_share', 0)):.1f} % → "
                f"{100 * float(remesh.get('sliver_share', 0)):.2f} %; volume {100 * float(remesh.get('volume_change', 0)):+.3f} %.")
        else:
            add("Surface remesh", "Not applied", "", str(remesh.get("reason") or ""))
    stiffness = _mapping(infill.get("effective_stiffness"))
    if stiffness.get("unavailable"):
        add("Effective stiffness", "Not available", "", str(stiffness["unavailable"]))
    elif stiffness:
        basis = (f"Fraction of the solid's Young's modulus; {stiffness.get('cell', 'cell')}, "
                 f"{'x'.join(str(n) for n in stiffness.get('voxels', []))} voxels, solid Poisson ratio "
                 f"{stiffness.get('solid_poisson', 0.3):g}, lattice axes.")
        if stiffness.get("stochastic_sample"):
            basis += (" One periodic sample of a random structure: differences between directions"
                      " beyond the cone angles are sampling scatter.")
        if stiffness.get("note"):
            basis += " " + str(stiffness["note"])
        add("Effective E₁ / E₂ / E₃",
            " / ".join(f"{float(stiffness.get(k, 0.0)):.4f}" for k in ("ex_relative", "ey_relative", "ez_relative"))
            + " × Eₛ", "", basis)
        add("Effective G₁₂ / G₂₃ / G₃₁",
            " / ".join(f"{float(stiffness.get(k, 0.0)):.4f}" for k in ("gxy_relative", "gyz_relative", "gzx_relative"))
            + " × Eₛ", "", basis)
        add("Isotropic (Hill) modulus", f"{float(stiffness.get('young_isotropic_relative', 0.0)):.4f} × Eₛ", "",
            f"Universal anisotropy index {float(stiffness.get('universal_anisotropy', 0.0)):.2f} (0 = isotropic).")
    if infill.get("skin_thickness"):
        add("Outer shell thickness", infill["skin_thickness"], "mm")
    add("Connected bodies", surface.get("positive_outer_shell_count", infill.get("connected_bodies")))
    add("Enclosed cavities", surface.get("negative_cavity_shell_count", infill.get("enclosed_cavities")))
    if infill.get("watertight", surface.get("is_watertight")) is not None:
        add("Watertight mesh", "Yes" if infill.get("watertight", surface.get("is_watertight")) else "No")
    diag = _mapping(infill.get("diagnostics") or recovered.get("lattice_diagnostics"))
    if diag:
        add("Surface area", diag.get("surface_area_mm2"), "mm²", "Total wetted/external surface area of the lattice.")
        add("Specific surface area", diag.get("specific_surface_area_inv_mm"), "mm²/mm³", "Surface area divided by envelope volume.")
        add("Porosity", diag.get("porosity"), "%", "Void volume fraction (1 - relative density).", 100)
        if diag.get("hydraulic_diameter_mm"):
            add("Hydraulic diameter", diag.get("hydraulic_diameter_mm"), "mm", "4 × void volume / surface area.")
        if diag.get("overhang_fraction") is not None:
            add("Unsupported overhang", diag.get("overhang_fraction"), "%",
                f"Downward-facing area steeper than {diag.get('overhang_limit_deg', 45):.0f}° from horizontal.", 100)
        if diag.get("min_wall_thickness_mm") is not None:
            add("Min wall thickness (2nd pct)", diag.get("min_wall_thickness_mm"), "mm",
                "Volumetric 3-D medial-axis wall thickness measurement.")
        if diag.get("min_pore_diameter_mm") is not None:
            add("Min pore diameter (2nd pct)", diag.get("min_pore_diameter_mm"), "mm",
                "Volumetric 3-D medial-axis open pore size measurement.")
        if diag.get("powder_drainable") is not None:
            add("Powder drainable", "Yes" if diag.get("powder_drainable") else f"No ({diag.get('trapped_void_count', 0)} trapped pockets)",
                "", "6-neighbour void escape check to the exterior boundary.")
    dual = _mapping(infill.get("dual_channels") or recovered.get("dual_channel_report"))
    if dual:
        add("Dual TPMS channels", "Separated (zero leak)" if dual.get("channels_separated") else f"Leakage ({dual.get('leakage_contact_voxels', 0)} voxels)",
            "", "Sheet TPMS fluid domain separation check for heat-exchanger suitability.")
    return rows


def result_metric_sections(data: dict[str, Any]) -> list[tuple[str, list[tuple[str, str, str]]]]:
    """Outcome metrics with units and provenance for overview, tables and copy."""
    sections = []

    def add(rows, label, value, unit="", meaning="", scale=1.0):
        if value is not None:
            rows.append((label, metric_value(value, unit, scale), meaning))

    topology = data.get("type") == "topopt_voxel"
    if topology and data.get("study_kind") == "lattice_infill":
        return [("Lattice geometry", lattice_infill_metrics(data))]
    lattice = is_lattice_result(data)
    lattice_solve = bool(data.get("lattice_optimization") or data.get("generated_lattice"))
    source = _mapping(data.get("topology_source")) or data
    optimization = topology and bool(source.get("lattice_optimization") or not data.get("generated_lattice"))
    if topology:
        material = []
        manufacturing = _mapping(data.get("manufacturing"))
        fraction = data.get("final_vol_frac")
        if lattice_solve:
            material.extend(lattice_material_rows(data))
        else:
            add(material, "Material retained", fraction, "%", "Fraction of the original design domain occupied by material.", 100)
            add(material, "Material removed", 1 - float(fraction) if fraction is not None else None, "%", "Compared with a fully solid design domain.", 100)
            add(material, "Volume limit", data.get("target_vol_frac"), "%", "Maximum density-equivalent material fraction in the source design space.", 100)
        volume = manufacturing.get("volume") if lattice else None
        mass = manufacturing.get("mass") if lattice else None
        add(material, "Lattice volume" if lattice else "Simulated material volume", volume if volume is not None else data.get("volume"), "mm³", "Built lattice geometry." if lattice else "Density-equivalent volume used by the optimization.")
        add(material, "Lattice mass" if lattice else "Simulated material mass", mass if mass is not None else data.get("mass"), "kg", "Built lattice geometry." if lattice else "Density-equivalent mass used by the optimization.", 1000)
        if material:
            sections.append(("Material use", material))
        if optimization and not lattice and not lattice_solve:
            rows = []
            add(rows, "Recovered geometry volume", data.get("recovered_design_volume"), "mm³", "Volume of the recovered design surface, excluding assembly hardware.")
            add(rows, "Recovered geometry mass", data.get("recovered_design_mass"), "kg", scale=1000)
            add(rows, "Volume change after recovery", data.get("recovery_volume_delta_pct"), "%", "Difference from the simulated density-equivalent volume.")
            if rows:
                sections.append(("Recovered geometry", rows))

    if optimization:
        rows = []
        cases = [c for c in source.get("structural_cases") or [] if isinstance(c, dict)]
        displacements = [c["maximum_displacement"] for c in cases if c.get("maximum_displacement") is not None]
        add(rows, "Optimized peak displacement" if lattice_solve else "Peak displacement", max(displacements) if displacements else source.get("peak_displacement"), "mm", "Peak response of the optimized density model across structural cases.")
        add(rows, "Optimized compliance" if lattice_solve else "Structural compliance", source.get("compliance"), "N·mm", "F·u, the applied loads times their displacements. Lower compliance means greater stiffness under the same loads.")
        add(rows, "Aggregated stress", source.get("stress_pnorm"), "MPa", "Optimization stress constraint measure.")
        add(rows, "Allowable aggregated stress", _mapping(source.get("stress_aggregation")).get("allowable_stress"), "MPa", "Limit applied to the optimizer's stress measure.")
        add(rows, "Objective improvement", source.get("objective_reduction_pct"), "%", "Reduction within the final continuation stage; negative means an increase.")
        add(rows, "Iterations", source.get("iterations"), meaning="Number of optimization iterations completed.")
        if source.get("converged") is not None:
            rows.append(("Optimization convergence", "Converged" if source["converged"] else "Not converged", "Whether the optimizer met its stopping criteria."))
        if rows:
            sections.append(("Optimization performance", rows))

    if lattice:
        manufacturing = _mapping(data.get("manufacturing"))
        recovered = _mapping(data.get("recovered_shape"))
        infill = _mapping(data.get("lattice_infill"))
        generated = _mapping(data.get("generated_lattice"))
        sizing = _mapping(generated.get("lattice_sizing") or manufacturing.get("lattice_sizing") or recovered.get("lattice_sizing"))
        connectivity = _mapping(manufacturing.get("lattice_connectivity") or recovered.get("lattice_connectivity"))
        rows = []
        add(rows, "Cell pattern", infill.get("pattern") or generated.get("cell_family") or manufacturing.get("structure"))
        add(rows, "Cell size", infill.get("cell_size") or generated.get("cell_size_mm") or manufacturing.get("cell_size_physical"), "mm", "Cell pitch used in the delivered lattice.")
        add(rows, "Member thickness", infill.get("member_thickness_model_units") or sizing.get("member_thickness_model_units") or manufacturing.get("member_thickness_physical"), "mm", "Thickness of the built struts or walls.")
        add(rows, "Skin thickness", infill.get("skin_thickness", manufacturing.get("skin_thickness_physical")), "mm")
        add(rows, "Target relative density", sizing.get("target_relative_density", infill.get("requested_relative_density")), "%", "Requested material fraction inside the lattice envelope.", 100)
        add(rows, "Built relative density", sizing.get("achieved_relative_density", infill.get("achieved_relative_density")), "%", "Material fraction inside the lattice envelope; distinct from the whole design domain.", 100)
        add(rows, "Envelope filled", connectivity.get("envelope_reach", infill.get("envelope_reach")), "%", "How much of the intended envelope the lattice reaches.", 100)
        surface = _mapping(manufacturing.get("surface_quality") or recovered.get("surface_quality"))
        add(rows, "Connected bodies", surface.get("positive_outer_shell_count", surface.get(
            "connected_components", manufacturing.get("meaningful_component_count"))),
            meaning="Separate connected bodies in the delivered geometry.")
        if rows:
            sections.append(("Lattice geometry", rows))

    analysis = fea_result(data)
    if analysis:
        rows = []
        if topology:
            add(rows, "Displayed load case", analysis.get("load_case"), meaning="The stress contour comes from the case with the highest peak stress.")
        add(rows, "Peak von Mises stress", _peak(analysis, "stress", "peak_stress_nodal", "max_stress_gauss"), "MPa", "Peak nodal stress from the FEA solve.")
        add(rows, "Peak displacement", _peak(analysis, "displacement", "peak_displacement", vector=True), "mm", "Maximum displacement magnitude from the FEA solve.")
        add(rows, "Peak equivalent plastic strain", analysis.get("peak_plastic_strain"), meaning="Maximum nodal equivalent plastic strain (PEEQ) from a plastic solve.")
        add(rows, "Peak stress error estimate", analysis.get("peak_stress_error_pct"), "%", "CalculiX's estimate of the stress discretisation error (ERR); where it is high, refine the mesh. See the Stress Error Estimate field.")
        add(rows, "Minimum temperature", analysis.get("min_temperature"), "°C", "Minimum nodal temperature from thermal or thermo-mechanical solve.")
        add(rows, "Maximum temperature", analysis.get("max_temperature"), "°C", "Maximum nodal temperature from thermal or thermo-mechanical solve.")
        add(rows, "Peak heat flux", analysis.get("peak_heat_flux"), "mW/mm²", "Maximum nodal heat flux magnitude.")
        add(rows, "Peak contact shear", _peak(analysis, "contact_shear_mpa"), "MPa", "Maximum tangential contact shear stress.")
        add(rows, "Peak contact slip", _peak(analysis, "contact_slip_mm"), "mm", "Maximum tangential contact slip distance.")
        add(rows, "Peak composite failure index", _peak(analysis, "composite_failure_index"), meaning="Maximum composite ply failure index (> 1 indicates ply failure).")
        add(rows, "Peak wear depth", _peak(analysis, "wear_depth", "max_wear_depth"), "mm", "Maximum cumulative Archard slip wear depth.")
        if analysis.get("buckling_factors"):
            bf1 = analysis["buckling_factors"][0].get("factor")
            add(rows, "Critical buckling factor (Mode 1)", bf1, meaning="Load multiplier at which linear elastic buckling occurs (< 1 indicates buckling under applied load).")
        if analysis.get("complex_eigenvalues"):
            ce1 = analysis["complex_eigenvalues"][0]
            add(rows, "Complex mode 1 frequency", ce1.get("freq_hz_real"), "Hz", "Real part of the first complex eigenfrequency (with Coriolis / damping).")
        basis = str(analysis.get("safety_factor_basis") or "Von Mises (Ductile)")
        if basis.startswith("Maximum Principal"):
            add(rows, "Minimum safety factor", analysis.get("min_safety_factor"),
                meaning="Tensile strength divided by the largest principal stress; below 1 the brittle material fractures.")
        elif basis.startswith("Mohr"):
            add(rows, "Minimum safety factor", analysis.get("min_safety_factor"),
                meaning="Mohr-Coulomb: tension against the tensile strength plus compression against the compressive strength; below 1 the brittle material fractures.")
        else:
            add(rows, "Minimum yield safety factor", analysis.get("minimum_yield_safety_factor", analysis.get("min_safety_factor")), meaning="Yield strength divided by peak stress; values below 1 exceed yield.")
        if analysis.get("equilibrium_error_pct") is not None:
            add(rows, "Force equilibrium error", analysis.get("equilibrium_error_pct"), "%", "Net resultant imbalance relative to applied/reaction force magnitude.")
        add(rows, "Moment residual", analysis.get("moment_residual_nmm"), "N·mm",
            "Magnitude of the moment imbalance about the global origin.")
        add(rows, "Moment equilibrium error", analysis.get("moment_equilibrium_error_pct"), "%",
            "Residual relative to the sum of applied nodal moment magnitudes about the global origin.")
        add(rows, "Structural compliance", analysis.get("compliance"), "N·mm",
            "F·u, the applied loads times their displacements; twice the strain energy in a linear solve.")
        add(rows, "Strain energy", analysis.get("strain_energy"), "N·mm",
            "Elastic energy stored in the deformed parts.")
        if not topology:
            add(rows, "Volume", analysis.get("volume"), "mm³")
            add(rows, "Mass", analysis.get("mass"), "kg", scale=1000)
        else:
            target = analysis.get("analysis_target") or ("CAD solid" if analysis.get("source") == "topopt_cad_fea" else "Voxel-derived geometry")
            rows.insert(0, ("Analyzed geometry", str(target), "Geometry re-meshed for this independent analysis."))
        study = _mapping(analysis.get("convergence_study"))
        if study:
            convergence = study.get("converged")
            rows.append(("Mesh convergence", "Not assessed" if convergence is None else "Converged" if convergence else "Not converged", "Convergence of FEA compliance across mesh refinements."))
            add(rows, "Compliance change on refinement", study.get("compliance_rel_change"), "%", "Difference between the two finest FEA meshes.", 100)
        if rows:
            sections.append(("FEA analysis" if topology else "Structural results", rows))
        reactions = [r for r in analysis.get("support_reactions") or [] if isinstance(r, dict)]
        if reactions and not topology:
            rows = []
            for reaction in reactions:
                components = ", ".join(
                    f"F{axis} {format_number(float(reaction.get(f'f{axis.lower()}', 0.0)))}" for axis in "XYZ"
                )
                moment = reaction.get("resultant_moment_centroid_nmm")
                meaning = f"{components} N"
                if moment is not None:
                    meaning += (
                        f"; moment about the support centroid "
                        f"{format_number(float(moment))} N·mm"
                    )
                if reaction.get("shared_dofs"):
                    meaning += ". Shares nodes with another support, so the split between them is not unique."
                rows.append((str(reaction.get("name") or "Support"),
                             f"{format_number(float(reaction.get('resultant_n', 0.0)))} N", meaning))
            sections.append(("Support reactions", rows))
        sec_forces = analysis.get("section_forces") or {}
        if isinstance(sec_forces, dict) and sec_forces and not topology:
            sf_rows = []
            for sname, entries in sec_forces.items():
                if not entries:
                    continue
                last = entries[-1]
                f = last.get("force") or [0.0, 0.0, 0.0]
                fmag = float(last.get("force_magnitude", np.linalg.norm(f)))
                detail = f"Fx {format_number(f[0])}, Fy {format_number(f[1])}, Fz {format_number(f[2])} N"
                if last.get("moment_magnitude") is not None:
                    detail += f"; M {format_number(float(last['moment_magnitude']))} N·mm"
                sf_rows.append((str(sname), f"{format_number(fmag)} N", detail))
            if sf_rows:
                sections.append(("Section forces (*SECTION PRINT)", sf_rows))

    return sections


def result_notices(data: dict[str, Any]) -> list[str]:
    notices = []
    if data.get("type") == "topopt_voxel":
        if is_lattice_result(data) and not fea_result(data):
            notices.append("Lattice geometry is available. Stress, displacement and stiffness require a separate FEA of the generated lattice.")
        elif data.get("lattice_optimization") and not data.get("generated_lattice"):
            notices.append("These responses use homogenized lattice properties. Generate the lattice to verify the resolved geometry with FEA.")
        elif not fea_result(data):
            notices.append("Optimization responses describe the density model. Use Analyse FEA in Setup to check the recovered CAD solid.")
        error = data.get("fea_analysis_error") or data.get("validation_error")
        if error:
            notices.append(f"FEA analysis: {error}")
    singularity = support_peak_notice(data)
    if singularity:
        notices.append(singularity)
    for warning in data.get("warnings") or []:
        if isinstance(warning, str) and warning and warning not in notices:
            notices.append(warning)
    return notices


def support_peak_notice(data: dict[str, Any]) -> str | None:
    """Warn when the peak stress sits on a support, where it may be a singularity."""
    if data.get("type") not in {"fea", "external_solver"} or data.get("is_envelope"):
        return None
    stress = data.get("stress")
    supported = data.get("reaction_node_ids")
    if stress is None or supported is None:
        return None
    try:
        import numpy as np

        values = np.asarray(stress, dtype=float).reshape(-1)
        nodes = np.asarray(supported, dtype=int).reshape(-1)
        if not values.size or not nodes.size or not np.isfinite(values).any():
            return None
        peak = int(np.nanargmax(values))
    except (TypeError, ValueError):
        return None
    if peak not in set(nodes.tolist()):
        # Nodal stresses at a clamped edge are extrapolated; the peak often
        # shows on the first node off the support. Within about one element
        # of a support it is the same singularity.
        mesh = data.get("mesh")
        volumes = data.get("element_volumes")
        if mesh is None or volumes is None or not np.size(volumes):
            return None
        coords = np.asarray(mesh.p, dtype=float).T
        nodes = nodes[(nodes >= 0) & (nodes < coords.shape[0])]
        if not nodes.size:
            return None
        # Edge length of a regular tetrahedron of the median element volume.
        size = float((6.0 * np.sqrt(2.0) * float(np.median(volumes))) ** (1.0 / 3.0))
        distance = float(np.min(np.linalg.norm(coords[nodes] - coords[peak], axis=1)))
        if distance > 1.5 * size:
            return None
    return (
        "The peak von Mises stress is at a support. A rigid support makes the stress at its "
        "edges grow as the mesh is refined, so this peak is not a strength value: judge the "
        "stress a short distance away, or refine the mesh there and see whether it converges."
    )


def crash_check_percent(data: dict[str, Any], check_id: str, fallback_key: str | None = None) -> float | None:
    checks = _mapping(data.get("quality")).get("checks") or []
    for check in checks:
        if isinstance(check, dict) and check.get("id") == check_id and check.get("value") is not None:
            # A check that cannot apply carries its reason as text.
            if isinstance(check["value"], str):
                return None
            return float(check["value"])
    value = data.get(fallback_key) if fallback_key else None
    return float(value) * 100.0 if value is not None else None
