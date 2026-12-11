# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Portable JSON/HDF5 payloads of solved FEA, crash and topology results."""

from __future__ import annotations

import json

from datetime import datetime

import numpy as np

__all__ = ["simulation_export_payload", "topopt_export_payload", "validate_exportable_result"]


def validate_exportable_result(result: dict) -> None:
    """Fast O(1) check before opening a file dialog or starting export work."""
    if not isinstance(result, dict):
        raise ValueError("The study has no exportable result.")
    if result.get("type") == "topopt_voxel":
        raw_density = result.get("density")
        density = np.asarray(raw_density) if raw_density is not None else np.empty(0)
        if density.ndim != 3 or density.size == 0:
            raise ValueError("The topology result has no 3-D density field to export.")
        return
    mesh = result.get("mesh")
    if mesh is None:
        raise ValueError("The result has no exportable simulation mesh.")
    if not hasattr(mesh, "p") or not hasattr(mesh, "t"):
        raise ValueError(
            "Only scikit-fem style simulation meshes are supported for export."
        )


def topopt_export_payload(study_name: str, result: dict, *, include_json: bool = True):
    """Create portable JSON/HDF5 data for a structured voxel result."""

    density = np.asarray(result.get("density"), dtype=float)
    if density.ndim != 3 or density.size == 0:
        raise ValueError("The topology result has no 3-D density field to export.")

    node_name = study_name or "topology_optimization"
    metadata = {
        "study_name": str(node_name),
            "simulation_type": "topopt_voxel",
        "visualization_mode": str(result.get("visualization_mode", "")),
        "exported_at": datetime.now().isoformat(),
        "cell_type": "voxel",
        "cell_count": int(density.size),
        "grid_shape": [int(v) for v in density.shape],
    }

    summary = {}
    for key in (
        "target_vol_frac",
        "final_vol_frac",
        "bounding_vol_frac",
        "compliance",
        "stress_pnorm",
        "volume",
        "mass",
        "total_volume",
        "density_equivalent_volume",
        "density_equivalent_mass",
        "recovered_design_volume",
        "recovered_design_mass",
        "recovered_assembly_volume",
        "recovered_assembly_mass",
        "assembly_hardware_volume",
        "recovery_volume_delta_pct",
        "iterations",
        "max_iterations",
        "density_cutoff",
    ):
        value = result.get(key)
        if isinstance(value, (int, float, np.integer, np.floating)):
            summary[key] = float(value)
    summary["converged"] = bool(result.get("converged"))
    summary["message"] = str(result.get("message") or "")
    summary["design_goal"] = str(result.get("design_goal") or "")

    fields = {"density": density.tolist()} if include_json else {}
    hdf5_datasets = {"voxel/density": density}
    for key in ("design_density", "design_domain"):
        value = result.get(key)
        if value is None:
            continue
        arr = np.asarray(value)
        if arr.shape == density.shape:
            if include_json:
                fields[key] = arr.tolist()
            hdf5_datasets[f"voxel/{key}"] = arr

    history = {}
    for key in (
        "compliance_history",
        "change_history",
        "stress_history",
        "objective_history",
    ):
        value = result.get(key)
        if value is None:
            continue
        arr = np.asarray(value, dtype=float)
        if include_json:
            history[key] = arr.tolist()
        hdf5_datasets[f"history/{key}"] = arr

    json_payload = {
        "metadata": metadata,
        "summary": summary,
    }
    shape_opt = result.get("shape_opt")
    if isinstance(shape_opt, dict):
        json_payload["shape_opt"] = {
            k: v
            for k, v in shape_opt.items()
            if k != "morphed_component_meshes"
        }
    if include_json:
        json_payload["bounds"] = result.get("bounds")
        json_payload["voxel_fields"] = fields
        json_payload["history"] = history
    recovered = result.get("recovered_shape")
    if (
        isinstance(recovered, dict)
        and recovered.get("vertices") is not None
        and recovered.get("faces") is not None
    ):
        vertices = np.asarray(recovered["vertices"], dtype=float)
        faces = np.asarray(recovered["faces"], dtype=int)
        if include_json:
            json_payload["recovered_shape"] = {
                "vertices": vertices.tolist(),
                "faces": faces.tolist(),
            }
        hdf5_datasets["recovered_shape/vertices"] = vertices
        hdf5_datasets["recovered_shape/faces"] = faces
    return json_payload, hdf5_datasets, metadata

def simulation_export_payload(study_name: str, result: dict, *, include_json: bool = True):
    """Create portable JSON/HDF5 payloads from a cached simulation result."""

    if not isinstance(result, dict):
        raise ValueError("The study has no exportable result.")
    if result.get("type") == "topopt_voxel":
        return topopt_export_payload(study_name, result, include_json=include_json)
    if result.get("mesh") is None:
        raise ValueError("The result has no exportable simulation mesh.")

    mesh = result["mesh"]
    if not hasattr(mesh, "p") or not hasattr(mesh, "t"):
        raise ValueError(
            "Only scikit-fem style simulation meshes are supported for export."
        )

    points = np.asarray(mesh.p.T, dtype=float)
    if points.ndim != 2:
        raise ValueError("Invalid mesh point array.")
    if points.shape[1] == 2:
        points = np.column_stack([points, np.zeros(len(points))])

    from pylcss.cae.solver_backends.mesh import tet10_connectivity

    quadratic_connectivity = tet10_connectivity(mesh)
    connectivity = (
        quadratic_connectivity if quadratic_connectivity is not None else mesh.t
    )
    cells = np.asarray(connectivity.T, dtype=int)
    if cells.ndim != 2:
        raise ValueError("Invalid mesh connectivity array.")

    n_points = points.shape[0]
    n_cells = cells.shape[0]
    nodes_per_cell = cells.shape[1]
    cell_type_map = {
        2: "line",
        3: "triangle",
        4: "tetra",
        8: "hexahedron",
        10: "tetra10",
    }
    cell_type = cell_type_map.get(nodes_per_cell, f"{nodes_per_cell}-node")
    cell_blocks = getattr(mesh, "cell_blocks", None) if result.get("structural_elements") else None
    if cell_blocks:
        if len(cell_blocks) == 1:
            cell_type, cells = cell_blocks[0]
            cell_blocks = None
        else:
            cell_type = "mixed"

    def _as_numeric_array(value):
        if value is None:
            return None
        arr = np.asarray(value)
        if arr.size == 0 or arr.dtype == object:
            return None
        return arr

    def as_json_list(values):
        array = np.asarray(values)
        if array.dtype.kind == "f":
            finite = np.isfinite(array)
            if not finite.all():
                return np.where(finite, array, None).tolist()
        return array.tolist()

    point_data = {}
    cell_data = {}
    history = {}
    recovered_shape = None

    displacement = _as_numeric_array(result.get("displacement"))
    displacement_vec = None
    if (
        displacement is not None
        and displacement.ndim == 1
        and displacement.size == 3 * n_points
    ):
        displacement_vec = displacement.reshape(n_points, 3)
    elif (
        displacement is not None
        and displacement.ndim == 2
        and displacement.shape[0] == n_points
    ):
        if displacement.shape[1] == 2:
            displacement_vec = np.column_stack([displacement, np.zeros(n_points)])
        elif displacement.shape[1] >= 3:
            displacement_vec = displacement[:, :3]

    if displacement_vec is not None:
        field = "mode_shape" if result.get("type") == "modal" else "displacement"
        point_data[field] = displacement_vec
        point_data[f"{field}_magnitude"] = np.linalg.norm(
            displacement_vec, axis=1
        )

    for key in ("controlling_case_index", "displacement_controlling_case_index"):
        indices = _as_numeric_array(result.get(key))
        if indices is not None and indices.shape == (n_points,):
            point_data[key] = indices

    stress = _as_numeric_array(result.get("stress"))
    if stress is not None:
        if stress.ndim == 1 and stress.size == n_points:
            point_data["stress"] = stress
        elif stress.ndim == 1 and stress.size == n_cells:
            cell_data["stress"] = stress
    for key in ("stress_tensor", "strain_tensor", "nodal_force", "equiv_strain",
                "stress_error_pct", "safety_factor", "ener_nodal", "contact_pressure_mpa", "contact_opening_mm"):
        values = _as_numeric_array(result.get(key))
        if values is not None and values.ndim > 0 and values.shape[0] == n_points:
            point_data[key] = values

    density = _as_numeric_array(result.get("density"))
    if density is not None:
        if density.ndim == 1 and density.size == n_cells:
            cell_data["density"] = density
        elif density.ndim == 1 and density.size == n_points:
            point_data["density"] = density

    design_density = _as_numeric_array(result.get("design_density"))
    if (
        design_density is not None
        and design_density.ndim == 1
        and design_density.size == n_cells
    ):
        cell_data["design_density"] = design_density

    element_stress = _as_numeric_array(result.get("element_stress"))
    if (
        element_stress is not None
        and element_stress.ndim == 1
        and element_stress.size == n_cells
    ):
        cell_data["element_stress"] = element_stress

    plastic_strain = _as_numeric_array(result.get("plastic_strain"))
    if plastic_strain is not None and plastic_strain.ndim == 1:
        if plastic_strain.size == n_points:
            point_data["plastic_strain"] = plastic_strain
        elif plastic_strain.size == n_cells:
            cell_data["plastic_strain"] = plastic_strain

    shape_change = _as_numeric_array(result.get("shape_change_mm"))
    if shape_change is not None and shape_change.ndim == 1 and shape_change.size == n_points:
        point_data["shape_change_mm"] = shape_change

    failed_elements = _as_numeric_array(result.get("failed_elements"))
    if (
        failed_elements is not None
        and failed_elements.ndim == 1
        and failed_elements.size == n_cells
    ):
        cell_data["failed_elements"] = failed_elements.astype(np.int8)

    for key in (
        "time",
        "energy_kinetic",
        "energy_strain",
        "energy_plastic",
        "energy_balance",
    ):
        arr = _as_numeric_array(result.get(key))
        if arr is not None:
            history[key] = arr

    histories = result.get("histories")
    if isinstance(histories, dict):
        raw_hist = histories.get("raw")
        proc_hist = histories.get("processed")
        if isinstance(raw_hist, dict):
            for ch_name, ch_val in raw_hist.items():
                arr = _as_numeric_array(ch_val)
                if arr is not None and arr.size:
                    history[f"raw/{ch_name}"] = arr
        if isinstance(proc_hist, dict):
            for ch_name, ch_val in proc_hist.items():
                arr = _as_numeric_array(ch_val)
                if arr is not None and arr.size:
                    history[f"processed/{ch_name}"] = arr
            # Expose canonical top-level channels for spreadsheet/HDF5 users.
            for top_key in (
                "time_ms",
                "crush_displacement_mm",
                "rigid_wall_force_kN",
                "acceleration_g",
                "rigid_wall_velocity_m_s",
                "moving_body_velocity_m_s",
                "kinetic_energy_kj",
                "internal_energy_kj",
                "total_energy_kj",
                "hourglass_energy_kj",
                "contact_energy_kj",
                "timestep_ms",
                "mass_kg",
                "added_mass_kg",
                "added_mass_pct",
                "plastic_work_kj",
            ):
                arr = _as_numeric_array(proc_hist.get(top_key))
                if arr is not None and arr.size:
                    history.setdefault(top_key, arr)
    elif isinstance(result.get("time_history"), dict):
        for ch_name, ch_val in result["time_history"].items():
            arr = _as_numeric_array(ch_val)
            if arr is not None and arr.size:
                history.setdefault(str(ch_name), arr)

    topopt_shape = result.get("recovered_shape")
    if isinstance(topopt_shape, dict):
        vertices = _as_numeric_array(topopt_shape.get("vertices"))
        faces = _as_numeric_array(topopt_shape.get("faces"))
        if vertices is not None and faces is not None:
            recovered_shape = {
                "vertices": vertices,
                "faces": faces,
            }

    node_name = study_name or "simulation_results"

    metadata = {
        "study_name": str(node_name),
            "simulation_type": str(result.get("type", "unknown")),
        "visualization_mode": str(result.get("visualization_mode", "")),
        "exported_at": datetime.now().isoformat(),
        "cell_type": cell_type,
        "point_count": int(n_points),
        "cell_count": int(n_cells),
    }
    for key in ("load_case", "stress_location", "structural_elements", "peak_stress_case", "peak_displacement_case"):
        if result.get(key) is not None:
            metadata[key] = str(result[key])
    if result.get("is_envelope"):
        metadata["envelope_cases"] = list(result["envelope_cases"])
    if result.get("type") == "modal":
        metadata["mode_shape_amplitude"] = "relative"
    if result.get("type") in {"fea", "external_solver", "modal"}:
        metadata.update(
            length_unit="mm", force_unit="N", stress_unit="MPa", strain_unit="1",
            mass_unit="tonne", energy_unit="N·mm", frequency_unit="Hz",
            displacement_unit="relative" if result.get("type") == "modal" else "mm",
            stress_tensor_components="XX, YY, ZZ, XY, YZ, ZX",
            strain_tensor_components="XX, YY, ZZ, XY, YZ, ZX",
            nodal_energy_density_unit="N·mm/mm³",
        )

    summary = {}
    for key in (
        "peak_displacement",
        "peak_stress_nodal",
        "peak_plastic_strain",
        "min_safety_factor",
        "minimum_yield_safety_factor",
        "equilibrium_error_pct",
        "moment_residual_nmm",
        "moment_equilibrium_error_pct",
        "strain_energy",
        "compliance",
        "volume",
        "mass",
        "peak_stress",
        "absorbed_energy",
        "absorbed_energy_kj",
        "peak_force",
        "mean_force",
        "crush_force_efficiency",
        "specific_energy_absorption",
        "structural_mass_kg",
        "crush_distance",
        "peak_acceleration_g",
        "delta_v",
        "peak_thinning_percent",
        "min_shell_thickness_mm",
        "n_failed",
        "spot_weld_count",
        "failed_spot_welds",
        "energy_balance_max_error",
        "mass_balance_max_error",
        "max_stress_gauss",
        "deformation_scale",
        "density_cutoff",
    ):
        value = result.get(key)
        if isinstance(value, (int, float)):
            label = "peak_mode_shape_amplitude" if key == "peak_displacement" and result.get("type") == "modal" else key
            summary[label] = float(value)

    crash_metrics = result.get("crash_metrics")
    if isinstance(crash_metrics, dict):
        for m_key, m_val in crash_metrics.items():
            if isinstance(m_val, (int, float)):
                summary[str(m_key)] = float(m_val)
    crash_quality = result.get("quality")
    if isinstance(crash_quality, dict):
        if crash_quality.get("status"):
            metadata["quality_status"] = str(crash_quality["status"])
        if crash_quality.get("numerical_status"):
            metadata["numerical_quality_status"] = str(crash_quality["numerical_status"])
        if crash_quality.get("physical_validation_status"):
            metadata["physical_validation_status"] = str(crash_quality["physical_validation_status"])

    json_payload = {
        "metadata": metadata,
        "summary": summary,
    }
    shape_opt = result.get("shape_opt")
    if isinstance(shape_opt, dict):
        json_payload["shape_opt"] = {
            k: v
            for k, v in shape_opt.items()
            if k != "morphed_component_meshes"
        }
    diagnostics = result.get("tie_diagnostics")
    if isinstance(diagnostics, dict):
        json_payload["tie_diagnostics"] = diagnostics
    if "scoped_responses" in result:
        json_payload["scoped_responses"] = result["scoped_responses"]
    for key in ("mesh_comparison", "mesh_convergence", "cad_verification"):
        if isinstance(result.get(key), dict):
            json_payload[key] = result[key]
    if include_json:
        json_payload["mesh"] = {
            "points": points.tolist(),
            "cell_type": cell_type,
        }
        if cell_blocks:
            json_payload["mesh"]["cell_blocks"] = [
                {"cell_type": name, "cells": block.tolist()} for name, block in cell_blocks
            ]
        else:
            json_payload["mesh"]["cells"] = cells.tolist()
        json_payload["point_data"] = {
            name: as_json_list(values) for name, values in point_data.items()
        }
        json_payload["cell_data"] = {
            name: as_json_list(values) for name, values in cell_data.items()
        }
        json_payload["history"] = {
            name: as_json_list(values) for name, values in history.items()
        }
        if recovered_shape is not None:
            json_payload["recovered_shape"] = {
                "vertices": recovered_shape["vertices"].tolist(),
                "faces": recovered_shape["faces"].tolist(),
            }

    hdf5_datasets = {"mesh/points": points}
    if cell_blocks:
        for index, (name, block) in enumerate(cell_blocks):
            hdf5_datasets[f"mesh/cell_blocks/{index}/{name}"] = block
    else:
        hdf5_datasets["mesh/cells"] = cells
    for name, values in point_data.items():
        hdf5_datasets[f"point_data/{name}"] = np.asarray(values)
    for name, values in cell_data.items():
        hdf5_datasets[f"cell_data/{name}"] = np.asarray(values)
    for name, values in history.items():
        hdf5_datasets[f"history/{name}"] = np.asarray(values)
    if "shape_opt" in json_payload:
        hdf5_datasets["optimization/report_json"] = np.frombuffer(
            json.dumps(json_payload["shape_opt"], ensure_ascii=False).encode("utf-8"), dtype=np.uint8,
        )
    if "scoped_responses" in json_payload:
        hdf5_datasets["optimization/scoped_responses_json"] = np.frombuffer(
            json.dumps(json_payload["scoped_responses"], ensure_ascii=False, allow_nan=False).encode("utf-8"),
            dtype=np.uint8,
        )
    for key in ("mesh_comparison", "mesh_convergence", "cad_verification"):
        if key in json_payload:
            hdf5_datasets[f"verification/{key}_json"] = np.frombuffer(
                json.dumps(json_payload[key], ensure_ascii=False, allow_nan=False).encode("utf-8"),
                dtype=np.uint8,
            )
    if isinstance(diagnostics, dict):
        hdf5_datasets["connections/missed_solver_node_ids"] = np.asarray(
            diagnostics.get("missed_solver_node_ids") or [], dtype=np.int64,
        )
    if recovered_shape is not None:
        hdf5_datasets["recovered_shape/vertices"] = recovered_shape["vertices"]
        hdf5_datasets["recovered_shape/faces"] = recovered_shape["faces"]

    return json_payload, hdf5_datasets, metadata
