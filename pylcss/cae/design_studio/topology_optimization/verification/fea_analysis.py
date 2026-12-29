# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""CalculiX FEA of the CAD body or of the generated lattice of a topology result."""

from __future__ import annotations

from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ..configuration.fea_meshing import CadFeaMeshOptions, DEFAULT_FEA_QUALITY, FEA_QUALITY_OPTIONS
from ..configuration.voxel_meshing import available_voxel_memory_bytes
from ..geometry.cad_gmsh_cli import ElementLimitError
from ..geometry.export_formats import topopt_export_formats
from ._common import validate_boundary_definitions, validated_cad_shape
from .solver_memory import direct_solver_memory

#: Meshes of a convergence study: every mesh has edges of this share of the one before.
_NEXT_MESH = 0.8
_MOST_MESHES = 4
#: The automatic element size does not give more elements than about this number, which needs a few GB.
_AUTOMATIC_ELEMENTS = 100_000
#: Most elements lie at the surface: about this many for every square of the surface edge length.
_ELEMENTS_PER_SURFACE_SQUARE = 10.0
#: Share of the volume whose stress is checked where the maximum has no limit. Such a peak covers a few elements.
CHECKED_VOLUME = 0.999
#: Needs a tenth of the memory of the direct solver for a lattice, and about five times as long.
_LOW_MEMORY_SOLVER = "Iterative Cholesky"
#: Share of the free memory that the direct solver may take.
_MEMORY_SHARE = 0.9


def topopt_fea_unavailable_reason(result) -> str:
    """What is still missing before the FEA can run, or an empty text."""
    if not isinstance(result, dict) or result.get("type") != "topopt_voxel":
        return "Run the study first."
    if result.get("generated_lattice"):
        return ""
    if result.get("lattice_optimization"):
        return "Generate the lattice first."
    if "STEP" not in topopt_export_formats(result):
        return "This result has no CAD solid."
    if result.get("cad_shape") is None and result.get("shape") is None:
        return "Build the CAD solid first."
    report = result.get("cad_reconstruction") or {}
    if report.get("is_solid") is False or report.get("export_ready") is False:
        return "The FEA needs a closed CAD solid."
    return ""


class _CadBody:
    """The CAD solid, which Gmsh meshes from its faces."""

    source = "topopt_cad_fea"
    second_mesh = 0.5

    def __init__(self, result, options: CadFeaMeshOptions):
        from ..geometry.cad_gmsh_cli import SURFACE_SHARE

        shape = result.get("cad_shape")
        self.shape = validated_cad_shape(result.get("shape") if shape is None else shape)
        bounds = result["bounds"]
        lengths = np.subtract(bounds["max"], bounds["min"])
        self.span = float(np.max(lengths))
        self.size, self.minimum = options.resolve_sizes(lengths)
        if not options.element_size_mm:
            square = _ELEMENTS_PER_SURFACE_SQUARE * self.shape.Area() / _AUTOMATIC_ELEMENTS
            self.size = max(self.size, float(np.sqrt(square)) / SURFACE_SHARE)
        self.options = options

    def equation_solver(self, _mesh) -> str:
        return "Default"

    def mesh(self, size: float, directory: str, cancel_callback):
        from ..geometry.cad_gmsh_cli import cad_tet_mesh_cli

        mesh = cad_tet_mesh_cli(
            self.shape, size, directory, minimum_size=self.minimum * size / self.size,
            grading=self.options.mesh_grading, element_order=self.options.element_order,
            max_elements=self.options.max_elements, cancel_callback=cancel_callback)
        mesh.geometry_selection_tolerance_mm = 0.05 * self.size
        mesh.cad_face_selection_by_facets = True
        mesh.cad_face_corner_tolerance_mm = max(1e-8 * self.span, 1e-6)
        return mesh


class _GeneratedLattice:
    """The walls and struts of the lattice as they are exported."""

    source = "topopt_lattice_fea"
    second_mesh = 0.7

    def __init__(self, result, options: CadFeaMeshOptions):
        from ..geometry.lattice_tet_mesh import automatic_edge_length

        self.surface = result["recovered_shape"]
        self.thinnest = float(result["generated_lattice"]["minimum_member_thickness_mm"])
        built = (self.surface.get("lattice_sizing") or {}).get("built_member") or {}
        thickness = max(self.thinnest, float(built.get("value") or 0.0))
        self.size = options.element_size_mm or automatic_edge_length(self.surface, thickness, options.max_elements)
        self.options = options

    def equation_solver(self, mesh) -> str:
        """The direct solver of CalculiX, or a slower one if the free memory is too small for it."""
        free = available_voxel_memory_bytes()
        needed = direct_solver_memory(mesh.doflocs.T, mesh.dofs.element_dofs.T)
        return _LOW_MEMORY_SOLVER if free is not None and needed > _MEMORY_SHARE * free else "Default"

    def mesh(self, size: float, directory: str, cancel_callback):
        from ..geometry.lattice_tet_mesh import lattice_tet_mesh

        mesh = lattice_tet_mesh(self.surface, size, directory, thinnest=self.thinnest,
                                element_order=self.options.element_order, max_elements=self.options.max_elements,
                                cancel_callback=cancel_callback)
        # The faces of the supports and loads are those of the part, which the lattice only follows this closely.
        recovery = self.surface.get("surface_recovery_report") or {}
        distance = (float((recovery.get("envelope_accuracy") or {}).get("contour_cell_half_diagonal") or 0.0)
                    + float(recovery.get("source_tessellation_tolerance") or 0.0)
                    + mesh.surface_meshing_report["surface_deviation_mm"])
        mesh.geometry_selection_tolerance_mm = max(distance, 1e-3 * size)
        return mesh


def stress_within(mesh, stress, share: float) -> float:
    """The stress that ``share`` of the volume stays below, with the highest corner value of every element."""
    corners = np.asarray(mesh.t)[:4]
    points = np.asarray(mesh.p, dtype=float).T[corners]
    volumes = np.abs(np.linalg.det(points[1:].transpose(1, 0, 2) - points[0][:, None]))
    highest = np.asarray(stress, dtype=float).ravel()[corners].max(axis=0)
    order = np.argsort(highest)
    filled = np.cumsum(volumes[order])
    return float(highest[order][np.searchsorted(filled, share * filled[-1])])


def _solved(mesh, material, supports, loads, level: int, equation_solver: str, cancel_callback):
    """Run CalculiX and check that it returned fields."""
    from pylcss.cae.studies.solvers import solve_solid

    analysis = solve_solid(mesh, material, supports, loads, job_name=f"pylcss_topopt_cad_fea_L{level}",
                           equation_solver=equation_solver, cancel_callback=cancel_callback)
    fields = [analysis.get(name) for name in ("stress", "displacement")]
    if analysis.get("mesh") is None or any(
            field is None or not np.asarray(field).size or not np.isfinite(field).all() for field in fields):
        raise RuntimeError("CalculiX produced no stress/displacement results.")
    peak = analysis.get("peak_stress_nodal", analysis.get("max_stress_gauss"))
    analysis["stress_in_volume"] = stress_within(mesh, analysis["stress"], CHECKED_VOLUME)
    analysis["checked_stress"], analysis["checked_stress_place"] = _checked_stress(analysis, peak)
    if str(analysis.get("safety_factor_basis") or "Von Mises").startswith("Von Mises"):
        for name in ("minimum_yield_safety_factor", "min_safety_factor"):
            if analysis.get(name) is not None and analysis["checked_stress"]:
                analysis[name] *= peak / analysis["checked_stress"]
    return analysis


def _checked_stress(analysis, peak: float) -> tuple[float, str]:
    """The stress for the limit, and where it is taken: everywhere, away from the supports or in most of the volume."""
    singular = analysis.get("singular_peak")
    if not singular:
        return peak, "everywhere"
    if singular["site"] == "support":
        from pylcss.cae.studies.shape_optimization.responses import away_from_supports
        from pylcss.cae.studies.settings import StudyError

        try:
            return float(np.max(np.ravel(analysis["stress"])[away_from_supports(analysis)])), "away from supports"
        except StudyError:  # Every node is close to a support.
            pass
    return analysis["stress_in_volume"], "volume"


def _elements_of_next_mesh(levels, size: float) -> int:
    """Estimate of the number of elements from the meshes so far."""
    growth = 3.0
    last = levels[-1]
    if len(levels) >= 2:
        ratio = levels[-2]["maximum_element_size"] / last["maximum_element_size"]
        growth = float(np.clip(np.log(last["n_elements"] / levels[-2]["n_elements"]) / np.log(ratio), 1.0, 3.0))
    return int(np.ceil(last["n_elements"] * (last["maximum_element_size"] / size) ** growth))


def _change(levels, name: str) -> float | None:
    """Relative change of a response between the two finest meshes."""
    if len(levels) < 2:
        return None
    coarse, fine = (level[name] for level in levels[-2:])
    if coarse is None or fine is None or not np.isfinite([coarse, fine]).all() or fine <= 0:
        return None
    return abs(fine - coarse) / fine


def _stress_measure(levels) -> str:
    """The stress that converges: not the maximum where it has no limit."""
    return "stress_in_volume" if any(level["singular_peak"] for level in levels[-2:]) else "peak_von_mises"


def _converged(levels, tolerance: float) -> bool | None:
    changes = [_change(levels, name) for name in ("compliance", _stress_measure(levels))]
    if changes[0] is None:
        return None
    return changes[1] is not None and max(changes) <= tolerance


def _analyze(body, material, supports, loads, meshes: dict, *, refine: bool, progress, cancel_callback):
    """Solve one load case on one mesh, or on finer and finer meshes until the results no longer change."""
    options = body.options
    started = perf_counter()
    levels, analysis, stopped = [], None, None
    size = body.size
    with TemporaryDirectory(prefix="pylcss_topopt_cad_fea_") as directory:
        for level in range(1, (_MOST_MESHES if refine else 1) + 1):
            if levels:
                size *= body.second_mesh if level == 2 else _NEXT_MESH
                expected = _elements_of_next_mesh(levels, size)
                if expected > options.max_elements:
                    stopped = (f"The next mesh would have about {expected:,} elements. The limit is "
                               f"{options.max_elements:,}.")
                    break
            if size not in meshes:
                progress(f"Meshing, element size {size:.3g} mm")
                try:
                    meshes[size] = body.mesh(size, directory, cancel_callback)
                except ElementLimitError as error:
                    if not levels:
                        raise
                    stopped = str(error)
                    break
            mesh = meshes[size]
            if cancel_callback():
                return None
            mesh.enable_geometry_selection_cache = True
            elements = int(mesh.t.shape[1])
            solver = body.equation_solver(mesh)
            progress(f"Solving with CalculiX, {elements:,} elements" if solver == "Default" else
                     f"Solving with CalculiX, {elements:,} elements, slower because little memory is free")
            analysis = _solved(mesh, material, supports, loads, level, solver, cancel_callback)
            if cancel_callback():
                return None
            levels.append({
                "refine": level, "n_nodes": int(mesh.p.shape[1]), "n_elements": int(mesh.t.shape[1]),
                "maximum_element_size": size, "compliance": analysis.get("compliance"),
                "peak_von_mises": analysis.get("peak_stress_nodal", analysis.get("max_stress_gauss")),
                "stress_in_volume": analysis["stress_in_volume"], "singular_peak": analysis.get("singular_peak"),
                "solved": True,
            })
            if _converged(levels, options.convergence_tolerance):
                break
    analysis.update(
        source=body.source, element_order=options.element_order, elapsed_seconds=perf_counter() - started,
        convergence_study={
            "levels": levels, "stop_reason": stopped, "tolerance": options.convergence_tolerance,
            "compliance_rel_change": _change(levels, "compliance"),
            "stress_rel_change": _change(levels, _stress_measure(levels)),
            "converged": _converged(levels, options.convergence_tolerance),
        },
    )
    return analysis


def run_topopt_fea(result, material, supports, loads, *, quality=DEFAULT_FEA_QUALITY, mesh_options=None,
                   load_cases=None, progress_callback=None, cancel_callback=None):
    """Solve the CAD body or the lattice of the result; returns None after a cancellation.

    With ``load_cases`` every case is solved, and the one with the highest stress is returned with
    a list of all cases. At a sharp inner edge and at the edge of a support the elastic stress has no limit.
    If the maximum is there, another stress is checked: the highest one away from the supports, or the one
    that ``CHECKED_VOLUME`` of the material stays below.
    """
    reason = topopt_fea_unavailable_reason(result)
    if reason:
        raise ValueError(reason)
    if quality not in FEA_QUALITY_OPTIONS:
        raise ValueError("Choose Standard or Mesh convergence as the analysis mode.")
    settings = dict(mesh_options or {})
    settings.pop("solver_backend", None)  # Older files contain a solver name.
    options = CadFeaMeshOptions(**settings)
    progress = progress_callback or (lambda _stage: None)
    cancelled = cancel_callback or (lambda: False)
    cases = [(case["name"], case["loads"]) for case in load_cases or ()] or [(None, loads)]
    checked = [(name, *validate_boundary_definitions(material, supports, own_loads, context="FEA"))
               for name, own_loads in cases]
    body = (_GeneratedLattice if result.get("generated_lattice") else _CadBody)(result, options)

    meshes, checks, governing = {}, [], None
    for name, own_material, own_supports, own_loads in checked:
        stage = progress if name is None else (lambda text, case=name: progress(f"{case}: {text}"))
        analysis = _analyze(body, own_material, own_supports, own_loads, meshes, refine=quality == "Mesh Convergence",
                            progress=stage, cancel_callback=cancelled)
        if analysis is None:
            return None
        if name is None:
            return analysis
        if not checks or analysis["checked_stress"] > max(check["checked_stress"] for check in checks):
            governing = dict(analysis, load_case=name)
        checks.append({
            "name": name, "peak_stress": analysis["peak_stress_nodal"], "checked_stress": analysis["checked_stress"],
            "peak_displacement": analysis["peak_displacement"],
            "compliance": analysis.get("compliance"), "equilibrium_balanced": analysis.get("equilibrium_balanced"),
            "converged": analysis["convergence_study"]["converged"],
        })
    return dict(governing, case_checks=checks)


__all__ = ["run_topopt_fea", "topopt_fea_unavailable_reason"]
