# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Execution workflow of a topology optimization study."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from pylcss.input_values import as_bool

from ..configuration.voxel_meshing import estimated_voxel_memory_bytes

from ..optimization.results import TopologyOptVoxelResult
from ..optimization.voxel_solver import TopologyOptVoxelSolver
from .boundary_mapping import _bounds_payload
from .execution_output import build_topology_output, finalize_topology_output
from .execution_setup import PreparedTopologyStudy, prepare_topology_study
from .topology_convergence import (
    refine_prepared_study,
    topology_convergence_report,
)
from .voxelization import (
    _effective_density_cutoff,
    _source_material_fraction,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[
    [dict[str, object], np.ndarray | None, int, int],
    None,
]
CancelCallback = Callable[[], bool]


def _preview_payload(
    node: Any,
    study: PreparedTopologyStudy,
    density: np.ndarray,
    stage: str | None = None,
) -> dict[str, Any]:
    """Build the lightweight payload emitted during solver progress."""
    density_cutoff = _effective_density_cutoff(
        node.get_property("density_cutoff") or 0.30
    )
    if study.problem.material_model == "lattice":
        density_cutoff = study.problem.lattice_existence_cutoff
    payload = {
        "type": "topopt_voxel",
        "density": density,
        "design_domain": study.design_domain,
        "grid_shape": density.shape,
        "bounds": _bounds_payload(study.bounds),
        "density_cutoff": density_cutoff,
        # A lattice preview is its material fraction; see execution_output.
        "display_density_cutoff": (
            density_cutoff * float(study.problem.lattice_min_density)
            if study.problem.material_model == "lattice"
            else density_cutoff
        ),
        "visualization_mode": "Density",
        "target_vol_frac": study.problem.volfrac,
        "final_vol_frac": _source_material_fraction(
            density,
            study.design_domain,
        ),
        "bounding_vol_frac": float(np.mean(density)) if density.size else 0.0,
        "_preview": True,
        "preview_kind": "design_domain" if stage else "density",
    }
    if stage:
        payload["stage"] = stage
    return payload


def _emit_preview(
    node: Any,
    study: PreparedTopologyStudy,
    progress_callback: ProgressCallback | None,
    density: np.ndarray,
    step: int,
    total: int,
    stage: str | None = None,
) -> None:
    """Notify a UI callback without allowing preview failures to stop a solve."""
    if progress_callback is None:
        return
    try:
        progress_callback(
            _preview_payload(node, study, density, stage=stage),
            None,
            max(0, int(step)),
            max(1, int(total)),
        )
    except Exception:
        logger.debug("Topology preview callback failed.", exc_info=True)


def _emit_recovery_preview(
    study: PreparedTopologyStudy,
    output_context: Any,
    progress_callback: ProgressCallback | None,
) -> None:
    """Publish the actual recovered geometry without starting CAD conversion."""
    if progress_callback is None:
        return
    try:
        surface_preview = dict(output_context.payload)
        surface_preview["_preview"] = True
        recovered = surface_preview.get("recovered_shape")
        if recovered is None:
            surface_preview["stage"] = "Surface recovery failed — showing solved density"
            surface_preview["visualization_mode"] = "Density"
        else:
            surface_preview["stage"] = "Surface ready"
            surface_preview["visualization_mode"] = "Surface"
        progress_callback(surface_preview, None, 1, 1)
    except Exception:
        logger.debug(
            "Recovered topology preview notification failed.",
            exc_info=True,
        )


def _solve_study(
    node: Any,
    study: PreparedTopologyStudy,
    progress_callback: ProgressCallback | None,
    cancel_callback: CancelCallback | None,
    *,
    progress_offset: int = 0,
    progress_total: int | None = None,
    preview_stage: str = "Design domain preview",
) -> TopologyOptVoxelResult | None:
    """Execute one prepared topology study and maintain cancellation state."""
    problem = study.problem
    _emit_preview(
        node,
        study,
        progress_callback,
        np.asarray(study.design_domain, dtype=float),
        progress_offset,
        progress_total or problem.max_iter,
        stage=preview_stage,
    )

    solver = TopologyOptVoxelSolver(problem)
    node._active_solver = solver

    def _callback(
        iteration: int,
        compliance: float,
        change: float,
        _density: np.ndarray,
    ) -> None:
        if cancel_callback is not None and cancel_callback():
            solver.stop()
        # Do not send the 3-D field to VTK on every iteration. Queued density
        # arrays, contour extraction, smoothing, and rendering compete with the
        # optimizer and can make the main window appear locked. A tiny status
        # payload preserves progress feedback; the viewer renders once before
        # the solve and again from the final result.
        if progress_callback is not None:
            try:
                progress_callback(
                    {
                        "type": "topopt_progress",
                        "status_only": True,
                        "objective": float(compliance),
                        "design_change": float(change),
                    },
                    None,
                    max(0, int(progress_offset) + int(iteration) - 1),
                    max(1, int(progress_total or problem.max_iter)),
                )
            except Exception:
                logger.debug(
                    "Topology progress-status callback failed.",
                    exc_info=True,
                )

    try:
        return solver.run(callback=_callback)
    except InterruptedError:
        logger.info("Topology optimization cancelled during linear solve.")
        return None
    except Exception as exc:
        logger.exception("Topology optimization: solver error")
        node.set_error(str(exc))
        return None
    finally:
        if getattr(node, "_active_solver", None) is solver:
            node._active_solver = None


def _convergence_settings(node):
    if not as_bool(node.get_property("topology_convergence_enabled")):
        return None
    raw = node.get_property("topology_convergence_levels")
    levels = float(3 if raw is None else raw)
    if not np.isfinite(levels) or not levels.is_integer() or levels < 2:
        raise ValueError(
            "Topology convergence requires an integer count of at least two resolutions."
        )
    raw_objective = node.get_property("topology_objective_tolerance")
    raw_overlap = node.get_property("topology_overlap_tolerance")
    objective = float(0.05 if raw_objective is None else raw_objective)
    overlap = float(0.90 if raw_overlap is None else raw_overlap)
    if not np.isfinite([objective, overlap]).all() or not (
        0 <= objective <= 1 and 0 <= overlap <= 1
    ):
        raise ValueError(
            "Topology comparison tolerances must be finite fractions between 0 and 1."
        )
    return int(levels), objective, overlap


class _TopologyExecutionMixin:
    """Run the validated topology workflow."""

    def run(
        self,
        progress_callback: ProgressCallback | None = None,
        cancel_callback: CancelCallback | None = None,
    ) -> dict[str, Any] | None:
        self.clear_error()
        study = prepare_topology_study(self)
        if study is None:
            return None
        try:
            comparison = _convergence_settings(self)
        except (TypeError, ValueError) as exc:
            self.set_error(str(exc))
            return None

        total_levels = comparison[0] if comparison is not None else 1
        base_max_iter = max(1, int(study.problem.max_iter))
        total_progress = total_levels * base_max_iter
        first_stage = (
            f"Grid convergence level 1/{total_levels}"
            if total_levels > 1
            else "Design domain preview"
        )
        solve_started = time.perf_counter()
        result = _solve_study(
            self,
            study,
            progress_callback,
            cancel_callback,
            progress_offset=0,
            progress_total=total_progress,
            preview_stage=first_stage,
        )
        if result is None:
            return None
        if (cancel_callback is not None and cancel_callback()) or result.message == "Stopped by user":
            logger.info("Topology optimization stopped by user; skipping surface recovery.")
            return None
        result.solve_time_s = time.perf_counter() - solve_started

        # Publish the useful engineering result before geometry recovery. The
        # worker remains in the background and replaces this density preview
        # with the recovered surface.
        if progress_callback is not None:
            try:
                density_preview = _preview_payload(
                    self,
                    study,
                    np.asarray(result.density, dtype=float),
                )
                density_preview["stage"] = (
                    "Optimization finished. Building the result geometry"
                )
                progress_callback(
                    density_preview,
                    None,
                    1,
                    1,
                )
            except Exception:
                logger.debug(
                    "Final topology density preview failed.",
                    exc_info=True,
                )

        convergence_report: dict[str, object] | None = None
        if comparison is not None:
            levels, objective_tolerance, overlap_tolerance = comparison
            studies = [study]
            results = [result]
            for level in range(1, levels):
                factor = 1.0 + 0.5 * level
                if cancel_callback is not None and cancel_callback():
                    return None
                try:
                    refined_study = refine_prepared_study(
                        study,
                        factor,
                        max_voxels=study.max_voxel_elements or None,
                    )
                    new_shape = (
                        refined_study.nelx,
                        refined_study.nely,
                        refined_study.nelz,
                    )
                    previous_shape = (
                        studies[-1].nelx,
                        studies[-1].nely,
                        studies[-1].nelz,
                    )
                    if (
                        not all(a >= b for a, b in zip(new_shape, previous_shape))
                        or new_shape == previous_shape
                    ):
                        raise ValueError(
                            "The element limit prevents another finer comparison grid."
                        )
                except ValueError as exc:
                    self.set_error(
                        f"Topology convergence mesh could not be prepared: {exc} "
                        "Increase Maximum Elements to allow the requested refinement."
                    )
                    return None
                level_started = time.perf_counter()
                refined_result = _solve_study(
                    self,
                    refined_study,
                    progress_callback,
                    cancel_callback,
                    progress_offset=level * base_max_iter,
                    progress_total=total_progress,
                    preview_stage=f"Grid convergence level {level + 1}/{levels}",
                )
                if refined_result is None:
                    return None
                if (cancel_callback is not None and cancel_callback()) or refined_result.message == "Stopped by user":
                    logger.info("Topology optimization stopped by user during grid convergence.")
                    return None
                refined_result.solve_time_s = time.perf_counter() - level_started
                studies.append(refined_study)
                results.append(refined_result)
            convergence_report = topology_convergence_report(
                studies,
                results,
                maximum_relative_objective_change=objective_tolerance,
                minimum_topology_jaccard=overlap_tolerance,
            )
            study = studies[-1]
            result = results[-1]
            result.solve_time_s = float(
                sum(level_result.solve_time_s for level_result in results)
            )
            result.topology_convergence = convergence_report

        logger.info("Topology optimization: %s", result.message)
        recovery_started = time.perf_counter()
        output_context = build_topology_output(self, result, study)
        if output_context is None:
            return None
        recovery_time_s = time.perf_counter() - recovery_started
        _emit_recovery_preview(study, output_context, progress_callback)
        finalization_started = time.perf_counter()
        output = finalize_topology_output(self, output_context)
        if convergence_report is not None:
            output["topology_convergence"] = convergence_report
        output["voxel_meshing"] = dict(getattr(self, "_resolved_voxel_meshing", {}))
        output["voxel_meshing"].update(
            target_grid=output["voxel_meshing"].get("grid"),
            grid=list(result.density.shape),
            elements=int(np.prod(result.density.shape)),
            voxel_size=study.voxel_pitch,
            estimated_memory_bytes=estimated_voxel_memory_bytes(result.density.shape),
            voxel_edges=(
                (study.bounds[1] - study.bounds[0]) / np.asarray(result.density.shape)
            ).tolist(),
        )
        output["timing"] = {
            "optimization_s": float(result.solve_time_s),
            "recovery_s": float(recovery_time_s),
            "validation_and_cad_s": float(time.perf_counter() - finalization_started),
        }
        return output
