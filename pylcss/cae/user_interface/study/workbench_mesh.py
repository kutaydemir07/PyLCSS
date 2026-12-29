# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Meshes the parts and checks how the result depends on the mesh."""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.mesh_convergence import (
    check_mesh_convergence,
    followed_results,
    is_prescribed,
    planned_meshes,
    take_mesh,
)
from pylcss.cae.studies.mesh_quality import worst_element_triangles
from pylcss.cae.studies.model import Study
from pylcss.cae.studies.shell_mesh import element_count
from pylcss.translation import tr

from .entries import flush_pending_edits
from .mesh_convergence_dialog import MeshConvergenceDialog
from .mesh_summary import mesh_text


class MeshMixin:
    """Meshing, its summary and the mesh convergence study."""

    def cached_mesh_summary(self) -> str:
        """Return stats for already-cached meshes so MeshPage preserves status."""
        study = self.study
        if study is None or not study.parts:
            return ""
        cached = []
        for part in study.parts:
            mesh = self.cache.peek_mesh(part, study.mesh, controls=study.part_mesh_controls(part))
            if mesh is not None:
                cached.append((part.name, mesh))
        return "\n\n".join(mesh_text(name, mesh) for name, mesh in cached)

    @staticmethod
    def _combine_meshes_for_preview(meshes: list[tuple[str, Any]]) -> Any:
        if len(meshes) == 1:
            return meshes[0][1]
        from pylcss.cae.solver_backends.mesh import CombinedMesh, shell_quad_triangles, tet10_connectivity

        point_blocks = []
        cell_blocks = []
        quads = []
        offset = 0
        expected_rows = None
        for _name, mesh in meshes:
            if not (hasattr(mesh, "p") and hasattr(mesh, "t")):
                return meshes[0][1]
            pts = np.asarray(mesh.p, dtype=float)
            quad = tet10_connectivity(mesh)
            conn = np.asarray(quad if quad is not None else mesh.t, dtype=int)
            if pts.ndim != 2 or pts.shape[0] != 3 or conn.ndim != 2:
                return meshes[0][1]
            if expected_rows is None:
                expected_rows = conn.shape[0]
            elif conn.shape[0] != expected_rows:
                return meshes[0][1]
            quads.append(shell_quad_triangles(mesh) + sum(cells.shape[1] for cells in cell_blocks))
            point_blocks.append(pts)
            cell_blocks.append(conn + offset)
            offset += pts.shape[1]
        combined = CombinedMesh(np.hstack(point_blocks), np.hstack(cell_blocks))
        combined.shell_quad_triangles = np.vstack(quads)
        return combined

    def generate_mesh(self, *, highlight_worst: bool = False) -> None:
        study = self.study
        if study is None or not study.parts:
            return
        flush_pending_edits(self)
        mesh_settings = study.mesh

        def task():
            active = lambda: (self._task is not None and self._task.isInterruptionRequested())
            return [
                (part.name, self.cache.mesh(
                    part, mesh_settings, controls=study.part_mesh_controls(part), cancel_callback=active,
                ))
                for part in study.parts
            ]

        def done(meshes):
            self.mesh_status_changed.emit("\n\n".join(mesh_text(name, mesh) for name, mesh in meshes))
            visible_meshes = [(name, mesh) for name, mesh in meshes if name not in self._session.hidden_geometry_parts]
            if visible_meshes:
                display_mesh = self._combine_meshes_for_preview(visible_meshes)
                self._render_object({"type": "mesh", "mesh": display_mesh}, part_name=None)
                if highlight_worst:
                    self.viewer.render_regions(
                        [(mesh.p.T, worst_element_triangles(mesh)) for _name, mesh in visible_meshes])
            self.statusBar().showMessage(tr("Mesh generated."), 6000)

        self._run_task(task, done, tr("Meshing"))

    # -- mesh convergence ------------------------------------------------------------------
    def run_mesh_convergence(self) -> None:
        """Ask for a result and solve other meshes until its error is small enough."""
        study, baseline, case_name = self.study, self.result, self.active_case
        payload = baseline.case(case_name) if baseline else None
        if study is None or study.kind != "fea" or not payload or payload.get("is_envelope"):
            return
        points = [point.tolist() for point in self.viewer.pinned_points()]
        results = [entry for entry in followed_results(payload, points) if not is_prescribed(entry, study)]
        if not results:
            return
        elements, nodes = self._mesh_counts() or (0, 0)
        if not elements:
            elements, nodes = element_count(payload["mesh"]), payload["mesh"].p.shape[1]
        dialog = MeshConvergenceDialog(
            results, self._shown_result(results),
            lambda refinements: planned_meshes(study, elements, nodes, baseline.elapsed_s, refinements),
            bool(payload.get("singular_peak")), self)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        model = Study.from_dict(study.to_dict(), study.project_dir)
        choice = dict(points=points, target_pct=dialog.target.value(), refinements=dialog.refinements.value(),
                      cache=self.cache.fork())
        followed = dialog.followed()

        def task():
            return check_mesh_convergence(
                model, baseline, case_name, followed, **choice,
                progress_callback=lambda info, _density, _value, _total: self.task_progress.emit(info["stage"]),
                cancel_callback=QtCore.QThread.currentThread().isInterruptionRequested)

        def done(found):
            if self.result is not baseline:  # The study was changed or solved again.
                return
            records, self._session.finer_runs = found
            for name, record in records.items():
                baseline.results[name]["mesh_convergence"] = record
            self._set_modified()
            self.show_case(case_name, render_viewer=False)
            self._select(("results", None))
            self.show_result_tables("mesh_convergence")

        self._run_task(task, done, tr("Mesh convergence"))

    def _shown_result(self, results: list[dict[str, Any]]) -> int:
        """The followed result that belongs to the drawn field."""
        shown = str(getattr(self.viewer, "_active_result_mode", None) or "")
        word = next((word for word in ("isplacement", "emperature", "eat flux", "wear") if word in shown), "stress")
        if shown.startswith("Mode ") and shown[5:].isdigit():
            return next((row for row, entry in enumerate(results) if entry.get("mode") == int(shown[5:])), 0)
        return next((row for row, entry in enumerate(results) if word in entry["name"]), 0)

    def has_finer_runs(self) -> bool:
        """Whether the results of the last check are still there; a file does not keep them."""
        return bool(self._session.finer_runs)

    def use_finer_mesh(self, level: int) -> None:
        """Continue with a mesh of the convergence check and its result."""
        record = self.result.case(self.active_case)["mesh_convergence"]
        run, records = self._session.finer_runs[level - record["own"] - 1], {
            name: payload["mesh_convergence"] for name, payload in self.result.results.items()
            if payload.get("mesh_convergence")}
        case_name = self.active_case
        take_mesh(self.study, run.study)
        self.mark_dirty("mesh")
        self.cache = self._session.cache = run.cache
        for name, own in records.items():
            run.result.results[name]["mesh_convergence"] = {**own, "own": level}
        self._on_succeeded(run.result, tr("The study now has the {size:.3g} mm mesh.",
                                          size=record["levels"][level]["size_mm"]))
        self.show_case(case_name)
