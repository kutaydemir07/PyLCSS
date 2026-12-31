# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""CFD in the study window: the flow region, the mesh before a run, the charts during it and the result."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.solver_backends.base import SolverBackendError
from pylcss.cae.solver_backends.openfoam.flow_field import FlowField
from pylcss.cae.studies.cfd import discard_case
from pylcss.cae.studies.conditions import INLET, OUTLET, WALL
from pylcss.cae.studies.flow_setup import FlowSetup, flow_setup
from pylcss.cae.studies.model import Study
from pylcss.cae.studies.settings import StudyError
from pylcss.cae.user_interface.cad.result_presentation import format_number
from pylcss.cae.user_interface.flow.history_file import write_history
from pylcss.cae.user_interface.flow.pages import FlowMeshPage
from pylcss.cae.user_interface.flow.results_page import FlowResultsPage
from pylcss.cae.user_interface.flow.scene import FlowScene
from pylcss.cae.user_interface.flow.texts import large_number, mesh_rows
from pylcss.cae.user_interface.flow.times import FlowTimes
from pylcss.cae.user_interface.flow.view_settings import FlowView
from pylcss.translation import tr, tr_message, tr_name
from pylcss.user_interface.common.file_saving import save_file, with_ending

from .entries import flush_pending_edits
from .workers import StudyRunWorker

logger = logging.getLogger(__name__)

_MM = 1000.0


class FlowMixin:
    """Everything that only a CFD study needs from the window."""

    _flow_mesh: dict[str, Any] | None = None  # the mesh that "Generate mesh" built
    _flow_drawn: FlowScene | None = None  # the scene of the result or of the mesh
    _flow_times: FlowTimes | None = None
    _flow_estimate: FlowSetup | None = None
    _flow_revision = 0  # counts the changes, so that a late estimate is not taken for a new one
    _new_boundary_type = WALL
    run_charts = None

    # -- what a change of the study makes invalid --------------------------------------------
    def _forget_flow_views(self) -> None:
        """Another study is shown."""
        if self._flow_times is not None:
            self._flow_times.stop()
        self._flow_times = self._flow_drawn = self._flow_estimate = None
        self._drop_flow_mesh()
        self._flow_revision += 1
        self._hide_run_charts()
        self.viewer.show_region_box(None)

    def _flow_setup_changed(self, what: str) -> None:
        if what == "display":
            return
        self.viewer.face_plane(self.faced_axis())
        if self._flow_times is not None:
            self._flow_times.stop()
        self._flow_times = self._flow_drawn = self._flow_estimate = None
        self._flow_revision += 1
        had_mesh = self._flow_mesh is not None
        self._drop_flow_mesh()
        if had_mesh and self.shows_page("mesh"):
            self.show_all_parts()

    def _drop_flow_mesh(self) -> None:
        if self._flow_mesh is not None:
            discard_case(self._flow_mesh)
            self._flow_mesh = None

    # -- conditions --------------------------------------------------------------------------
    def _likely_boundary_type(self) -> str:
        """What a new condition most likely is: an inlet, then an outlet, then walls."""
        study = self.study
        if study.solver.is_external:
            return WALL
        items = [item for item in study.boundaries if item.is_enabled()]
        if not any(item.type_name() == INLET for item in items):
            return INLET
        return WALL if any(item.sets_pressure for item in items) else OUTLET

    # -- region and mesh before the run ------------------------------------------------------
    def _with_estimate(self, use: Any) -> None:
        """Call *use* with the sizes that follow from the settings, or with None while something is missing."""
        study = self.study
        if self._flow_estimate is not None:
            use(self._flow_estimate)
            return
        if study is None or not study.parts or self._execution_is_active() or study.solver.issues(study):
            use(None)
            return
        revision, cache = self._flow_revision, self.cache
        copy = Study.from_dict(study.to_dict(), study.project_dir)

        def task() -> FlowSetup | None:
            try:
                return flow_setup(copy, cache, estimate=True)
            except (StudyError, SolverBackendError, ValueError):
                return None  # the run says what is wrong

        def done(setup: FlowSetup | None) -> None:
            if revision == self._flow_revision:
                self._flow_estimate = setup
                use(setup)

        self._run_task(task, done, tr("Estimating the mesh"))

    def show_flow_region(self) -> None:
        """Draw the limits of the region around the part."""
        def show(setup: FlowSetup | None) -> None:
            if self.shows_page("region") and setup is not None and self.study.solver.is_external:
                core = setup.plan.core if setup.plan.flat_axis is not None else None
                self.viewer.show_region_box((_MM * setup.low, _MM * setup.high),
                                            None if core is None else (_MM * core[0], _MM * core[1]))
            else:
                self.viewer.show_region_box(None)

        if self.study.solver.is_external:
            self._with_estimate(show)
        else:
            show(None)

    def flow_estimate(self) -> dict[str, float] | None:
        """The size of the cells at the walls in mm, if it is known."""
        setup = self._flow_estimate
        return None if setup is None else {"wall_cell_mm": _MM * setup.plan.wall_cell}

    def estimate_flow(self) -> None:
        """Show on the Mesh page what mesh the settings lead to."""
        def show(setup: FlowSetup | None) -> None:
            page = self.page_scroll.widget()
            if isinstance(page, FlowMeshPage):
                page.show_estimate([] if setup is None else self._estimate_rows(setup))

        self._with_estimate(show)

    def _estimate_rows(self, setup: FlowSetup) -> list[tuple[str, str]]:
        plan, solver = setup.plan, self.study.solver
        rows = [(tr("Cells"), tr("about {count}", count=f"{float(f'{setup.cells:.2g}'):,.0f}")),
                (tr("Cells in the flow"), f"{format_number(_MM * plan.cell)} mm"),
                (tr("Cells at the walls"), f"{format_number(_MM * plan.wall_cell)} mm")]
        if plan.layers:
            layers = max(plan.layers.values(), key=lambda item: item.count)
            rows.append((tr("Wall layers"), tr("{count}, the first {height} mm", count=layers.count,
                                               height=format_number(_MM * layers.first))))
        name = tr("Reynolds number, estimated") if setup.natural else tr("Reynolds number")
        rows.append((name, large_number(setup.reynolds)))
        rows.append((tr("Processor cores"), str(solver.processes(setup.cells))))
        return rows

    def flow_mesh_counts(self) -> tuple[int, int] | None:
        """The cells of the result or of the generated mesh."""
        payload = (self.result.primary if self.result is not None else None) or self._flow_mesh
        cells = ((payload or {}).get("mesh") or {}).get("cells")
        return (int(cells), 0) if cells else None

    def generate_flow_mesh(self) -> None:
        """Build the mesh without solving."""
        study = self.study
        if study is None or self._execution_is_active():
            return
        flush_pending_edits(self)
        issues = self.study_issues()
        if issue := study.solver_issue():
            issues.append(issue)
        if issues:
            self._show_setup_issues()
            return
        if self._task is not None or self._task_queue:
            self.statusBar().showMessage(tr("Wait for the geometry preparation to finish."), 8000)
            return
        self._end_pick_session()
        self._drop_flow_mesh()
        worker = StudyRunWorker(study, self.cache, self, mesh_only=True)
        self.worker = worker
        self._connect_study_worker(worker, self._on_flow_mesh)
        self._set_progress(tr("Meshing"))
        worker.start()
        self._update_actions()

    def _on_flow_mesh(self, result: Any) -> None:
        self._flow_mesh = payload = result.primary
        text = tr("Mesh with {count:,} cells generated in {elapsed:.0f} s.", count=payload["mesh"]["cells"],
                  elapsed=payload["elapsed"])
        self.timeline.add_event(text)
        self.statusBar().showMessage(text, 10000)
        if self.shows_page("mesh"):
            self.show_flow_mesh()

    def show_flow_mesh(self) -> None:
        """Draw the generated mesh on the Mesh page."""
        payload, page = self._flow_mesh, self.page_scroll.widget()
        if payload is None or not isinstance(page, FlowMeshPage):
            return
        page.show_built(mesh_rows(payload))
        if self._flow_drawn is None or self._flow_drawn.flow.payload is not payload:
            flow = FlowField(payload)
            self._flow_drawn = FlowScene(flow, FlowView.of(flow))
        self._draw_flow(self._flow_drawn)
        page.show_view(self._flow_drawn)

    # -- during the run ----------------------------------------------------------------------
    def _show_run_charts(self, run: dict[str, Any]) -> None:
        """The monitored values and residuals below the 3D view."""
        if self.run_charts is None:
            from pylcss.cae.user_interface.flow.run_charts import RunCharts

            self.run_charts = RunCharts()
            self.run_charts.close_requested.connect(self._close_run_charts)
            self.view_splitter.addWidget(self.run_charts)
            self.run_charts.hide()
        if self.live_run is None:  # the first values of this run
            if self.result_tables is not None:
                self.result_tables.hide()
            self.run_charts.show()
            height = max(self.view_splitter.height(), 400)
            self.view_splitter.setSizes([height * 6 // 10 if widget is self.viewer else height * 4 // 10 if (
                widget is self.run_charts) else 0 for widget in map(self.view_splitter.widget,
                                                                    range(self.view_splitter.count()))])
        if not self.run_charts.isHidden():
            self.run_charts.show_run(run)

    def _close_run_charts(self) -> None:
        self.viewer.vtkWidget.setFocus()
        self._hide_run_charts()

    def _hide_run_charts(self) -> None:
        if self.run_charts is not None:
            self.run_charts.hide()

    def _flow_theme_changed(self, theme_name: str) -> None:
        if self.run_charts is not None:
            self.run_charts.apply_theme(theme_name)

    # -- result ------------------------------------------------------------------------------
    def _draw_flow(self, scene: FlowScene) -> None:
        self._displayed_part_name = None
        self._last_rendered_geom = scene.flow.payload
        self.viewer.show_flow(scene)
        self._push_overlay()

    def show_flow_result(self) -> None:
        """Draw the result on the Results page. A large one is prepared in the background."""
        result = self.result
        payload = result.primary if result is not None else None
        if payload is None or not self.shows_page("results"):
            return
        self._last_render_data = payload
        self._refresh_result_tables(payload)
        if self._flow_drawn is not None and self._flow_drawn.flow.payload is payload:
            self._present_flow(self._flow_drawn)
            return
        task = self._scene_task(payload)

        def done(scene: FlowScene) -> None:
            if self.result is not result:
                return
            self._flow_drawn, self._flow_times = scene, FlowTimes(scene.flow, self)
            if self.shows_page("results"):
                self._present_flow(scene)

        self._run_task(task, done, tr("Preparing the view"))

    def _scene_task(self, payload: dict[str, Any]) -> Callable[[], FlowScene]:
        saved = payload.get("view") or self._session.flow_view

        def task() -> FlowScene:
            flow = FlowField(payload)
            return FlowScene(flow, FlowView.of(flow, saved))

        return task

    def flow_scene_of(self, payload: dict[str, Any]) -> FlowScene:
        """The drawing of a result, also while another step is open."""
        scene = self._flow_drawn
        if scene is not None and scene.is_result and scene.flow.payload.get("work_dir") == payload.get("work_dir"):
            return scene
        return self._scene_task(payload)()

    def _present_flow(self, scene: FlowScene) -> None:
        page = self._results_header
        self._draw_flow(scene)
        if isinstance(page, FlowResultsPage):
            page.show_scene(scene)
        times = self._flow_times
        if times is not None and len(times.times) > 1 and not scene.flow.payload["steady"]:
            times.read_ahead()
            self.viewer.play_flow(times.times, scene.flow.time, self._show_flow_time)

    def _show_flow_time(self, time: float) -> None:
        scene, times = self._flow_drawn, self._flow_times
        if scene is None or times is None:
            return
        try:
            flow = times.at(time)
        except (StudyError, SolverBackendError, OSError) as exc:
            self.viewer.player.pause()
            self.statusBar().showMessage(tr_message(exc), 10000)
            return
        scene.show(flow)
        if isinstance(self._results_header, FlowResultsPage):
            self._results_header.show_plane(scene)

    def change_flow_view(self, name: str) -> None:
        """Follow a view setting, and keep it for the file and for the next run."""
        scene = self._flow_drawn
        if scene is None:
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            scene.change(name)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if scene.is_result:
            scene.flow.payload["view"] = self._session.flow_view = scene.view.values()

    # -- files -------------------------------------------------------------------------------
    def _flow_file(self, title: str, what: str, ending: str, kinds: str) -> Path | None:
        name = f"{tr_name(self.study.name)} {what}{ending}"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, title, str(Path(self._start_folder()) / name), kinds)
        return with_ending(path, ending) if path else None

    def export_flow_history(self) -> None:
        payload = self.result_to_export()
        if payload is None:
            return
        path = self._flow_file(tr("Export monitored values"), tr("monitored values"), ".csv", tr("CSV files (*.csv)"))
        if path is not None:
            save_file(self, path, lambda target: write_history(target, payload))

    def export_flow_field(self) -> None:
        """The fluid cells at the shown time, in SI units."""
        scene = self._flow_drawn
        if scene is None or not scene.is_result:
            self.statusBar().showMessage(tr("Run the study first."), 8000)
            return
        path = self._flow_file(tr("Export flow field"), tr("flow field"), ".vtu", tr("VTK files (*.vtu)"))
        if path is not None:
            save_file(self, path, scene.flow.write_vtu)

    def open_flow_case(self) -> None:
        payload = self.result.primary if self.result is not None else None
        folder = Path((payload or {}).get("work_dir") or "")
        if not (folder / "system").is_dir():
            self.statusBar().showMessage(tr("The case folder of this run is gone."), 8000)
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(folder)))
