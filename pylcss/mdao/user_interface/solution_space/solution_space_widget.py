# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The Solution space page: plots and tables in the middle, choices and the answer beside them."""

from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from pylcss.mdao.problem import DesignProblem
from pylcss.mdao.solution_space import FamilyResult
from pylcss.mdao.user_interface.run_control import RunControl, StepStatus
from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.ui_kit import PageTabs

from .dependency_graph import DependencyGraphPage
from .family_page import FamilyPage
from .model_loading import ModelLoadingMixin
from .persistence import PersistenceMixin
from .plots_page import PlotsPage
from .result_card import OUTDATED_TEXT
from .results import SolutionResult, good_share
from .runs import RunsMixin
from .sample_table import DataPage
from .sampling import SamplingMixin
from .settings import FAMILY, SINGLE_BOX, Settings
from .shown_boxes import ShownBoxes
from .solver_workers import AnalysisWorker
from .tables import InputsTable, OutputsTable
from .variants import VariantsEditor

__all__ = ["SolutionSpaceWidget"]


class SolutionSpaceWidget(ModelLoadingMixin, RunsMixin, SamplingMixin, PersistenceMixin, QtWidgets.QWidget):
    """``settings_panel`` goes into the side column of the window, ``control`` into its toolbar."""

    page_wanted = QtCore.Signal(str)  # name of another page of the window

    def __init__(self, parent=None):
        super().__init__(parent)
        # The problem is shared with the other analysis pages; the tables edit it.
        self.problem: DesignProblem | None = None
        self.system_code = None
        self.inputs: list[str] = []
        self.outputs: list[str] = []
        self.units: dict[str, str] = {}
        # What the model itself says about each variable, to tell a changed model
        # from an edit made here.
        self._model_ranges: dict[str, list] = {}
        self._model_colors: dict[str, str | None] = {}
        self.qoi_colors: dict[str, str] = {}
        self.hidden_legend_keys: set[str] = set()  # points that the legend switched off

        self.boxes = ShownBoxes(lambda: self.problem.design_variables if self.problem is not None else [])
        self.family: FamilyResult | None = None
        self.family_answer: SolutionResult | None = None
        self._outdated = self._family_outdated = False
        self._drawn_state = None
        self._run_note = ""  # what the last run or loading wants to say beside the answer

        self.last_samples = None
        self._judged_limits = None
        self._active_run: AnalysisWorker | None = None
        self._phase = ""  # what the run says that it does
        self._expected = 0  # evaluations
        self._slow_note = ""  # that a run would take very long
        self._meter = QtCore.QTimer(self)
        self._meter.setInterval(500)
        self._meter.timeout.connect(self._show_progress)
        self.resample_thread = None
        self.resampling = False
        self.pending_restart = False
        # Dragging the box samples only after the user has sampled once. A new plot also reports a
        # change of its box when it is first drawn, and that must not run the model.
        self._has_sampled = False
        self.resample_timer = QtCore.QTimer(self)  # waits for a pause before sampling again
        self.resample_timer.setSingleShot(True)
        self.resample_timer.setInterval(300)
        self.resample_timer.timeout.connect(self.sample_now)
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.request_background_stop)

        self.control = RunControl(
            self, tr("Compute"), tr("Find ranges where nearly all designs are good"), self.compute, self.stop_run,
        )
        self._build_settings()
        self._build_center()
        self.settings_panel.show_method(SINGLE_BOX)
        self.forget_problem()

    # -- layout ----------------------------------------------------------------------
    def _build_settings(self) -> None:
        self.variants = VariantsEditor()
        self.variants.changed.connect(self.refresh_result_state)
        self.settings_panel = panel = Settings(self.variants)
        panel.method_changed.connect(self._on_method_changed)
        panel.hint.linkActivated.connect(self.page_wanted)
        panel.result_card.test_wanted.connect(self.test_box)
        panel.btn_repeat.clicked.connect(self.compute_repeatedly)
        panel.boxes_table.view_chosen.connect(self._show_boxes)
        panel.chk_center_slice.toggled.connect(self.sample_soon)
        panel.btn_resample.clicked.connect(lambda: self._sample())
        panel.seed_edit.textChanged.connect(self._update_run_controls)

    def _build_center(self) -> None:
        self.plots_page = PlotsPage(self)
        self.data_page = DataPage()
        self.dependency_page = DependencyGraphPage(self._model_systems, lambda: self.outputs)
        self.family_page = FamilyPage()
        self.tabs = PageTabs()
        for page, text in (
            (self.plots_page, tr("Plots")), (self.data_page, tr("Data table")),
            (self.dependency_page, tr("Dependency graph")), (self.family_page, tr("Common ranges")),
        ):
            self.tabs.addTab(page, text)
        self.tabs.currentChanged.connect(self._show_or_hide_tables)

        self.inputs_table = InputsTable()
        self.inputs_table.edited.connect(self.refresh_result_state)
        self.inputs_table.box_edited.connect(lambda row, low, high: self.edit_box([row], [(low, high)], None))
        self.inputs_table.held.connect(self._hold)
        self.outputs_table = OutputsTable()
        self.outputs_table.edited.connect(self.refresh_result_state)
        self.tables = PageTabs()
        self.tables.setMinimumHeight(130)
        self.tables.addTab(self.inputs_table, tr("Design variables"))
        self.tables.addTab(self.outputs_table, tr("Quantities of interest"))
        self.btn_tables = QtWidgets.QToolButton()
        self.btn_tables.setText(tr("Ranges and limits"))
        self.btn_tables.setToolTip(tr("Show or hide the tables of design variables and quantities of interest"))
        self.btn_tables.setCheckable(True)
        self.btn_tables.setChecked(True)
        self.btn_tables.toggled.connect(self.tables.setVisible)
        self.tabs.setCornerWidget(self.btn_tables)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        splitter.setHandleWidth(9)
        splitter.setStyleSheet("QSplitter::handle { background: transparent; }")
        splitter.addWidget(self.tabs)
        splitter.addWidget(self.tables)
        splitter.setCollapsible(0, False)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([560, 230])
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.addWidget(splitter)

    def _model_systems(self) -> list:
        """The systems of the Model page, as its blocks are now."""
        modeling = getattr(self.window(), "modeling_widget", None)
        return modeling.system_manager.systems if modeling is not None else []

    def _show_or_hide_tables(self) -> None:
        """The tables belong to the plots; the other tabs take their room."""
        with_tables = self.tabs.currentWidget() in (self.plots_page, self.family_page)
        self.btn_tables.setVisible(with_tables)
        self.tables.setVisible(with_tables and self.btn_tables.isChecked())

    def _on_method_changed(self, method: int) -> None:
        """Show the tabs, the ranges and the answer that belong to the method."""
        family = method == FAMILY
        shown = self.family_page if family else self.plots_page
        self.tabs.setTabVisible(self.tabs.indexOf(shown), True)
        if family or self.tabs.currentWidget() is self.family_page:
            self.tabs.setCurrentWidget(shown)
        for page in (self.plots_page, self.data_page, self.dependency_page, self.family_page):
            self.tabs.setTabVisible(self.tabs.indexOf(page), family == (page is self.family_page))
        self.show_box()
        self._update_run_controls()

    # -- numbers of the shared problem -------------------------------------------------
    @property
    def dsl(self) -> np.ndarray:
        """Lower design bounds."""
        return self.boxes.design_range()[:, 0]

    @property
    def dsu(self) -> np.ndarray:
        """Upper design bounds."""
        return self.boxes.design_range()[:, 1]

    # -- the answer --------------------------------------------------------------------
    def step_status(self) -> StepStatus:
        """What the step list says about this page."""
        if self._active_run is not None:
            return StepStatus("running", tr("Computing\u2026"))
        family = self.settings_panel.method() == FAMILY
        answer = self.family_answer if family else self.boxes.result
        if answer is None:
            return StepStatus("todo", tr("Not run yet"))
        if self._family_outdated if family else self._outdated:
            return StepStatus("attention", tr("Out of date, compute again"))
        if not family and self.boxes.is_edited():
            return StepStatus("attention", tr("Box changed by hand"))
        if answer.tone == "good" and answer.share is not None:
            return StepStatus("done", tr("Box found, \u2265 {good_share} good", good_share=good_share(answer.share)))
        return StepStatus("done" if answer.tone == "good" else "attention", tr_message(answer.headline))

    def refresh_result_state(self) -> None:
        """Follow the shared problem, which other pages may have changed.

        Limits are applied to the evaluated points at once. The box needs a new
        run: until then it is marked as outdated and cannot be exported.
        """
        if self.problem is None:
            return
        self.boxes.follow_design_range()
        self.inputs_table.fill(self.problem.design_variables)
        self.outputs_table.fill(self.problem.quantities_of_interest)
        if self._judge_samples():
            self._publish_samples()
        fingerprint = self.problem.fingerprint()
        result = self.boxes.result
        self._outdated = result is not None and result.fingerprint != fingerprint
        self._family_outdated = (
            self.family_answer is not None and self.family_answer.fingerprint != self._family_fingerprint()
        )
        self.family_page.setEnabled(not self._family_outdated)
        self.show_box()
        reason = OUTDATED_TEXT if self._outdated else ""
        self.plots_page.allow_exports(not self._outdated, reason)
        self.data_page.allow_export(not self._outdated, reason)
        self._update_run_controls()
        if (fingerprint, self._outdated) != self._drawn_state:
            self._drawn_state = fingerprint, self._outdated
            self.plots_page.draw()

    def show_box(self) -> None:
        """Repeat the ranges in the table and the answer on the card."""
        boxes = self.boxes
        edited, spread, reached = boxes.is_edited(), None, None
        family = self.settings_panel.method() == FAMILY
        if family:
            ranges = self.family.common if self.family is not None else boxes.held_ranges()
            shown, editable = [("", None, ranges)], False
        elif boxes.is_start():
            shown, editable = [("", None, boxes.held_ranges())], True
        else:
            alone = len(boxes.shown()) == 1
            shown = [(name, None if alone else color, bounds) for name, color, bounds in boxes.shown()]
            editable = not boxes.several
            if boxes.result is not None and not edited:
                spread, reached = boxes.result.spread, boxes.result.reached
        self.inputs_table.show_boxes(shown, boxes.is_held(), editable=editable, common=family, spread=spread)
        self.outputs_table.show_reached(reached)
        self._show_card()

    def _show_card(self) -> None:
        self.control.changed.emit()
        card, boxes = self.settings_panel.result_card, self.boxes
        family = self.settings_panel.method() == FAMILY
        answer = self.family_answer if family else boxes.result
        if answer is None:
            by_hand = self.problem is not None and not family and not boxes.is_start()
            detail = tr("The box in the plots was set by hand and has not been tested.") if by_hand else ""
            headline = tr("Computing\u2026") if self._active_run is not None else ""
            card.show_message(headline, "\n".join(filter(None, (self._run_note, detail))),
                              can_test=by_hand)
        elif family:
            card.show_result(answer, outdated=self._family_outdated, note=self._run_note)
        else:
            edited = boxes.is_edited()
            can_test = boxes.has_answer and not boxes.several and (edited or self._outdated)
            card.show_result(answer, edited=edited, outdated=self._outdated, can_test=can_test, note=self._run_note)

    def edit_box(self, rows, ranges, source) -> None:
        """Take over ranges that were set by hand; ``source`` is the plot that shows them already."""
        for row, (low, high) in zip(rows, ranges):
            self.boxes.edit(row, low, high)
        for card in self.plots_page.cards:
            if card is not source:
                card.move_box()
        self.show_box()
        self.sample_soon()

    def _hold(self, row: int, sides: tuple[float, float] | None) -> None:
        """Keep the range of a variable in the next run, or release it."""
        if sides is None:
            self.boxes.release(row)
        else:
            self.boxes.hold(row, sides)
        self.show_box()
        self._update_run_controls()
        self.plots_page.draw()

    def box_pen(self) -> dict:
        """Line style of the box: dotted gray while it is not a current answer."""
        if self._outdated or self.boxes.is_start():
            return {"color": "#8c959f", "width": 2, "style": QtCore.Qt.DotLine}
        style = QtCore.Qt.DashLine if self.shows_slice() else QtCore.Qt.SolidLine
        return {"color": "black", "width": 2, "style": style}

    # -- background work ---------------------------------------------------------------
    def _tracked_threads(self) -> list:
        # Only 2D plots compute areas in the background.
        threads = [
            self._active_run, self.resample_thread,
            *(getattr(card, "area_thread", None) for card in self.plots_page.cards),
        ]
        return [thread for thread in threads if thread is not None]

    def has_active_background_tasks(self) -> bool:
        return any(thread.isRunning() for thread in self._tracked_threads())

    def request_background_stop(self) -> None:
        for thread in self._tracked_threads():
            thread.stop()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        from pylcss.user_interface.background_shutdown import prepare_window_close

        prepare_window_close(self)
        event.accept()
