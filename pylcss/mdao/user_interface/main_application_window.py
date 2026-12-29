# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The MDAO workspace: the steps from a model of blocks to its analyses."""

from __future__ import annotations

from collections.abc import Iterator
from html import escape
import logging
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.mdao.user_interface.model_builder import ModelBuilder
from pylcss.mdao.user_interface.optimization import OptimizationWidget
from pylcss.mdao.user_interface.run_control import RunControl, StepStatus
from pylcss.mdao.user_interface.sensitivity import SensitivityAnalysisWidget
from pylcss.mdao.user_interface.solution_space import SolutionSpaceWidget
from pylcss.mdao.user_interface.surrogate import SurrogateTrainingWidget
from pylcss.mdao.user_interface.system_modeling import (
    InputNode,
    ModelingWidget,
    OutputNode,
)
from pylcss.translation import tr, tr_c, tr_message, tr_n, tr_name
from pylcss.user_interface.common.fields import enter_typed_value
from pylcss.user_interface.common.language import listed
from pylcss.user_interface.common.ui_kit import Notice
from pylcss.user_interface.shell import (
    Command,
    CommandPalette,
    WorkspaceFrame,
    menu_commands,
    panel_commands,
    refresh_icons,
    set_icon,
)
from pylcss.user_interface.workspace_window import WorkspaceWindow, add_command, require_idle

logger = logging.getLogger(__name__)

__all__ = ["MainWindow"]

# Warns when a surrogate is asked about designs outside its training data.
_SURROGATE_RANGE_LOGGER = "pylcss.mdao.surrogate_modeling.domain"

MODEL, SPACE, OPTIMIZATION, SENSITIVITY, SURROGATES = (
    "model", "space", "optimization", "sensitivity", "surrogates"
)
_TITLES = {
    MODEL: tr("Model"),
    SPACE: tr("Solution space"),
    OPTIMIZATION: tr("Optimization"),
    SENSITIVITY: tr("Sensitivity"),
    SURROGATES: tr("Surrogates"),
}
_ANALYSES = (SPACE, OPTIMIZATION, SENSITIVITY)
_RUN_ANALYSIS = tr("Run analysis")


class _WarningRelay(QtCore.QObject, logging.Handler):
    """Pass log warnings from any thread on to a slot of the GUI thread."""

    message = QtCore.Signal(str)

    def __init__(self, parent: QtCore.QObject) -> None:
        QtCore.QObject.__init__(self, parent)
        logging.Handler.__init__(self, logging.WARNING)

    def emit(self, record: logging.LogRecord) -> None:
        self.message.emit(record.getMessage())


class MainWindow(WorkspaceWindow):
    """One product: its model, the analyses that use it, and its surrogates.

    The step list at the left chooses the page in the middle and its settings at the
    right. One button in the top bar runs the page. The model starts by itself when
    an analysis needs it, see :class:`ModelBuilder`.
    """

    def __init__(self, project=None) -> None:
        super().__init__("mdao", tr("PyLCSS MDAO"), project)
        self.setMinimumSize(1010, 560)
        self._model_is_current = False
        self._build_pages()
        self._build_frame()
        self.top_bar.follow_project(self.project)
        self.builder = ModelBuilder(self)
        self._build_actions()
        self._build_menu(self.top_bar.menu)
        self._build_steps()
        self._connect()
        self.start_theme()
        self._on_page_changed()
        self.project.add_part(self.name, self)

    # ======================================================================
    # Layout
    # ======================================================================
    def _build_pages(self) -> None:
        self.modeling_widget = ModelingWidget()
        self.sol_space_widget = SolutionSpaceWidget()
        self.optimization_widget = OptimizationWidget()
        self.sensitivity_widget = SensitivityAnalysisWidget()
        self.surrogate_widget = SurrogateTrainingWidget(modeling_widget=self.modeling_widget)
        self._pages = {
            MODEL: self.modeling_widget,
            SPACE: self.sol_space_widget,
            OPTIMIZATION: self.optimization_widget,
            SENSITIVITY: self.sensitivity_widget,
            SURROGATES: self.surrogate_widget,
        }

    def _build_frame(self) -> None:
        self.frame = WorkspaceFrame()
        self.top_bar = self.frame.top_bar
        self.steps = self.frame.steps
        self.pages = QtWidgets.QStackedWidget()
        # Otherwise every page would be as tall as the tallest one needs to be.
        self.pages.setMinimumHeight(1)
        self.settings = QtWidgets.QStackedWidget()
        for page in self._pages.values():
            self.pages.addWidget(page)
            self.settings.addWidget(page.settings_panel)

        # Above the pages: why the analyses do not use the blocks as they are now.
        self.model_notice = Notice()
        self.model_notice.linkActivated.connect(lambda _link: self.show_problems())
        self._notice_row = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self._notice_row)
        row.setContentsMargins(12, 10, 12, 0)
        row.addWidget(self.model_notice)
        self.frame.center_layout.addWidget(self._notice_row)
        self.frame.center_layout.addWidget(self.pages, 1)
        self.frame.set_settings_widget(self.settings)
        self.frame.set_next(None)  # the analyses have no fixed order
        self.setCentralWidget(self.frame)

        status = self.statusBar()
        status.setSizeGripEnabled(False)
        self.facts_label = QtWidgets.QLabel()
        status.addPermanentWidget(self.facts_label)
        status.addPermanentWidget(self.frame.steps_toggle)
        status.addPermanentWidget(self.frame.settings_toggle)

    def _build_actions(self) -> None:
        def action(text: str, slot, keys: str) -> QtGui.QAction:
            made = QtGui.QAction(text, self)
            made.triggered.connect(lambda _checked=False: slot())
            made.setShortcut(keys)
            self.addAction(made)
            return made

        self.run_action = action(_RUN_ANALYSIS, self.run, "F5")
        self.stop_action = action(tr("Stop"), self._stop, "Shift+F5")
        action(tr("Find a command or setting"), self.open_command_palette, "Ctrl+K")
        self.top_bar.set_run_actions(self.run_action, self.stop_action)
        self.analysis_menu = QtWidgets.QMenu(self.top_bar)
        self.analysis_menu.addAction(tr("Single design"), self.evaluate_design)
        for name in _ANALYSES:
            entry = self.analysis_menu.addAction(_TITLES[name], lambda name=name: self.run_analysis(name))
            entry.setToolTip(self._pages[name].control.tip)
        self.analysis_menu.setToolTipsVisible(True)

        self.undo_action = self.modeling_widget.commands.undo
        self.redo_action = self.modeling_widget.commands.redo
        for history, keys, icon in ((self.undo_action, "Ctrl+Z", "ph.arrow-u-up-left"),
                                    (self.redo_action, "Ctrl+Y", "ph.arrow-u-up-right")):
            history.setShortcut(keys)
            set_icon(history, icon)
            self.addAction(history)
        self.top_bar.set_history_actions(self.undo_action, self.redo_action)

        self.title_menu = QtWidgets.QMenu(self.top_bar)
        self.title_menu.aboutToShow.connect(self._fill_title_menu)
        self.top_bar.title.set_menu(self.title_menu)
        self.add_menu = QtWidgets.QMenu(self)
        for add in self.modeling_widget.commands.adding:
            self.add_menu.addAction(add)

    def _build_menu(self, menu: QtWidgets.QMenu) -> None:
        """Fill the main menu of the top bar."""
        modeling = self.modeling_widget

        def add(text: str, slot, tip: str = "") -> None:
            add_command(self, menu, text, slot, tip=tip)

        self.add_project_commands(menu)
        menu.addSeparator()
        add(tr("New model"), modeling.new_model, tr("Remove every block and start with an empty model"))
        add(tr("Open systems file…"), modeling.load_graph, tr("Only the blocks, from a .json file"))
        add(tr("Save systems to a file…"), modeling.save_graph, tr("Only the blocks, as a .json file"))
        add(tr("Examples…"), self.choose_example)
        menu.addSeparator()
        add(tr("Check model"), self.show_problems, tr("List what stops an analysis, and the notes on units"))
        self.add_window_commands(menu)

    def _build_steps(self) -> None:
        self._step_items = {}
        for name, title in _TITLES.items():
            if name == SPACE:
                self.steps.add_heading(tr("Analyses"))
            elif name == SURROGATES:
                self.steps.add_heading(tr("For slow functions"))
            self._step_items[name] = self.steps.add_step(title, name)
        self.steps.setCurrentItem(self._step_items[MODEL])

    def _connect(self) -> None:
        self.steps.currentItemChanged.connect(self._on_step_chosen)
        self.steps.add_requested.connect(lambda _what: self.add_menu.popup(QtGui.QCursor.pos()))
        self.top_bar.attention_clicked.connect(self.show_problems)
        self.top_bar.search_requested.connect(self.open_command_palette)
        self.pages.currentChanged.connect(self._on_page_changed)

        for page in (self.sol_space_widget, self.sensitivity_widget):
            page.page_wanted.connect(self.open_page)
        modeling = self.modeling_widget
        modeling.may_replace_systems = self._may_replace_systems
        modeling.may_trust_systems = lambda: self.project.may_run_code
        modeling.model_changed.connect(self._on_model_changed)
        modeling.selection_changed.connect(self._select_step)
        modeling.systems_replaced.connect(self._on_systems_replaced)
        modeling.surrogate_requested.connect(self._open_surrogate_of)
        modeling.example_requested.connect(self.choose_example)
        modeling.design.requested.connect(self.evaluate_design)
        self.optimization_widget.surrogates_improved.connect(self._use_improved_surrogates)
        for name, page in self._pages.items():
            if name != MODEL:
                page.control.changed.connect(lambda name=name: self._on_run_changed(name))
        self.builder.changed.connect(self._on_model_changed)

        self._warning_relay = _WarningRelay(self)
        self._warning_relay.message.connect(
            lambda text: self.statusBar().showMessage(text, 20000)
        )
        logging.getLogger(_SURROGATE_RANGE_LOGGER).addHandler(self._warning_relay)

    def apply_theme(self, theme_name: str) -> None:
        """Show the MDAO pages in the colors of the theme."""
        super().apply_theme(theme_name)
        for page in (self.modeling_widget, self.optimization_widget, self.sensitivity_widget):
            page.show_theme()
        refresh_icons(self)

    # ======================================================================
    # Pages
    # ======================================================================
    def page_name(self) -> str:
        page = self.pages.currentWidget()
        return next(name for name, known in self._pages.items() if known is page)

    def open_page(self, name: str, *, start_model: bool = True) -> None:
        """Show a page; an analysis page starts the model it needs."""
        page = self._pages[name]
        if self.pages.currentWidget() is not page:
            self.pages.setCurrentWidget(page)
        if start_model and name in _ANALYSES:
            self.builder.ensure()

    def _on_page_changed(self, _index: int = 0) -> None:
        name = self.page_name()
        self.settings.setCurrentWidget(self._pages[name].settings_panel)
        on_model = name == MODEL
        self.top_bar.set_run_menu(self.analysis_menu if on_model else None)
        for action, button in ((self.undo_action, self.top_bar.undo_button),
                               (self.redo_action, self.top_bar.redo_button)):
            action.setVisible(on_model)  # its keys must not change blocks out of sight
            button.setVisible(on_model)
        self._refresh_page(name)
        self._select_step()
        self._on_model_changed()

    def _refresh_page(self, name: str) -> None:
        """Bring a page in line with what other pages changed."""
        if name == SURROGATES:
            self.surrogate_widget.refresh_nodes()
        elif name == SPACE:
            self.sol_space_widget.refresh_result_state()
        elif name in (OPTIMIZATION, SENSITIVITY):
            self.share_problem()

    def share_problem(self) -> None:
        """Let every analysis page work on the problem of the solution space."""
        for page in (self.optimization_widget, self.sensitivity_widget):
            page.set_problem(self.sol_space_widget.problem)

    def show_problems(self) -> None:
        """Open the model with the list of what to fix beside it."""
        self.open_page(MODEL)
        self.frame.show_settings(True)
        self.modeling_widget.show_checks()

    def _open_surrogate_of(self, node) -> None:
        self.open_page(SURROGATES)
        self.surrogate_widget.select_function(node)

    def _use_improved_surrogates(self, models: dict[str, Any]) -> None:
        """Keep what the surrogates learned while the optimization checked designs."""
        try:
            changed = self.surrogate_widget.use_improved(models)
        except Exception as exc:
            logger.exception("Could not save the improved surrogates")
            QtWidgets.QMessageBox.critical(self, tr("The surrogate could not be saved"), tr_message(exc))
            return
        if changed:
            self.statusBar().showMessage(
                tr("The surrogate was trained with the runs of the original functions."), 20000
            )
            self.builder.ensure(then=self.optimization_widget.keep_result)

    # ======================================================================
    # Steps
    # ======================================================================
    def _on_step_chosen(self, item, _previous) -> None:
        if item is None:
            return
        name, _separator, block = self.steps.key_of(item).partition(":")
        # The list must not change inside its own selection signal.
        QtCore.QTimer.singleShot(0, self, lambda: self._follow_step(name, block))

    def _follow_step(self, name: str, block: str = "") -> None:
        self.open_page(name)
        if name == MODEL:
            graph = self.modeling_widget.current_graph
            node = graph.get_node_by_id(block) if block and graph is not None else None
            self.modeling_widget.select_block(node)
        self.steps.show_items_of_current()

    def _select_step(self) -> None:
        """Mark the page that is shown, or the block that is selected on the canvas."""
        name = self.page_name()
        chosen = item = self._step_items[name]
        node = self.modeling_widget.selected_block() if name == MODEL else None
        if node is not None:
            chosen = next((item.child(row) for row in range(item.childCount())
                           if self.steps.key_of(item.child(row)) == _block_key(node)), item)
        with QtCore.QSignalBlocker(self.steps):
            self.steps.setCurrentItem(chosen)
        self.steps.show_items_of_current()

    def _refresh_steps(self) -> None:
        """Name the blocks and say how far every page is."""
        blocks = self.modeling_widget.blocks()
        item = self._step_items[MODEL]
        keys = [_block_key(node) for node in blocks]
        if keys != [self.steps.key_of(item.child(row)) for row in range(item.childCount() - 1)]:
            with QtCore.QSignalBlocker(self.steps):
                item.takeChildren()
                for node, key in zip(blocks, keys):
                    self.steps.add_item(item, node.name(), key)
                self.steps.add_action_row(item, tr("+ Add block"), "block")
            self._select_step()
        for row, node in enumerate(blocks):
            self.steps.update_item(item.child(row), node.name())
        for name in self._pages:
            self._refresh_step(name)

    def _refresh_step(self, name: str) -> None:
        if name == MODEL:
            status = self._model_status()
        else:
            status = self._pages[name].step_status()
            if name in _ANALYSES and status.state == "done" and not self._model_is_current:
                status = StepStatus("attention", tr("Model changed, run again"))
        self.steps.update_step(self._step_items[name], state=status.state, summary=status.summary)

    def _model_status(self) -> StepStatus:
        report = self.modeling_widget.report
        blocks = self.modeling_widget.blocks()
        if report is None or not blocks:
            return StepStatus("todo", tr("No blocks yet"))
        if report.errors:
            return StepStatus("attention", _things_to_fix(len(report.errors)))
        return StepStatus("done", tr_n("{count} block", "{count} blocks", len(blocks)))

    # ======================================================================
    # Model state
    # ======================================================================
    def _on_model_changed(self) -> None:
        """The blocks changed, or the model that the analyses use did."""
        self._model_is_current = self.builder.is_current()
        self._refresh_steps()
        self._refresh_title()
        self._refresh_notice()
        report = self.modeling_widget.report
        errors = report.errors if report is not None else ()
        self.top_bar.set_attention(len(errors), "\n".join(str(tr_message(error)) for error in errors))
        inputs, outputs = self._interface()
        self.facts_label.setText(
            listed((_design_variables(len(inputs)), _quantities_of_interest(len(outputs))))
            if inputs or outputs else ""
        )
        self._sync_run()

    def _interface(self) -> tuple[set[str], set[str]]:
        """Names of the variables that enter and leave the whole product."""
        names: dict[type, set[str]] = {InputNode: set(), OutputNode: set()}
        for system in self.modeling_widget.system_manager.systems:
            for node in system["graph"].all_nodes():
                for kind, found in names.items():
                    if isinstance(node, kind):
                        found.add(str(node.get_property("var_name")))
        return names[InputNode] - names[OutputNode], names[OutputNode]

    def _refresh_notice(self) -> None:
        text = self._notice_text()
        self.model_notice.setText(text)
        self._notice_row.setVisible(bool(text))

    def _notice_text(self) -> str:
        """Why the analyses do not use the blocks as they are now, or nothing."""
        name, report = self.page_name(), self.modeling_widget.report
        if self.builder.running:
            return ""
        if report is None:
            return "" if name == MODEL else (
                tr("There are no blocks yet.") + ' <a href="model">' + tr("Open the model") + "</a>")
        if not self.project.may_run_code and not self._model_is_current:
            return (
                tr("This model comes from a file that was not made here. An analysis runs its "
                   "Python code, so start one only if you trust the author.")
            )
        if name not in _ANALYSES or self._model_is_current:
            return ""
        run = self._pages[name].control.run_action.text()
        if report.errors:
            text = tr_n("The model has {count} thing to fix before an analysis can run.",
                        "The model has {count} things to fix before an analysis can run.", len(report.errors))
        elif self.builder.error():
            text = tr("The model could not be started: {error}", error=escape(self.builder.error()))
        elif self.sol_space_widget.problem is None:
            return tr("The model has not been started yet. {run} starts it.", run=run)
        else:
            return tr("The model changed. {run} uses the changes.", run=run)
        return text + ' <a href="model">' + tr("Open the model") + "</a>"

    def _on_systems_replaced(self, trusted: bool) -> None:
        """Other systems were opened: nothing that was computed belongs to them."""
        self.sol_space_widget.forget_problem()
        self.share_problem()
        self.surrogate_widget.forget_data()
        self.builder.forget()
        self.project.start_from_loaded_systems(trusted)
        self.modeling_widget.refresh_model()
        self.open_page(MODEL)

    # ======================================================================
    # Run
    # ======================================================================
    def _shown_control(self) -> RunControl | None:
        """The run in the top bar: the one of this page, or on the model whatever runs."""
        name = self.page_name()
        if name != MODEL:
            return self._pages[name].control
        controls = (page.control for other, page in self._pages.items() if other != MODEL)
        return next((control for control in controls if control.running), None)

    def run(self) -> None:
        """Run what this page is for; the model asks which analysis."""
        enter_typed_value()
        name = self.page_name()
        if name == MODEL:
            self.top_bar.open_run_menu()
        elif name == SURROGATES:
            self.project.may_run_code = True
            self.surrogate_widget.control.run_action.trigger()
        else:
            self.run_analysis(name)

    def run_analysis(self, name: str) -> None:
        """Open an analysis and run it with the blocks as they are now."""
        self.open_page(name, start_model=False)
        self.builder.ensure(asked=True, then=lambda: self._start(name))

    def evaluate_design(self) -> None:
        """Calculate the design that is typed beside the model."""
        self.open_page(MODEL)
        self.frame.show_settings(True)
        self.modeling_widget.show_design()
        self.builder.ensure(asked=True, then=self.modeling_widget.design.start)

    def _start(self, name: str) -> None:
        self._refresh_page(name)
        control = self._pages[name].control
        if control.run_action.isEnabled():
            control.run_action.trigger()
        elif control.blocker:
            self.statusBar().showMessage(control.blocker, 8000)

    def _stop(self) -> None:
        control = self._shown_control()
        if control is not None:
            control.stop_action.trigger()

    def _on_run_changed(self, name: str) -> None:
        self._refresh_step(name)
        self._sync_run()

    def _sync_run(self) -> None:
        """Let the top bar show the run of this page."""
        control = self._shown_control()
        text, tip, blocker, running = _RUN_ANALYSIS, tr("Choose which analysis to run"), "", False
        if control is not None:
            running = control.running
            if self.page_name() != MODEL:
                text, tip = control.run_action.text(), control.tip
                # Running starts the model if that is all that is missing.
                blocker = "" if control.needs_model else control.blocker
        if self.modeling_widget.report is None:
            blocker = tr("Add blocks to the model first.")
        self.run_action.setText(text)
        self.run_action.setStatusTip(blocker or tip)
        self.run_action.setEnabled(not (blocker or self.builder.running or running))
        self.stop_action.setEnabled(control is not None and control.stop_action.isEnabled())
        if running:
            self.top_bar.set_progress(control.text, control.value, control.maximum)
        elif self.builder.running:
            self.top_bar.set_progress(tr("Starting the model\u2026"))
        else:
            self.top_bar.clear_progress()

    def picture(self) -> QtGui.QImage | None:
        return self.modeling_widget.picture()

    def active_tasks(self) -> list[str]:
        """What is computed right now, in words for a sentence."""
        tasks = [text for name, text in (
            (SPACE, tr("the solution space")),
            (OPTIMIZATION, tr("the optimization")),
            (SENSITIVITY, tr("the sensitivity analysis")),
            (SURROGATES, tr("the surrogate training")),
        ) if self._pages[name].control.running]
        if not tasks and self.sol_space_widget.has_active_background_tasks():
            tasks.append(tr("the solution space plots"))
        if self.builder.running:
            tasks.append(tr("starting the model"))
        if self.modeling_widget.design.running:
            tasks.append(tr("the single design"))
        return tasks

    def require_idle(self, action: str) -> bool:
        """Whether nothing is computed; otherwise say what *action* has to wait for."""
        return require_idle(self, [self], action)

    def stop_tasks(self) -> None:
        for name, page in self._pages.items():
            if name != MODEL and page.control.stop_action.isEnabled():
                page.control.stop_action.trigger()

    # ======================================================================
    # Title and search
    # ======================================================================
    def _refresh_title(self) -> None:
        manager = self.modeling_widget.system_manager
        names = manager.system_names()
        kind = tr("System model")
        if len(names) > 1:
            current = manager.current_system_name()
            kind = _place_of_system(current, names) if current in names else kind
        self.top_bar.title.set_title(tr_name(manager.product_name.text().strip() or "Product"), kind)

    def _fill_title_menu(self) -> None:
        """The systems of the product."""
        menu, manager = self.title_menu, self.modeling_widget.system_manager
        menu.clear()
        for name in manager.system_names():
            entry = menu.addAction(tr_name(name), lambda name=name: self._open_system(name))
            entry.setCheckable(True)
            entry.setChecked(name == manager.current_system_name())
        if manager.systems:
            menu.addSeparator()
        menu.addAction(tr("Add a system\u2026"), lambda: (self.open_page(MODEL), manager.add_system()))
        if manager.systems:
            menu.addAction(tr("Rename this system\u2026"), manager.rename_system)
            menu.addAction(tr("Remove this system\u2026"), manager.remove_system)
        if len(manager.systems) > 1:
            menu.addAction(tr("How the systems connect\u2026"), self.modeling_widget.show_connections)

    def _open_system(self, name: str) -> None:
        self.open_page(MODEL)
        self.modeling_widget.system_manager.graph_for_system(name)

    def open_command_palette(self) -> None:
        CommandPalette(self.commands(), self).show_below(self.top_bar.search)

    def commands(self) -> Iterator[Command]:
        """Everything that the search can open or run, the nearest first."""
        for name, title in _TITLES.items():
            yield Command(title, tr_c("workspace", "Step"), lambda name=name: self.open_page(name))
        for node in self.modeling_widget.blocks():
            yield Command(node.name(), tr("{kind} block", kind=node.KIND),
                          lambda block=node.id: self._follow_step(MODEL, block))
        if self.page_name() == MODEL and self.run_action.isEnabled():
            yield from menu_commands(self.analysis_menu, _RUN_ANALYSIS)
        elif self.run_action.isEnabled():
            yield Command(self.run_action.text(), "", self.run, "F5")
        for action in (self.stop_action, self.undo_action, self.redo_action):
            if action.isEnabled() and action.isVisible():
                yield Command(action.text(), "", action.trigger,
                              action.shortcut().toString(QtGui.QKeySequence.NativeText))
        canvas = self.modeling_widget.commands
        for action in (*self.add_menu.actions(), canvas.tidy_up, canvas.fit, canvas.as_blocks, canvas.as_text):
            if action.isVisible():
                yield Command(action.property("command"), tr("Model"),
                              lambda action=action: (self.open_page(MODEL), action.trigger()))
        yield from menu_commands(self.top_bar.menu)
        for name, page in self._pages.items():
            def show(name=name) -> None:
                self.open_page(name)

            yield from panel_commands(page.settings_panel, _TITLES[name], show)
            if name != MODEL:
                yield from panel_commands(page, _TITLES[name], show)
        yield from menu_commands(self.title_menu, tr("Systems"))

    # ======================================================================
    # Project
    # ======================================================================
    def _may_replace_systems(self) -> bool:
        return self.require_idle(tr("opening another model")) and self.project.confirm_discard(self.name)

    def choose_example(self) -> None:
        """Let the person pick one of the bundled system models."""
        from pylcss.user_interface.example_browser import choose_bundled_example

        path = choose_bundled_example("modeling", self)
        if path is not None:
            self.open_example(path)

    def open_example(self, path) -> None:
        """Open an example as a project of its own, which saving never writes back."""
        if require_idle(self, self.neighbours(), tr("opening an example")) and self.project.new():
            self.modeling_widget.open_example(path)

    def project_opened(self) -> None:
        self.builder.follow_loaded_problem()
        self.modeling_widget.refresh_model()
        self._refresh_page(self.page_name())
        self.open_page(self.page_name())

    def shut_down(self) -> None:
        logging.getLogger(_SURROGATE_RANGE_LOGGER).removeHandler(self._warning_relay)


def _block_key(node) -> str:
    return f"{MODEL}:{node.id}"


def _place_of_system(name: str, names: list[str]) -> str:
    return tr("{system} ({number} of {count})", system=tr_name(name), number=names.index(name) + 1, count=len(names))


def _design_variables(number: int) -> str:
    return tr_n("{count} design variable", "{count} design variables", number)


def _quantities_of_interest(number: int) -> str:
    return tr_n("{count} quantity of interest", "{count} quantities of interest", number)


def _things_to_fix(number: int) -> str:
    return tr_n("{count} thing to fix", "{count} things to fix", number)
