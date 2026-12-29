# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The model page: a system as blocks or as text, and the settings of what is selected."""

import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.mdao.system_modeling.compilation import (
    ModelCompilationError,
    compile_systems,
)
from pylcss.mdao.system_modeling.connections import connect_systems
from pylcss.mdao.system_modeling.findings import ValidationReport
from pylcss.mdao.system_modeling.text_parser import text_errors
from pylcss.mdao.system_modeling.validation import validate_systems
from pylcss.mdao.trust import is_trusted, trust_file
from pylcss.translation import stored, tr, tr_message
from pylcss.user_interface.common.empty_state import EmptyStateOverlay
from pylcss.user_interface.common.ui_kit import SegmentedControl, field_hint

from .block_settings import BlockSettings
from .connections_dialog import ConnectionsDialog
from .design_panel import value_text
from .function_editor import FunctionEditor
from .model_commands import ModelCommands
from .model_settings import ModelSettings
from .nodes import CustomBlockNode, InputNode, IntermediateNode, OutputNode
from .system_manager import SystemManager
from .systems_file import (
    choose_systems_file,
    load_graph_from_file,
    open_graph,
    project_data,
    save_graph,
    save_graph_to_file,
)
from .text_view import TextView

__all__ = ["ModelingWidget"]


class ModelingWidget(QtWidgets.QWidget):
    """Edit the systems of a product as blocks that are wired together, or as text.

    The page itself holds the canvas or the text, the switch between them and the row
    of block tools. ``settings_panel`` belongs in the column at the right of the window;
    it shows the selected block, or the model while none is selected. In the text the
    block at the cursor is the selected one.
    """

    model_changed = QtCore.Signal()  # shortly after any change of the systems
    selection_changed = QtCore.Signal()
    systems_replaced = QtCore.Signal(bool)  # by others; whether their code may run unasked
    surrogate_requested = QtCore.Signal(object)  # for this function block
    example_requested = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        # Asked before other systems replace the current ones; False keeps them.
        self.may_replace_systems: Callable[[], bool] = lambda: True
        # Whether the person made or approved the code of the current systems.
        self.may_trust_systems: Callable[[], bool] = lambda: True
        self.current_graph = None
        self.report: ValidationReport | None = None
        self._undo_stack_connections: list[QtCore.QMetaObject.Connection] = []
        self._shown_graphs: weakref.WeakSet = weakref.WeakSet()

        self._change_timer = QtCore.QTimer(self)
        self._change_timer.setSingleShot(True)
        self._change_timer.setInterval(150)
        self._change_timer.timeout.connect(self.refresh_model)
        self._selection_timer = QtCore.QTimer(self)
        self._selection_timer.setSingleShot(True)
        self._selection_timer.setInterval(0)
        self._selection_timer.timeout.connect(self._show_selection)

        self.system_manager = SystemManager(self)
        self.system_manager.system_selected.connect(self.on_system_selected)
        self.system_manager.system_added.connect(self.setup_new_graph)
        self.system_manager.systems_changed.connect(self._change_timer.start)
        self.system_manager.product_name.textChanged.connect(self._change_timer.start)

        self.model_settings = ModelSettings(self.system_manager)
        self.model_settings.connections_requested.connect(self.show_connections)
        self.model_settings.block_requested.connect(self._show_block_of)
        self.design = self.model_settings.design
        self.design.changed.connect(self._show_values)
        self.block_settings = BlockSettings()
        self.block_settings.edit_function.connect(self.edit_function)
        self.block_settings.train_surrogate.connect(self.surrogate_requested)
        self.block_settings.delete_requested.connect(self.delete_current)
        self.block_settings.entered.connect(self._focus_model)
        self.settings_panel = QtWidgets.QStackedWidget()
        self.settings_panel.addWidget(self.model_settings)
        self.settings_panel.addWidget(self.block_settings)

        self.text_view = TextView(self._start_system)
        self.text_view.written.connect(self._change_timer.start)
        self.text_view.block_chosen.connect(self._select_on_canvas)
        document = self.text_view.editor.document()
        document.undoAvailable.connect(self.update_undo_redo_actions)
        document.redoAvailable.connect(self.update_undo_redo_actions)

        self.commands = ModelCommands(self, self.system_manager.graph_area)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._build_view_row())
        self.views = QtWidgets.QStackedWidget()
        self.views.addWidget(self.system_manager.graph_area)
        self.views.addWidget(self.text_view)
        layout.addWidget(self.views, 1)
        layout.addWidget(self.commands.tool_row())
        self.system_manager.graph_area.installEventFilter(self)
        self._first_step = EmptyStateOverlay(
            self.system_manager.graph_area,
            tr("Add a design variable, a function and a quantity of interest, then drag from port to port.")
            + '<br><br><a href="examples">' + tr("Open an example") + "</a>",
            lambda: self.current_graph is None or not self.current_graph.model.nodes,
            lambda _link: self.example_requested.emit(),
        )
        self.update_undo_redo_actions()
        self.on_system_selected()

    def _build_view_row(self) -> QtWidgets.QWidget:
        """The switch between the two views of the system, and what arranges the blocks."""
        self.view_switch = SegmentedControl([tr("Blocks"), tr("Text")])
        self.view_switch.setAccessibleName(tr("Show the system as"))
        self.view_switch.set_index(0)
        self.view_switch.index_changed.connect(lambda index: self.show_as_text(index == 1))
        self._text_rule = field_hint(tr("Variables with the same name are connected."))
        self._text_rule.hide()
        row = QtWidgets.QWidget()
        inner = QtWidgets.QHBoxLayout(row)
        inner.setContentsMargins(12, 10, 12, 10)
        inner.setSpacing(12)
        inner.addWidget(self.view_switch)
        inner.addWidget(self._text_rule, 1)
        inner.addStretch()
        arranging = self.commands.buttons(self.commands.tidy_up, self.commands.fit)
        policy = arranging.sizePolicy()
        policy.setRetainSizeWhenHidden(True)  # the switch stays where it is
        arranging.setSizePolicy(policy)
        inner.addWidget(arranging)
        return row

    def show_theme(self) -> None:
        """Repaint every canvas, including those of hidden systems."""
        for system in self.system_manager.systems:
            system["graph"].show_theme()
        self.text_view.show_theme()

    # -- blocks or text --------------------------------------------------------
    def shows_text(self) -> bool:
        return self.views.currentWidget() is self.text_view

    def show_as_text(self, as_text: bool) -> None:
        """Show the system as text or as blocks; a text with errors has to be fixed first."""
        if as_text != self.shows_text() and (as_text or self._may_leave_text()):
            if as_text:
                self.text_view.show_system(self.system_manager.current_system())
            else:
                self.text_view.finish_step()
            self.views.setCurrentWidget(self.text_view if as_text else self.system_manager.graph_area)
            self.commands.follow_view(as_text=as_text)
            self._text_rule.setVisible(as_text)
            self.update_undo_redo_actions()
            node = self.selected_block()
            if as_text:
                self.text_view.editor.setFocus()
                if node is not None:
                    self.text_view.go_to(node)
            else:
                self.current_graph is None or self.fit_to_view()
            self.refresh_model()
        self.view_switch.set_index(int(self.shows_text()))

    def _may_leave_text(self) -> bool:
        """Whether the blocks can show what the text says, or the person gives up on it."""
        self.text_view.commit()
        system = self.text_view.system
        errors = text_errors(system.get("text")) if system is not None else ()
        if not errors:
            return True
        box = QtWidgets.QMessageBox
        answer = box.question(
            self,
            tr("The text has errors"),
            tr("Line {line}: {problem}", line=errors[0].line, problem=tr_message(errors[0].message)) + "\n\n"
            + tr("The blocks cannot show this text. Discard all changes since the text was last without errors?"),
            box.StandardButton.Discard | box.StandardButton.Cancel,
            box.StandardButton.Cancel,
        )
        if answer != box.StandardButton.Discard:
            return False
        self.text_view.forget_errors()
        return True

    def _start_system(self) -> None:
        self.system_manager.create_named_system(stored("System"))

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Other pages use the blocks, so they must be up to date."""
        super().hideEvent(event)
        if self.shows_text():
            self.text_view.finish_step()

    # -- changes ---------------------------------------------------------------
    def _note_change(self, *_args) -> None:
        self._change_timer.start()

    def refresh_model(self) -> None:
        """Bring the cards, the settings and the checks in line with the systems."""
        self._change_timer.stop()
        if self.shows_text():
            self.text_view.follow()
            self._change_timer.stop()
        if self.current_graph is not None:
            for node in self.current_graph.all_nodes():
                node.refresh_card()
        self.report = validate_systems(self.system_manager.systems) if self.has_blocks() else None
        self.model_settings.show_report(self.report)
        self.block_settings.refresh()
        self.design.follow(self.system_manager.systems if self.report is not None and self.report.is_valid else [])
        self.model_changed.emit()

    def has_blocks(self) -> bool:
        """Whether there is anything to analyze, or a text that has no blocks yet."""
        return any(system["graph"].all_nodes() or system.get("text", "").strip()
                   for system in self.system_manager.systems)

    def blocks(self) -> list[Any]:
        """Blocks of the current system: inputs, functions, then outputs, from the top."""
        return self.current_graph.blocks() if self.current_graph is not None else []

    def picture(self) -> QtGui.QImage | None:
        """The blocks and wires of the current system."""
        return self.current_graph.picture() if self.blocks() else None

    def update_undo_redo_actions(self, _available: bool = False) -> None:
        """Let undo and redo follow the canvas or the text that is shown."""
        for connection in self._undo_stack_connections:
            QtCore.QObject.disconnect(connection)
        self._undo_stack_connections = []
        if self.shows_text():
            document = self.text_view.editor.document()
            self.commands.undo.setEnabled(document.isUndoAvailable())
            self.commands.redo.setEnabled(document.isRedoAvailable())
            return
        stack = self.current_graph.undo_stack() if self.current_graph is not None else None
        if stack is not None:
            self._undo_stack_connections = [
                stack.canUndoChanged.connect(self.commands.undo.setEnabled),
                stack.canRedoChanged.connect(self.commands.redo.setEnabled),
            ]
        self.commands.undo.setEnabled(stack is not None and stack.canUndo())
        self.commands.redo.setEnabled(stack is not None and stack.canRedo())

    def undo(self) -> None:
        """Undo the last action in the current system."""
        if self.shows_text():
            self.text_view.editor.undo()
        elif self.current_graph is not None:
            self.current_graph.undo_stack().undo()

    def redo(self) -> None:
        """Redo the last undone action in the current system."""
        if self.shows_text():
            self.text_view.editor.redo()
        elif self.current_graph is not None:
            self.current_graph.undo_stack().redo()

    # -- selection -------------------------------------------------------------
    def selected_block(self) -> Any | None:
        """The selected block, if exactly one is selected."""
        nodes = self.current_graph.selected_nodes() if self.current_graph is not None else []
        return nodes[0] if len(nodes) == 1 else None

    def select_block(self, node: Any | None) -> None:
        """Select one block, or none, and bring it into view."""
        if self.shows_text() and self.text_view.has_errors():
            self.text_view.go_to_problem()  # the blocks are not what the text says
            return
        self._select_on_canvas(node)
        if node is None or self.current_graph is None:
            return
        if self.shows_text():
            self.text_view.go_to(node)
            return
        self.current_graph.show_block(node)

    def _show_block_of(self, system: str, block: str) -> None:
        """Go to the block of a check."""
        if system:
            self.system_manager.graph_for_system(system)
        if self.current_graph is not None:
            self.select_block(self.current_graph.get_node_by_id(block))

    def _show_values(self) -> None:
        """Print the values of the evaluated design on the cards."""
        values, systems = self.design.values(), self.system_manager.systems
        for system in systems:
            place = f"{system['name']}: " if len(systems) > 1 else ""
            for node in system["graph"].all_nodes():
                name = node.variable_name()
                value = values.get(f"{place}{name}") or values.get(name)
                if value is None:
                    node.show_value()
                else:
                    node.show_value(value_text(value, node.get_property("unit")), is_kept=value.is_kept)

    def _select_on_canvas(self, node: Any | None) -> None:
        if self.current_graph is None:
            return
        for other in self.current_graph.selected_nodes():
            if other is not node:  # a selection is no step to undo
                other.set_property("selected", False, push_undo=False)
        if node is not None:
            node.set_property("selected", True, push_undo=False)
        self._show_selection()

    def _focus_model(self) -> None:
        """Let the keys work on the blocks or the text again."""
        if self.shows_text():
            self.text_view.editor.setFocus()
        elif self.current_graph is not None:
            self.current_graph.viewer().setFocus()

    def _show_selection(self) -> None:
        self._selection_timer.stop()
        node = self.selected_block()
        if node is None:
            self.block_settings.clear_block()
            self.settings_panel.setCurrentWidget(self.model_settings)
        else:
            self.block_settings.show_block(node)
            self.settings_panel.setCurrentWidget(self.block_settings)
        self.selection_changed.emit()

    # -- systems ---------------------------------------------------------------
    def on_system_selected(self) -> None:
        """Show another system, with its own undo history."""
        self.current_graph = self.system_manager.current_graph
        self._show_text_of_system()
        self.update_undo_redo_actions()
        self._selection_timer.start()
        self._change_timer.start()
        if self.current_graph is not None and self.current_graph not in self._shown_graphs:
            self._shown_graphs.add(self.current_graph)
            if self.current_graph.all_nodes():
                QtCore.QTimer.singleShot(0, self, self.fit_to_view)

    def _show_text_of_system(self) -> None:
        """Let the text view follow; a text with errors can only be shown there."""
        system, shown = self.system_manager.current_system(), self.text_view.system
        if shown is not None and not any(shown is known for known in self.system_manager.systems):
            self.text_view.close_system()
        if self.shows_text():
            self.text_view.finish_step()
            self.text_view.show_system(system)
        elif system is not None and text_errors(system.get("text")):
            self.show_as_text(True)

    def setup_new_graph(self, graph) -> None:
        """Connect the signals of a new graph."""
        graph.node_double_clicked.connect(self.on_node_double_clicked)
        graph.property_changed.connect(self._note_change)
        graph.port_disconnected.connect(self._note_change)
        graph.undo_stack().indexChanged.connect(self._note_change)
        graph.scene().selectionChanged.connect(self._selection_timer.start)
        self.commands.fill_context_menu(graph)

    # -- blocks ----------------------------------------------------------------
    def delete_current(self) -> None:
        if self.current_graph is not None:
            self.current_graph.delete_nodes(self.current_graph.selected_nodes())

    def copy(self) -> None:
        if self.current_graph is not None and self.current_graph.selected_nodes():
            self.current_graph.copy_selected()

    def cut(self) -> None:
        self.copy()
        self.delete_current()

    def paste(self) -> None:
        """Paste blocks, also those of another system or window."""
        if not self.system_manager.systems:
            self._start_system()
        self.current_graph.paste()
        self._show_selection()

    def select_all(self) -> None:
        for node in self.blocks():  # a selection is no step to undo
            node.set_property("selected", True, push_undo=False)

    def add_block(self, node_class) -> None:
        """Add a block to the shown system; the first one also starts a system."""
        if self.shows_text():
            self.text_view.commit()
            if self.text_view.has_errors():
                self.text_view.go_to_problem()
                return
        if not self.system_manager.systems:
            self._start_system()
        node = self.current_graph.add_block(node_class)
        if self.shows_text():
            self.refresh_model()
            self.text_view.go_to(node, select_name=True)
        else:
            self.select_block(node)
            self.block_settings.edit_name()

    def add_input_node(self) -> None:
        self.add_block(InputNode)

    def add_intermediate_node(self) -> None:
        self.add_block(IntermediateNode)

    def add_output_node(self) -> None:
        self.add_block(OutputNode)

    def add_function_node(self) -> None:
        self.add_block(CustomBlockNode)

    def tidy_up(self) -> None:
        """Arrange the blocks in columns from the inputs to the outputs."""
        if self.current_graph is not None:
            self.current_graph.tidy_up()
            self.current_graph.fit()

    def fit_to_view(self) -> None:
        if self.current_graph is not None:
            self.current_graph.fit()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        """Keep a fitted model fitted while the window changes its size."""
        if event.type() in (QtCore.QEvent.Resize, QtCore.QEvent.Show) and self.current_graph is not None:
            QtCore.QTimer.singleShot(0, self.current_graph, self.current_graph.fit_again)
        return False

    def edit_function(self, node) -> None:
        """Open the code and the ports of a function."""
        FunctionEditor(node, self).exec()

    def on_node_double_clicked(self, node) -> None:
        if isinstance(node, CustomBlockNode):
            self.edit_function(node)

    # -- systems files ---------------------------------------------------------
    def save_graph(self) -> None:
        path = save_graph(self)
        if path is not None and self.may_trust_systems():
            trust_file(path)

    def new_model(self) -> None:
        """Start again with an empty model."""
        if self.may_replace_systems():
            self.system_manager.replace_systems([])
            self.system_manager.product_name.setText(tr("Product"))
            self.systems_replaced.emit(True)

    def load_graph(self) -> None:
        """Open a systems file that the person picks; asks first if it holds foreign code."""
        path = choose_systems_file(self) if self.may_replace_systems() else None
        if path is None:
            return
        known = is_trusted(path)
        run_code = open_graph(self, path, trusted=known)
        if run_code is None:
            return
        if run_code and not known:
            trust_file(path)  # approved just now
        self._show_new_systems(trusted=run_code)

    def open_example(self, path) -> None:
        if self.may_replace_systems() and open_graph(self, path):
            self._show_new_systems(trusted=True)

    def _show_new_systems(self, *, trusted: bool) -> None:
        self.systems_replaced.emit(trusted)
        self.fit_to_view()
        self._focus_model()

    def show_connections(self) -> None:
        """Show which variables the systems share."""
        try:
            connections = connect_systems(compile_systems(self.system_manager.systems))
        except (ModelCompilationError, ValueError):
            self.show_checks()  # they say what is wrong
            return
        ConnectionsDialog(connections, self).exec()

    # -- for the other parts of the window ---------------------------------------
    def show_checks(self) -> None:
        """List beside the canvas what stops an analysis, and the notes on units."""
        self.refresh_model()
        self.select_block(None)
        self.model_settings.reveal(self.model_settings.checks, self.model_settings.notes_section)

    def show_design(self) -> None:
        """Show the values of a single design beside the model."""
        self.select_block(None)
        self.model_settings.reveal(self.model_settings.single_design)

    def project_data(self) -> dict[str, Any]:
        """Return everything that belongs to this page in a saved project."""
        data = project_data(self)
        typed = self.text_view.unfinished_text()
        if typed is not None:  # already a change to save, but not blocks yet
            if not data["systems"]:
                data["systems"].append({"name": stored("System"), "graph": {}})
            data["systems"][self.system_manager.systems_list.currentRow()]["text"] = typed
        return data

    def finish_typing(self) -> None:
        """Turn text into blocks now, because something is about to use them."""
        if self.shows_text():
            self.text_view.commit()

    def save_to_folder(self, folder_path: str | Path) -> None:
        """Save all systems into a project folder."""
        save_graph_to_file(self, Path(folder_path) / "systems.json")

    def load_from_folder(self, folder_path: str | Path) -> None:
        """Replace all systems with those of a project folder."""
        load_graph_from_file(self, Path(folder_path) / "systems.json")
