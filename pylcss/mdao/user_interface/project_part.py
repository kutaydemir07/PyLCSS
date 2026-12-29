# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""What the MDAO window saves in a project, and how it shows an opened one."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6 import QtWidgets

from pylcss.io_manager.project_io import load_json_object
from pylcss.mdao.system_modeling.model import untrusted_surrogates
from pylcss.mdao.system_modeling.text_parser import text_errors
from pylcss.mdao.trust import is_trusted, trust_file
from pylcss.project import ProjectError, ProjectSource, ProjectWriter
from pylcss.project.records import RecordError
from pylcss.translation import tr, tr_message
from pylcss.user_interface.project_session import MDAO, MODEL_ITEM, ProjectItem

if TYPE_CHECKING:
    from pylcss.user_interface.project_session import ProjectSession

logger = logging.getLogger(__name__)

__all__ = ["MdaoPart", "approve_surrogates", "model_state"]

_SYSTEMS_NAME = "systems.json"
_STATE_NAME = "solution_space.json"  # holds the model code that loading runs
_SETTINGS_NAMES = ("surrogate_settings.json", "optimization_setup.json", "sensitivity.json")
# Node entries that decide what a model computes; colors and sizes do not.
_NODE_KEYS = ("type_", "name", "disabled", "input_ports", "output_ports", "custom")
# Pickers that follow the model on their own; they are saved but are no change.
_PICKER_KEYS = ("target_node_index", "output_name")


def model_state(systems: Mapping[str, Any], *, layout: bool = False) -> str:
    """Identify the saved form of all systems, with node positions if ``layout``."""
    keys = (*_NODE_KEYS, "pos") if layout else _NODE_KEYS
    return _digest(
        [
            systems["product_name"],
            [
                [
                    system["name"],
                    {
                        name: {key: node.get(key) for key in keys}
                        for name, node in system["graph"].get("nodes", {}).items()
                    },
                    system["graph"].get("connections", []),
                    # Results do not depend on comments, but on a text that cannot be read.
                    *([system["text"]] if layout and "text" in system or text_errors(system.get("text")) else []),
                ]
                for system in systems["systems"]
            ],
        ]
    )


def approve_surrogates(
    parent: QtWidgets.QWidget, models: Sequence[Mapping[str, Any]]
) -> bool:
    """Ask once about surrogate files from elsewhere; ``False`` means refused."""
    paths = untrusted_surrogates(models)
    if not paths:
        return True
    answer = QtWidgets.QMessageBox.question(
        parent,
        tr("Open surrogates from another computer?"),
        tr("This model uses trained surrogates that were not made on this computer:") + "\n\n"
        + "\n".join(f"\u2022 {path.name}" for path in paths) + "\n\n"
        + tr("Opening such a file can run code. Use it only if you trust the person who made it."),
        QtWidgets.QMessageBox.StandardButton.Yes
        | QtWidgets.QMessageBox.StandardButton.No,
        QtWidgets.QMessageBox.StandardButton.No,
    )
    if answer != QtWidgets.QMessageBox.StandardButton.Yes:
        return False
    for path in paths:
        trust_file(path)
    return True


class MdaoPart:
    """The model, the settings, and the results of the MDAO window."""

    def __init__(self, window: Any, session: ProjectSession) -> None:
        self._window = window
        self._session = session
        self._folder: Path | None = None  # what read() found
        self._code = ""
        # Name in the list of saved things -> what identifies the result on display.
        self._results: dict[str, Callable[[], tuple]] = {
            "Solution space": window.sol_space_widget.result_identity,
            "Product family": window.sol_space_widget.family_identity,
            "Optimization": window.optimization_widget.result_identity,
            "Sensitivity": window.sensitivity_widget.result_identity,
            "Surrogate": window.surrogate_widget.result_identity,
        }
        self._lost: set[str] = set()  # results that could not be written
        self._is_stored = False  # in a project or an older project folder
        self.mark_saved()

    def _pages(self) -> dict[str, QtWidgets.QWidget]:
        """The pages after the model, in the order they have to be loaded."""
        window = self._window
        return {
            "Surrogate": window.surrogate_widget,
            "Solution space": window.sol_space_widget,
            "Optimization": window.optimization_widget,
            "Sensitivity": window.sensitivity_widget,
        }

    # --- unsaved changes ----------------------------------------------------------------

    def _state(self) -> str:
        settings = [page.project_data() for page in self._pages().values()]
        for page in settings:
            for key in _PICKER_KEYS:
                page.pop(key, None)
        systems = model_state(self._window.modeling_widget.project_data(), layout=True)
        return _digest([systems, settings])

    def mark_saved(self) -> None:
        self._saved_state = self._state()
        self._saved_results = {
            name: identity() for name, identity in self._results.items() if name not in self._lost
        }

    def _result_states(self) -> dict[str, str]:
        states = {}
        for name, identity in self._results.items():
            now = identity()
            saved = _same(now, self._saved_results.get(name, ()))
            states[name] = ("saved" if saved else "unsaved") if now else "none"
        return states

    def is_modified(self) -> bool:
        return "unsaved" in self._result_states().values() or self._state() != self._saved_state

    def status(self) -> list[ProjectItem]:
        if not self._window.modeling_widget.has_blocks():
            return []
        stored = self._is_stored and self._state() == self._saved_state
        return [
            ProjectItem(MDAO, MODEL_ITEM, "saved" if stored else "unsaved"),
            *(ProjectItem(MDAO, name, state) for name, state in self._result_states().items()),
        ]

    # --- open ---------------------------------------------------------------------------

    def read(self, source: ProjectSource) -> list[str]:
        self._folder, self._code = source.mdao_folder, ""
        if self._folder is None:
            return []
        try:
            for name in (_SYSTEMS_NAME, *_SETTINGS_NAMES):
                if (self._folder / name).is_file() or name == _SYSTEMS_NAME:
                    load_json_object(self._folder / name)
            state = self._folder / _STATE_NAME
            if state.is_file():
                self._code = str(load_json_object(state).get("code") or "")
        except (OSError, ValueError) as exc:
            raise ProjectError(f"The MDAO model cannot be read: {exc}") from exc
        if not self._code or is_trusted(self._folder / _STATE_NAME):
            return []
        return [tr("the functions of the MDAO model")]

    def show(self, run_code: bool) -> tuple[list[str], list[str]]:
        window, folder = self._window, self._folder
        self._lost.clear()
        self._is_stored = folder is not None
        if folder is None:
            manager = window.modeling_widget.system_manager
            manager.replace_systems([])
            manager.product_name.setText(tr("Product"))
            window.sol_space_widget.forget_problem()
            self._forget_results()
            window.builder.forget()
            self._session.may_run_code = True
            return [], []

        try:
            window.modeling_widget.load_from_folder(folder)
        except Exception as exc:
            logger.exception("The systems of the project could not be loaded")
            raise ProjectError(f"The MDAO systems cannot be read:\n{exc}") from exc
        if run_code and self._code and not is_trusted(folder / _STATE_NAME):
            self._trust(folder)  # approved just now
        # The systems can hold other code than the one that was approved earlier.
        self._session.may_run_code = run_code and is_trusted(folder / _SYSTEMS_NAME)
        self._forget_results()

        def load_solution_space(path: Path) -> list[str]:
            if run_code and self._code:
                approve_surrogates(window, [{"code": self._code}])
            try:
                return window.sol_space_widget.load_from_folder(path, run_code=run_code)
            finally:
                window.share_problem()

        notes: list[str] = []
        unreadable: list[str] = []
        pages = self._pages()
        loads = [page.load_from_folder for page in pages.values()]
        loads[list(pages).index("Solution space")] = load_solution_space
        # The results come last, because they belong to the problem and its settings.
        loads += [page.load_result for page in pages.values()]
        for load in loads:
            try:
                notes += load(folder) or []
            except Exception as exc:
                logger.exception("A part of the project could not be loaded")
                unreadable.append(str(exc))
        return notes, unreadable

    def start_unsaved(self) -> None:
        """An example or a systems file replaced the model; it is in no project yet."""
        self._is_stored = False
        self._forget_results()
        self.mark_saved()

    def _forget_results(self) -> None:
        self._window.share_problem()
        self._window.surrogate_widget.forget_data()
        self._window.sensitivity_widget.forget_results()

    @staticmethod
    def _trust(folder: Path) -> None:
        for name in (_STATE_NAME, _SYSTEMS_NAME):
            if (folder / name).is_file():
                trust_file(folder / name)

    # --- save ---------------------------------------------------------------------------

    def write(self, writer: ProjectWriter) -> list[str]:
        self._lost.clear()
        self._window.modeling_widget.finish_typing()
        if not self._window.modeling_widget.has_blocks():
            return []  # a project with studies alone
        folder = writer.mdao_folder
        self._window.modeling_widget.save_to_folder(folder)
        notes: list[str] = []
        for name, page in self._pages().items():
            notes += page.save_to_folder(folder) or []
            try:
                page.save_result(folder)
            except RecordError as exc:
                logger.exception("A result could not be saved")
                self._lost.add(name)
                notes.append(tr("The result of {name} could not be saved: {exc}",
                                name=name, exc=tr_message(exc)))
        writer.manifest.mdao_results = [
            name for name, identity in self._results.items() if identity() and name not in self._lost
        ]
        return notes

    def saved(self, source: ProjectSource) -> list[str]:
        if self._session.may_run_code and source.mdao_folder is not None:
            self._trust(source.mdao_folder)
        self._is_stored = source.mdao_folder is not None
        self.mark_saved()
        return []

    def suggested_name(self) -> str:
        modeling = self._window.modeling_widget
        return modeling.system_manager.product_name.text().strip() if modeling.has_blocks() else ""


def _same(first: tuple, second: tuple) -> bool:
    """Whether two results are the same objects, with the same box if it was edited."""
    return len(first) == len(second) and all(
        a is b or isinstance(a, bytes) and a == b for a, b in zip(first, second)
    )


def _digest(data: Any) -> str:
    text = json.dumps(data, sort_keys=True, default=repr)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
