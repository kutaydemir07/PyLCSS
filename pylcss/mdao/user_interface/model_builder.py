# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Start the model from its blocks whenever an analysis needs it."""

from __future__ import annotations

from collections.abc import Callable
import logging
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.mdao.system_modeling.compilation import ModelCompilationError, compile_systems
from pylcss.mdao.system_modeling.model import SystemModel
from pylcss.mdao.user_interface.project_part import approve_surrogates, model_state
from pylcss.translation import tr, tr_message

logger = logging.getLogger(__name__)

__all__ = ["ModelBuilder"]


class _BuildWorker(QtCore.QThread):
    """Import and merge the generated source of the systems outside the GUI thread.

    Afterwards either ``model`` or ``error`` is set.
    """

    def __init__(self, models: list[Any], product_name: str) -> None:
        super().__init__()
        self._models = models
        self._product_name = product_name
        self.model: SystemModel | None = None
        self.error = ""

    def run(self) -> None:
        try:
            self.model = SystemModel.from_models(self._models, self._product_name)
        except Exception as exc:
            logger.exception("Could not start the system model")
            self.error = str(exc) or type(exc).__name__


class ModelBuilder(QtCore.QObject):
    """Keeps the problem of the analysis pages in line with the blocks.

    Starting a model runs the Python code of its functions. Opening an analysis
    page therefore starts only models that this person made or trusts; for others
    it takes the press of a run button (``asked``).
    """

    changed = QtCore.Signal()  # a start began, ended or failed

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self._window = window
        self._used_state: str | None = None  # of the systems in the current problem
        self._failed: tuple[str, str] | None = None  # state and reason of the last failure
        self._worker: _BuildWorker | None = None
        self._asked = False
        self._then: Callable[[], None] | None = None

    # -- state -----------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._worker is not None

    def is_current(self) -> bool:
        """Whether the analyses would use the blocks as they are now."""
        problem = self._window.sol_space_widget.problem
        return (
            problem is not None
            and problem.system_model is not None
            and self._used_state == self._state()
        )

    def error(self) -> str:
        """Why the blocks as they are now could not be started, or an empty string."""
        return self._failed[1] if self._failed is not None and self._failed[0] == self._state() else ""

    def follow_loaded_problem(self) -> None:
        """The problem was read from a project and belongs to its systems."""
        self._failed = None
        self._used_state = self._state() if self._window.sol_space_widget.problem is not None else None

    def forget(self) -> None:
        """Other systems replaced the ones that the problem was made of."""
        self._used_state = self._failed = None

    def _state(self) -> str:
        return model_state(self._window.modeling_widget.project_data())

    # -- start -----------------------------------------------------------------
    def ensure(self, *, asked: bool = False, then: Callable[[], None] | None = None) -> bool:
        """Start the model if its blocks changed, then call ``then``.

        ``asked`` says that the person wants a run now: the code may run, and what
        prevents it is shown. Otherwise nothing opens but a needed question.
        Returns ``False`` if the model cannot start.
        """
        window = self._window
        if self.running:
            self._asked |= asked
            self._then = then or self._then
            return True
        window.modeling_widget.finish_typing()
        if self.is_current():
            if then is not None:
                then()
            return True
        if asked:
            window.project.may_run_code = True
        elif not window.project.may_run_code or self.error():
            return False
        if window.active_tasks():
            return asked and window.require_idle(tr("starting the changed model"))
        modeling = window.modeling_widget
        modeling.refresh_model()
        if modeling.report is None or modeling.report.errors:
            if asked:
                window.show_problems()
            return False
        try:
            models = compile_systems(modeling.system_manager.systems)
        except (ModelCompilationError, ValueError, TypeError) as exc:
            self._fail(self._state(), str(exc), asked)
            return False
        if not approve_surrogates(window, models):
            return False

        self._asked, self._then = asked, then
        product_name = modeling.system_manager.product_name.text().strip() or "Product"
        state = self._state()
        worker = self._worker = _BuildWorker(models, product_name)
        worker.finished.connect(lambda: self._use(worker, state))
        worker.finished.connect(worker.deleteLater)
        worker.start()
        self.changed.emit()
        return True

    def _use(self, worker: _BuildWorker, state: str) -> None:
        asked, then = self._asked, self._then
        self._worker, self._asked, self._then = None, False, None
        window, error = self._window, worker.error
        if not error:
            with window.project.unchanged():  # by the person, who has nothing to save
                try:
                    window.sol_space_widget.load_models([worker.model])
                except Exception as exc:
                    logger.exception("Could not use the started system model")
                    error = str(exc) or type(exc).__name__
                window.share_problem()
        if error:
            self._fail(state, error, asked)
            return
        self._used_state, self._failed = state, None
        self.changed.emit()
        if then is not None:
            then()

    def _fail(self, state: str, reason: str, asked: bool) -> None:
        self._failed = (state, reason)
        self.changed.emit()
        if asked:
            QtWidgets.QMessageBox.critical(
                self._window, tr("The model could not be started"), tr_message(reason)
            )
