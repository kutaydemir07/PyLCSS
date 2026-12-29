# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The tabs of the Surrogates page; only those with something to show are visible."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from PySide6 import QtCore, QtWidgets

from pylcss.mdao.surrogate_modeling import METHODS, OWN_ARCHITECTURE
from pylcss.translation import tr
from pylcss.user_interface.common.ui_kit import PageTabs

from .response_view import ResponseView
from .result_views import AccuracyView, ComparisonView, LossView, SamplingView
from .samples import Samples

__all__ = ["ResultTabs"]


class ResultTabs(QtWidgets.QStackedWidget):
    """An introduction, and the tabs as soon as there is something to show."""

    def __init__(self, port_counts: Callable[[], tuple[int, int]]) -> None:
        super().__init__()
        self.addWidget(_no_result())
        self.tabs = PageTabs()
        self.addWidget(self.tabs)
        self.architecture_editor = None
        self._architecture: dict[str, Any] = {}  # for a computer with PyTorch
        if OWN_ARCHITECTURE in METHODS:
            from .architecture_editor import ArchitectureEditor

            self.architecture_editor = ArchitectureEditor(port_counts)
            self.tabs.addTab(self.architecture_editor, tr("Architecture"))
        self.accuracy = AccuracyView()
        self.response = ResponseView()
        self.comparison = ComparisonView()
        self.sampling = SamplingView()
        self.loss = LossView()
        for view, title in (
            (self.accuracy, tr("Accuracy")),
            (self.response, tr("Response")),
            (self.comparison, tr("Model comparison")),
            (self.sampling, tr("Adaptive sampling")),
            (self.loss, tr("Training")),
        ):
            self.tabs.addTab(view, title)
        self.clear()

    def clear(self) -> None:
        """Remove the views of a surrogate."""
        self.loss.clear()
        self.response.clear()
        for view in (self.accuracy, self.response, self.comparison, self.sampling, self.loss):
            self._set_visible(view, False)

    def show_result(self, model: Any | None, metrics: Mapping[str, Any], samples: Samples) -> None:
        names = samples.binding.input_names
        tested = metrics["evaluation_source"] == "holdout"
        self.accuracy.show_result(metrics, samples.X_test if tested else samples.X, names)
        self._set_visible(self.accuracy, True)
        domain = getattr(model, "domain", None)
        if domain is not None:
            self.response.show_result(model, metrics, names, domain.lower, domain.upper)
        self._set_visible(self.response, domain is not None and bool(np.any(domain.upper > domain.lower)))
        tried = metrics.get("leaderboard", ())
        self.comparison.show_result(tried)
        self._set_visible(self.comparison, len(tried) > 1)
        history = metrics.get("adaptive", {}).get("history", ())
        if len(history) > 1:
            self.sampling.show_result(metrics["adaptive"])
        self._set_visible(self.sampling, len(history) > 1)
        self._set_visible(self.loss, bool(self.loss.epochs))
        self.tabs.setCurrentWidget(self.accuracy)

    def show_architecture(self, shown: bool) -> None:
        if self.architecture_editor is not None:
            self._set_visible(self.architecture_editor, shown)

    def architecture(self) -> dict[str, Any]:
        """Return the settings of the network; the automatic method ignores them."""
        if self.architecture_editor is None:
            return self._architecture
        return self.architecture_editor.get_config()

    def set_architecture(self, config: Mapping[str, Any]) -> None:
        self._architecture = dict(config)
        if self.architecture_editor is not None:
            self.architecture_editor.set_config(config)

    # -- loss ----------------------------------------------------------------------
    def clear_losses(self) -> None:
        self.loss.clear()
        self._set_visible(self.loss, False)

    def add_loss(self, report: Mapping[str, float]) -> None:
        self.loss.add(report)
        if not self.tabs.isTabVisible(self.tabs.indexOf(self.loss)):
            self._set_visible(self.loss, True)
            self.tabs.setCurrentWidget(self.loss)

    def losses(self) -> tuple[Sequence[float], ...]:
        return self.loss.values()

    def show_losses(self, values: Sequence[Sequence[float]]) -> None:
        self.loss.set_values(values)

    def _set_visible(self, view: QtWidgets.QWidget, visible: bool) -> None:
        self.tabs.setTabVisible(self.tabs.indexOf(view), visible)
        shown = any(self.tabs.isTabVisible(index) for index in range(self.tabs.count()))
        self.setCurrentIndex(1 if shown else 0)


def _no_result() -> QtWidgets.QWidget:
    label = QtWidgets.QLabel(tr("No surrogate yet.\nPress Train."))
    label.setObjectName("EmptyState")
    label.setAlignment(QtCore.Qt.AlignCenter)
    return label
