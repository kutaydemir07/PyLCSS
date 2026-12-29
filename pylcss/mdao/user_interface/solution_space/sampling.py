# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The evaluated designs that the plots and the data table show."""

from __future__ import annotations

import numpy as np
from PySide6 import QtWidgets

from pylcss.mdao.solution_space.samples import merge_samples
from pylcss.translation import tr, tr_message

from .plots.groups import judge_samples
from .solver_workers import ResampleWorker

__all__ = ["SamplingMixin"]


class SamplingMixin:
    # -- what the plots ask the page ---------------------------------------------------
    def shows_areas(self) -> bool:
        return self.plots_page.combo_viz_mode.currentData() == "Areas"

    def shows_slice(self) -> bool:
        """Whether the variables that a plot does not show stay at the middle of the box."""
        return self.settings_panel.chk_center_slice.isChecked()

    def axes_follow_box(self) -> bool:
        return self.plots_page.combo_axes.currentData() == "box" and not self.boxes.is_start()

    # -- evaluate ----------------------------------------------------------------------
    def sample_now(self) -> None:
        """Evaluate new points if the user has sampled before, so that no model runs unasked.

        The result of a run that is still active will bring new points along.
        """
        if self._has_sampled and self._active_run is None:
            self._sample(asked=False)

    def sample_soon(self) -> None:
        """The same after a short delay, so that quick changes cause only one run."""
        if self._has_sampled:
            self.resample_timer.start()

    def _sample(self, *, asked: bool = True) -> None:
        """Evaluate points around the shown boxes, one set per plot."""
        cards = list(self.plots_page.cards)
        if self.problem is None or self.problem.system_model is None or not cards:
            return
        if self.resampling:
            self.pending_restart = True
            self.resample_thread.stop()
            return
        self._has_sampled = True
        worker = ResampleWorker(
            self._run_inputs(),
            [bounds for _name, _color, bounds in self.boxes.shown()],
            sample_size=self.settings_panel.sample_size_spin.value(),
            plot_axes=[self._axes_of(card) for card in cards],
            others_at_center=self.shows_slice(),
        )
        worker.result_signal.connect(lambda batches: self._on_sampled(cards, batches))
        worker.error_signal.connect(lambda message: self._on_sampling_failed(message, asked))
        worker.finished.connect(self._on_sampling_ended)
        self.resample_thread = worker
        self.resampling = True
        self._run_note = ""
        if asked:
            self._phase, self._expected = tr("Sampling new points\u2026"), worker.sample_size * len(cards)
            self.control.report(self._phase)
            self._meter.start()
        self._update_run_controls()
        worker.start()

    def _axes_of(self, card) -> dict[int, tuple[float, float]]:
        """Number and range of each axis; the outputs are counted after the inputs."""
        names = [*self.inputs, *self.outputs]
        return {names.index(name): shown for name, shown in zip(card.axis_names, card.ranges)}

    def _on_sampled(self, cards, batches) -> None:
        if self.resample_thread.stopped():
            return
        start = 0
        for card, batch in zip(cards, batches):
            stop = start + batch["is_good"].size
            card.sample_range = slice(start, stop)
            start = stop
        self.last_samples = merge_samples(batches)
        self._judged_limits = None
        self._judge_samples()
        self._publish_samples()
        self.plots_page.draw()

    def _on_sampling_failed(self, message: str, asked: bool) -> None:
        self.pending_restart = False
        self._run_note = tr("The points could not be updated: {message}", message=tr_message(message))
        if asked:
            QtWidgets.QMessageBox.critical(self, tr("Sampling failed"), tr_message(message))

    def _on_sampling_ended(self) -> None:
        if self._active_run is None:
            self._meter.stop()
            self.control.finish()
        self.resampling = False
        self._show_card()
        self._update_run_controls()
        if self.pending_restart:
            self.pending_restart = False
            self._sample(asked=False)

    # -- the evaluated designs ---------------------------------------------------------
    def clear_samples(self) -> None:
        for card in self.plots_page.cards:
            card.samples = card.sample_range = None
        self.last_samples = None
        self._publish_samples()

    def forget_samples(self, card) -> None:
        """Take the points of a removed plot out of the legend and the data table."""
        removed = card.sample_range
        if removed is None or self.last_samples is None:
            return
        kept = np.ones(self.last_samples["is_good"].size, dtype=bool)
        kept[removed] = False
        self.last_samples = {key: values[..., kept] for key, values in self.last_samples.items()} if kept.any() else None
        count = removed.stop - removed.start
        for other in self.plots_page.cards:
            shown = other.sample_range
            if shown is not None and shown.start >= removed.stop:
                other.sample_range = slice(shown.start - count, shown.stop - count)
        self._publish_samples()

    def _judge_samples(self) -> bool:
        """Apply the current limits to the evaluated points; tell if that was needed.

        The points of all plots are judged together: which limit counts as violated
        most can depend on the whole set, and plots and table must agree.
        """
        limits = self._requirement_limits()
        if self.last_samples is None or (
            self._judged_limits is not None and limits.are_same_as(self._judged_limits)
        ):
            return False
        self.last_samples = judge_samples(self.last_samples, limits)
        self._judged_limits = limits
        for card in self.plots_page.cards:
            if card.sample_range is not None:
                card.samples = {key: values[..., card.sample_range] for key, values in self.last_samples.items()}
        return True

    def _publish_samples(self) -> None:
        self.data_page.show_samples(self.problem, self.last_samples)
