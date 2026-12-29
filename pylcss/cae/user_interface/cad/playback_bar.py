# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The player under the 3D view, which steps through the stored times of a result."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.user_interface.number_input import DecimalSpinBox
from pylcss.translation import tr
from pylcss.user_interface.shell import set_icon

__all__ = ["PlaybackBar"]

_SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
_FRAMES_PER_SECOND = 30.0  # at 1x
_SHORTEST_INTERVAL_MS = 16  # no screen shows more than about 60 pictures a second


def _speed_text(speed: float) -> str:
    return f"{speed:g}\u00d7"


def _key_name(keys: str) -> str:
    return QtGui.QKeySequence(keys).toString(QtGui.QKeySequence.NativeText)


class _TimeSlider(QtWidgets.QSlider):
    """A slider that goes where it is clicked, not one page towards it."""

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802 - Qt API
        option = QtWidgets.QStyleOptionSlider()
        self.initStyleOption(option)
        handle = self.style().subControlRect(
            QtWidgets.QStyle.CC_Slider, option, QtWidgets.QStyle.SC_SliderHandle, self)
        place = event.position().toPoint()
        if event.button() == QtCore.Qt.LeftButton and not handle.contains(place):
            self.setSliderDown(True)
            self.setValue(QtWidgets.QStyle.sliderValueFromPosition(
                self.minimum(), self.maximum(), place.x() - handle.width() // 2,
                self.width() - handle.width()))
        super().mousePressEvent(event)  # the handle is under the pointer now and can be dragged on


class PlaybackBar(QtWidgets.QWidget):
    """Chooses the frame that the view draws, by hand or by playing.

    ``frame_changed`` carries the index of the frame to draw. The next frame is
    asked for only after the last one was drawn, so a large mesh plays slower
    instead of blocking the window.
    """

    frame_changed = QtCore.Signal(int)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("playback_bar")
        self.setAttribute(QtCore.Qt.WA_StyledBackground)
        # A click on a button brings the keys of the player, also after work in another panel.
        self.setFocusPolicy(QtCore.Qt.ClickFocus)
        self._times: list[float] = []
        self._names: list[str] = []
        self._rate = _FRAMES_PER_SECOND
        self._index = 0
        self._speed = 1.0
        self._playing = False
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._advance)
        # Dragging asks for more frames than a large mesh can draw.
        self._drag_timer = QtCore.QTimer(self)
        self._drag_timer.setSingleShot(True)
        self._drag_timer.setInterval(_SHORTEST_INTERVAL_MS)
        self._drag_timer.timeout.connect(self._show_dragged)
        self._shortcuts: list[QtGui.QShortcut] = []

        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(10, 8, 10, 0)
        card = QtWidgets.QWidget()
        card.setObjectName("playback_card")
        card.setAttribute(QtCore.Qt.WA_StyledBackground)
        card.setLayoutDirection(QtCore.Qt.LeftToRight)  # time runs to the right in every language
        outer.addWidget(card)
        row = QtWidgets.QHBoxLayout(card)
        row.setContentsMargins(5, 4, 5, 4)
        row.setSpacing(2)

        self.first_button = self._button("ph.skip-back", tr("First frame"), self._to_first, "Home")
        self.previous_button = self._button("ph.caret-left", tr("Previous frame"), lambda: self.step(-1), "Left")
        self.play_button = self._button("ph.play-fill", tr("Play"), self.toggle, "Space")
        self.next_button = self._button("ph.caret-right", tr("Next frame"), lambda: self.step(1), "Right")
        self.last_button = self._button("ph.skip-forward", tr("Last frame"), self._to_last, "End")
        for button in (self.first_button, self.previous_button, self.play_button,
                       self.next_button, self.last_button):
            row.addWidget(button)

        self.slider = _TimeSlider(QtCore.Qt.Horizontal)
        self.slider.setAccessibleName(tr("Time"))
        self.slider.setMinimumWidth(90)
        self.slider.setPageStep(5)
        self.slider.valueChanged.connect(self._on_slider_moved)
        self.slider.sliderReleased.connect(self._show_dragged)
        row.addSpacing(8)
        row.addWidget(self.slider, 1)
        row.addSpacing(10)

        self.time_entry = DecimalSpinBox()
        self.time_entry.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
        self.time_entry.setAlignment(QtCore.Qt.AlignRight)
        self.time_entry.setKeyboardTracking(False)
        self.time_entry.setAccessibleName(tr("Shown time"))
        self.time_entry.valueChanged.connect(self.show_time)
        self.time_entry.editingFinished.connect(self._show_state)
        self.time_entry.installEventFilter(self)
        row.addWidget(self.time_entry)
        self.end_label = QtWidgets.QLabel()
        self.end_label.setObjectName("playback_end")
        row.addSpacing(4)
        row.addWidget(self.end_label)
        row.addSpacing(8)

        self.speed_button = QtWidgets.QToolButton()
        self.speed_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
        self.speed_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.speed_button.setAccessibleName(tr("Playback speed"))
        menu = QtWidgets.QMenu(self.speed_button)
        group = QtGui.QActionGroup(menu)
        for speed in _SPEEDS:
            action = menu.addAction(_speed_text(speed), lambda speed=speed: self.set_speed(speed))
            action.setCheckable(True)
            action.setChecked(speed == self._speed)
            group.addAction(action)
        self.speed_button.setMenu(menu)
        self.speed_button.setText(_speed_text(self._speed))
        # The row must not move when another speed is chosen.
        self.speed_button.setMinimumWidth(
            self.speed_button.fontMetrics().horizontalAdvance(_speed_text(0.25)) + 26)
        row.addWidget(self.speed_button)

        self.loop_button = self._button("ph.repeat", tr("Repeat"), None)
        self.loop_button.setCheckable(True)
        self.loop_button.setChecked(True)
        self.loop_button.setToolTip(tr("Start again when the end is reached"))
        row.addWidget(self.loop_button)

        self._row = row
        self._spared = (self.end_label, self.first_button, self.last_button)

    def _button(self, icon: str, name: str, slot, keys: str = "") -> QtWidgets.QToolButton:
        button = QtWidgets.QToolButton()
        button.setToolButtonStyle(QtCore.Qt.ToolButtonIconOnly)
        button.setIconSize(QtCore.QSize(18, 18))
        button.setAccessibleName(name)
        button.setToolTip(f"{name} ({_key_name(keys)})" if keys else name)
        set_icon(button, icon)
        if slot is not None:
            button.clicked.connect(lambda _checked=False: slot())
        if keys:
            # The keys work while the 3D view or one of its rows has the focus.
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(keys), self.parentWidget() or self)
            shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
            shortcut.setEnabled(False)
            shortcut.activated.connect(slot)
            self._shortcuts.append(shortcut)
        return button

    # -- frames ----------------------------------------------------------------
    def set_times(self, times: Sequence[float], unit: str = "ms", names: Sequence[str] = (),
                  shortest_run_s: float = 0.0) -> None:
        """Offer one frame for each of *times* and stand on the first one.

        With *names* the frames are called by them instead of by their times. Playing all frames at
        normal speed takes *shortest_run_s* or more.
        """
        self.pause()
        self._times = [float(value) for value in times]
        self._names = list(names)
        self._rate = min(_FRAMES_PER_SECOND, max(2.0, len(self._times) / shortest_run_s)) if shortest_run_s else (
            _FRAMES_PER_SECOND)
        self.speed_button.setToolTip(
            tr("Playback speed. {speed_text} shows {frames_per_second:g} frames per second, "
               "or fewer if the model is too large for that.",
               speed_text=_speed_text(1.0), frames_per_second=round(self._rate, 1)))
        self._index = 0
        with QtCore.QSignalBlocker(self.slider):
            self.slider.setRange(0, max(0, len(self._times) - 1))
        low, high = (min(self._times), max(self._times)) if self._times else (0.0, 0.0)
        # One digit finer than the frames are apart on average.
        apart = (high - low) / max(1, len(self._times) - 1)
        decimals = max(0, min(6, 1 - math.floor(math.log10(apart) + 0.01))) if apart > 0.0 else 3
        with QtCore.QSignalBlocker(self.time_entry):
            self.time_entry.setDecimals(decimals)
            self.time_entry.setRange(low, high)
        self.time_entry.setToolTip(tr("Type a time to go to the nearest frame"))
        self.time_entry.setVisible(not self._names)
        self.end_label.setText(tr("of {end}", end=f"{high:.{decimals}f} {unit}"))
        self.end_label.setMinimumWidth(max(
            (self.end_label.fontMetrics().horizontalAdvance(name) for name in self._names), default=0))
        width = self.time_entry.fontMetrics().horizontalAdvance(f"{high:.{decimals}f}")
        self.time_entry.setFixedWidth(width + 34)
        self._spare_controls()
        self._show_state()

    def index(self) -> int:
        """The frame that is shown."""
        return self._index

    def mark_frame(self, index: int) -> None:
        """Stand on the frame that is drawn already."""
        self._index = max(0, min(int(index), len(self._times) - 1))
        self._show_state()

    def show_frame(self, index: int) -> None:
        """Go to one frame; playing goes on from there."""
        if not self._times:
            return
        self._index = max(0, min(int(index), len(self._times) - 1))
        self._show_state()
        self.frame_changed.emit(self._index)

    def show_time(self, value: float) -> None:
        """Stop at the frame whose time is nearest to *value*."""
        if self._times:
            self.pause()
            self.show_frame(min(range(len(self._times)), key=lambda i: abs(self._times[i] - value)))

    def step(self, count: int) -> None:
        """Stop and go *count* frames on, or back."""
        if not self._times:
            return
        self.pause()
        target = self._index + count
        self.show_frame(target % len(self._times) if self.loop_button.isChecked() else target)

    def _to_first(self) -> None:
        self.pause()
        self.show_frame(0)

    def _to_last(self) -> None:
        self.pause()
        self.show_frame(len(self._times) - 1)

    # -- playing ---------------------------------------------------------------
    def is_playing(self) -> bool:
        return self._playing

    def play(self) -> None:
        if len(self._times) < 2 or self._playing:
            return
        self._set_playing(True)
        if self._index == len(self._times) - 1:
            self.show_frame(0)
        self._timer.start(self._pace()[0])

    def pause(self) -> None:
        self._timer.stop()
        if self._playing:
            self._set_playing(False)

    def toggle(self) -> None:
        if self._playing:
            self.pause()
        else:
            self.play()

    def set_speed(self, speed: float) -> None:
        self._speed = float(speed)
        self.speed_button.setText(_speed_text(self._speed))

    def _pace(self) -> tuple[int, int]:
        """Milliseconds between two pictures, and how many frames one picture goes on."""
        interval = 1000.0 / (self._rate * self._speed)
        stride = max(1, round(_SHORTEST_INTERVAL_MS / interval))
        return round(interval * stride), stride

    def _advance(self) -> None:
        interval, stride = self._pace()
        started = time.perf_counter()
        target, last = self._index + stride, len(self._times) - 1
        repeats = self.loop_button.isChecked()
        if target > last:
            target = 0 if repeats else last
        if target == last and not repeats:
            self.pause()
        self.show_frame(target)
        if self._playing:
            spent = (time.perf_counter() - started) * 1000.0
            self._timer.start(max(1, round(interval - spent)))

    # -- slider and time -------------------------------------------------------
    def _on_slider_moved(self, value: int) -> None:
        self.pause()
        if self.slider.isSliderDown():
            if not self._drag_timer.isActive():
                self._drag_timer.start()
        else:
            self.show_frame(value)

    def _show_dragged(self) -> None:
        self._drag_timer.stop()
        if self.slider.value() != self._index:
            self.show_frame(self.slider.value())

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if watched is self.time_entry and event.type() == QtCore.QEvent.FocusIn:
            self.pause()  # the time must stand still while it is typed
        return super().eventFilter(watched, event)

    # -- look ------------------------------------------------------------------
    def _set_playing(self, playing: bool) -> None:
        self._playing = playing
        name = tr("Pause") if playing else tr("Play")
        set_icon(self.play_button, "ph.pause-fill" if playing else "ph.play-fill")
        self.play_button.setAccessibleName(name)
        self.play_button.setToolTip(f"{name} ({_key_name('Space')})")

    def _show_state(self) -> None:
        """Bring the slider and the time in line with the frame."""
        if not self._times:
            return
        if not self.slider.isSliderDown():
            with QtCore.QSignalBlocker(self.slider):
                self.slider.setValue(self._index)
        with QtCore.QSignalBlocker(self.time_entry):
            self.time_entry.setValue(self._times[self._index])
        if self._names:
            self.end_label.setText(self._names[self._index])
        self.slider.setToolTip(tr("Frame {index} of {times_count}",
                                  index=self._index + 1, times_count=len(self._times)))

    # -- narrow windows --------------------------------------------------------
    def _least_width(self, hidden: Sequence[QtWidgets.QWidget] = ()) -> int:
        """Width that the controls need while those in *hidden* are not shown."""
        margins = self.layout().contentsMargins()
        inner = self._row.contentsMargins()
        width = margins.left() + margins.right() + inner.left() + inner.right()
        for place in range(self._row.count()):
            item = self._row.itemAt(place)
            widget = item.widget()
            if widget in hidden:
                continue
            if widget is None:
                width += item.minimumSize().width()
            elif widget is self.slider:
                width += widget.minimumWidth()
            else:
                width += min(max(widget.sizeHint().width(), widget.minimumWidth()), widget.maximumWidth())
            width += self._row.spacing()
        return width

    def minimumSizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt API
        # What is hidden in a narrow window must not keep the window wide.
        return QtCore.QSize(self._least_width(self._spared), super().minimumSizeHint().height())

    def showEvent(self, event: QtGui.QShowEvent) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._listen_to_keys(True)

    def hideEvent(self, event: QtGui.QHideEvent) -> None:  # noqa: N802 - Qt API
        super().hideEvent(event)
        self._listen_to_keys(False)

    def _listen_to_keys(self, enabled: bool) -> None:
        """Without the player the arrow keys turn the 3D view."""
        for shortcut in self._shortcuts:
            shortcut.setEnabled(enabled)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._spare_controls()

    def _spare_controls(self) -> None:
        """Hide as few controls as the width asks for."""
        count = next((count for count in range(len(self._spared))
                      if self._least_width(self._spared[:count]) <= self.width()), len(self._spared))
        for place, widget in enumerate(self._spared):
            widget.setVisible(place >= count)
