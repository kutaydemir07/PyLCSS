# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Two to four designs side by side in one 3D view with a common camera, and their values below."""

from __future__ import annotations

import numpy as np
import vtk
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.studies.generative_design.comparison import MEETS

from pylcss.cae.user_interface.cad.camera_motion import orbit_camera, pan_camera, zoom_camera
from pylcss.cae.user_interface.cad.color_legend import ColorLegend
from pylcss.cae.user_interface.cad.vtk_widget import VTKRenderWidget
from pylcss.translation import tr
from pylcss.user_interface.common.choices import add_choices, chosen
from pylcss.user_interface.common.theme_manager import COLORS, current_theme, set_look
from pylcss.user_interface.common.ui_kit import field_hint

from .cards import state_color, state_text
from .designs import ShownDesign
from .scene import LOOK_NAMES, LOOKS, SHAPE, common_range, design_actor, field_legend, look_at, new_renderer
from .values import Quantity, described, known_quantities, material_name, method_text

MOST_COMPARED = 4
_ORBIT_DEGREES, _WHEEL_STEP = 200.0, 1.12
_LEGEND_WIDTH = 170  # pixels beside the designs


class ComparisonView(QtWidgets.QWidget):
    """The shapes or the FEA of a few designs with the same view and the same scale."""

    opened = QtCore.Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self._designs: list[ShownDesign] = []
        self._renderers: list[vtk.vtkRenderer] = []
        self._drag_from: QtCore.QPointF | None = None
        self._pans = False
        self._turned = False  # by the user, so the view stays when the window changes its size
        self.look = QtWidgets.QComboBox()
        self.look.setAccessibleName(tr("Shown field"))
        add_choices(self.look, LOOKS, LOOK_NAMES.get)
        self.look.currentIndexChanged.connect(lambda *_: self._draw())
        self.fit = QtWidgets.QPushButton(tr("Fit"))
        self.fit.clicked.connect(lambda *_: self._reset_camera())
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(12, 8, 12, 0)
        bar.setSpacing(8)
        bar.addWidget(QtWidgets.QLabel(tr("Show")))
        bar.addWidget(self.look)
        bar.addWidget(self.fit)
        bar.addWidget(field_hint(tr("All views turn together.")), 1)
        self.titles = QtWidgets.QHBoxLayout()
        self.titles.setSpacing(0)
        self.view = VTKRenderWidget(self)
        self.view.setMinimumHeight(180)
        self._overlay = vtk.vtkRenderer()
        self._overlay.InteractiveOff()
        window = self.view.GetRenderWindow()
        window.SetNumberOfLayers(2)
        window.SetMultiSamples(8)
        self._overlay.SetLayer(1)
        window.AddRenderer(self._overlay)
        self.legend = ColorLegend(self.view, self._overlay)
        self.view.drag_started.connect(self._start_drag)
        self.view.dragged.connect(self._drag)
        self.view.drag_finished.connect(lambda *_: self._end_drag())
        self.view.wheel_turned.connect(self._zoom)
        self.view.double_clicked.connect(self._open)
        self.values = QtWidgets.QTableWidget()
        self.values.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.values.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.values.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.values.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.values.setShowGrid(False)
        self.values.setAccessibleName(tr("Values of the compared designs"))
        top = QtWidgets.QWidget()
        top_layout = QtWidgets.QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(4)
        top_layout.addLayout(self.titles)
        top_layout.addWidget(self.view, 1)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        split.setHandleWidth(1)
        split.addWidget(top)
        split.addWidget(self.values)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        split.setSizes([1000, 1000])
        split.setChildrenCollapsible(False)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addLayout(bar)
        layout.addWidget(split, 1)

    # -- content ------------------------------------------------------------------------------
    def show_designs(self, designs: list[ShownDesign]) -> None:
        self._designs = [design for design in designs if design.finished][:MOST_COMPARED]
        window = self.view.GetRenderWindow()
        for renderer in self._renderers:
            window.RemoveRenderer(renderer)
        self._renderers = [new_renderer() for _design in self._designs]
        for number, renderer in enumerate(self._renderers):
            renderer.SetLayer(0)
            if number:
                renderer.SetActiveCamera(self._renderers[0].GetActiveCamera())
            window.AddRenderer(renderer)
        while self.titles.count():
            self.titles.takeAt(0).widget().deleteLater()
        for design in self._designs:
            title = QtWidgets.QLabel(design.title)
            title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            set_look(title, strong=True)
            self.titles.addWidget(title, 1)
        self._fill_values()
        self._draw()
        self._reset_camera()

    def _place_views(self) -> None:
        """Divide the width between the designs, with room for the scale beside them."""
        width = max(self.view.width(), 1)
        room = min(_LEGEND_WIDTH, width // 3) if self._shows_scale() else 0
        share = (1.0 - room / width) / max(len(self._renderers), 1)
        for number, renderer in enumerate(self._renderers):
            renderer.SetViewport(number * share, 0.0, (number + 1) * share, 1.0)
        self.titles.setContentsMargins(0, 0, room, 0)

    def _shows_scale(self) -> bool:
        look = chosen(self.look)
        return look != SHAPE and common_range([design.row for design in self._designs], look) > 0.0

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        # The view has its new size once the layout is done.
        QtCore.QTimer.singleShot(0, self._fit_again)

    def _fit_again(self) -> None:
        self._place_views()
        if not self._turned:
            self._reset_camera()

    def _draw(self) -> None:
        look = chosen(self.look)
        highest = common_range([design.row for design in self._designs], look)
        dark = 0.02 if current_theme() == "dark" else -0.02
        for number, (renderer, design) in enumerate(zip(self._renderers, self._designs)):
            renderer.RemoveAllViewProps()
            base = np.array(QtGui.QColor(COLORS["canvas"]).getRgbF()[:3])
            # Neighbors have slightly different grounds, which shows where one view ends.
            renderer.SetBackground(*np.clip(base + (dark if number % 2 else 0.0), 0.0, 1.0))
            renderer.SetBackgroundAlpha(1.0)
            actor = design_actor(design.output, look, highest)
            if actor is not None:
                renderer.AddActor(actor)
        self._place_views()
        if not self._shows_scale():
            self.legend.hide()
        else:
            self.legend.set_light_mode(current_theme() == "light")
            self.legend.show(field_legend(look, highest))
        self.view.request_render()

    def _fill_values(self) -> None:
        table, designs = self.values, self._designs
        rows = [design.row for design in designs]
        quantities = known_quantities(rows)
        names = [tr("State"), tr("Material"), tr("Manufacturing"), *(quantity.name for quantity in quantities)]
        table.clear()
        table.setRowCount(len(names))
        table.setColumnCount(len(designs))
        table.setVerticalHeaderLabels(names)
        table.setHorizontalHeaderLabels([design.title for design in designs])
        table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        for column, design in enumerate(designs):
            texts = [state_text(design), material_name(design.material), method_text(design.method, design.directions)]
            for row, text in enumerate([*texts, *(quantity.text(design.row) for quantity in quantities)]):
                item = QtWidgets.QTableWidgetItem(text)
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                table.setItem(row, column, item)
            table.item(0, column).setForeground(QtGui.QColor(state_color(design)))
            table.horizontalHeaderItem(column).setToolTip(described(design.row))
        for row, quantity in enumerate(quantities, 3):
            self._mark_best(row, quantity, rows)

    def _mark_best(self, row: int, quantity: Quantity, rows: list[dict]) -> None:
        """Write the best value of a quantity in bold."""
        values = [quantity.of(one) if one["state"] == MEETS else None for one in rows]
        known = [value for value in values if value is not None]
        if quantity.less is None or len(known) < 2 or min(known) == max(known):
            return
        best = min(known) if quantity.less else max(known)
        for column, value in enumerate(values):
            if value == best:
                font = self.values.font()
                font.setBold(True)
                self.values.item(row, column).setFont(font)

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.Type.StyleChange and getattr(self, "_renderers", None):
            self._draw()

    # -- camera ----------------------------------------------------------------------------------
    def _reset_camera(self) -> None:
        if self._renderers:
            self._turned = False
            look_at(self._renderers[0], self._designs[0].bounds)
            self._refresh()

    def _refresh(self) -> None:
        for renderer in self._renderers:
            renderer.ResetCameraClippingRange()
        # The camera is shared, so its range has to hold the largest of the designs.
        self._renderers[0].ResetCameraClippingRange(self._all_bounds())
        self.view.request_render()

    def _all_bounds(self) -> list[float]:
        found = np.array([renderer.ComputeVisiblePropBounds() for renderer in self._renderers])
        return np.where([True, False] * 3, found.min(axis=0), found.max(axis=0)).tolist()

    def _start_drag(self, button, place, modifiers) -> None:
        self._drag_from = place
        self._pans = (button == QtCore.Qt.MouseButton.MiddleButton
                      or bool(modifiers & QtCore.Qt.KeyboardModifier.ShiftModifier))

    def _drag(self, place, _modifiers) -> None:
        if self._drag_from is None or not self._renderers:
            return
        self._turned = True
        step, self._drag_from = place - self._drag_from, place
        camera, size = self._renderers[0].GetActiveCamera(), self._renderers[0].GetSize()
        if self._pans:
            length = 2.0 * camera.GetDistance() * np.tan(np.radians(0.5 * camera.GetViewAngle())) / max(size[1], 1)
            pan_camera(camera, length * step.x(), length * step.y())
        else:
            rate = _ORBIT_DEGREES / max(min(size), 1)
            orbit_camera(camera, -rate * step.x(), -rate * step.y(), camera.GetFocalPoint())
        self._refresh()

    def _end_drag(self) -> None:
        self._drag_from = None

    def _zoom(self, steps, _place) -> None:
        if self._renderers:
            self._turned = True
            camera = self._renderers[0].GetActiveCamera()
            low, high = (np.asarray(self._designs[0].bounds[key], dtype=float) for key in ("min", "max"))
            reach = float(np.linalg.norm(high - low))
            zoom_camera(camera, _WHEEL_STEP ** steps, camera.GetFocalPoint(), 0.05 * reach, 20.0 * reach)
            self._refresh()

    def _open(self, _button, place) -> None:
        width = max(self.view.GetRenderWindow().GetSize()[0], 1)
        reached = self._renderers[0].GetViewport()[2] if self._renderers else 1.0
        number = int(place.x() / (width * reached))
        if 0 <= number < len(self._designs):
            self.opened.emit(self._designs[number])

    def shutdown(self) -> None:
        self.view.Finalize()


__all__ = ["MOST_COMPARED", "ComparisonView"]
