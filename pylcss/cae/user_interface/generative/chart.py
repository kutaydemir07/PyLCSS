# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Two quantities of the designs against each other."""

from __future__ import annotations

from collections.abc import Sequence

import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.generative_design.comparison import MEETS
from pylcss.translation import tr
from pylcss.user_interface.common.plot_axes import NumberAxis
from pylcss.user_interface.common.theme_manager import COLORS, series_color
from pylcss.user_interface.common.ui_kit import FlowLayout, field_hint

from .designs import ShownDesign
from .values import BY_KEY, Quantity, known_quantities, material_name, method_text

# The marks of the chart with the characters that stand for them in the legend
_SYMBOLS = {"o": "●", "s": "■", "t": "▼", "d": "◆", "star": "★", "t1": "▲", "h": "⬢", "+": "✚"}
_GROUPS = {"method": tr("Manufacturing"), "material": tr("Material")}


class DesignChart(QtWidgets.QWidget):
    """A dot for each finished design. A click selects it, a double click opens it."""

    selected = QtCore.Signal(object, bool)  # the design, and whether it joins the others that are selected
    opened = QtCore.Signal(object)

    def __init__(self, *, compact: bool = False) -> None:
        super().__init__()
        self._designs: list[ShownDesign] = []
        self._chosen: list[ShownDesign] = []
        self.across, self.up, self.colored = (QtWidgets.QComboBox() for _ in range(3))
        for combo, name in ((self.across, tr("Horizontal axis")), (self.up, tr("Vertical axis")),
                            (self.colored, tr("Colors"))):
            combo.setAccessibleName(name)
            combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents)
        for key, name in _GROUPS.items():
            self.colored.addItem(name, key)
        bar = FlowLayout()
        for combo, name in ((self.across, "X"), (self.up, "Y"), (self.colored, tr("Group by"))):
            field = QtWidgets.QWidget()
            line = QtWidgets.QHBoxLayout(field)
            line.setContentsMargins(0, 0, 0, 0)
            line.addWidget(QtWidgets.QLabel(name))
            line.addWidget(combo)
            bar.addWidget(field)
        self.plot = pg.PlotWidget(axisItems={side: NumberAxis(side) for side in ("left", "bottom")})
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        for side in ("left", "bottom"):
            self.plot.getAxis(side).enableAutoSIPrefix(False)
        self.legend = field_hint("")
        self.legend.setTextFormat(QtCore.Qt.TextFormat.RichText)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 10)
        layout.setSpacing(8)
        controls = QtWidgets.QWidget()
        controls.setLayout(bar)
        controls.setVisible(not compact)
        layout.addWidget(controls)
        layout.addWidget(self.plot, 1)
        layout.addWidget(self.legend)
        for combo in (self.across, self.up, self.colored):
            combo.currentIndexChanged.connect(self._draw)

    def show_designs(self, designs: Sequence[ShownDesign], chosen: Sequence[ShownDesign] = ()) -> None:
        self._designs = [design for design in designs if design.finished]
        self._chosen = list(chosen)
        rows = [design.row for design in self._designs]
        quantities = known_quantities(rows)
        for combo, usual in ((self.across, ("mass_g",)), (self.up, ("displacement_mm", "safety_factor", "volume_cm3"))):
            keys = [quantity.key for quantity in quantities]
            if keys == [combo.itemData(row) for row in range(combo.count())]:
                continue
            current = combo.currentData()
            with QtCore.QSignalBlocker(combo):
                combo.clear()
                for quantity in quantities:
                    combo.addItem(quantity.name, quantity.key)
                wanted = [key for key in (current, *usual) if key in keys]
                combo.setCurrentIndex(keys.index(wanted[0]) if wanted else 0)
        self._draw()

    def choose(self, chosen: Sequence[ShownDesign]) -> None:
        if self._chosen == list(chosen):
            return
        self._chosen = list(chosen)
        self._draw()

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.Type.StyleChange and hasattr(self, "legend"):
            self._draw()

    def _draw(self, *_args) -> None:
        plot = self.plot
        plot.clear()
        plot.setBackground(COLORS["bg_panel"])
        plot.showGrid(x=True, y=True, alpha=0.12)
        across, up = BY_KEY.get(self.across.currentData()), BY_KEY.get(self.up.currentData())
        if across is None or up is None:
            self.legend.setText("")
            return
        rows = [design.row for design in self._designs]
        for side, quantity in (("bottom", across), ("left", up)):
            axis = plot.getAxis(side)
            axis.setPen(COLORS["border"])
            axis.setTextPen(COLORS["text_dim"])
            plot.setLabel(side, quantity.label(rows), color=COLORS["text_dim"])
        key = self.colored.currentData() or "method"
        groups = list(dict.fromkeys(getattr(design, key) for design in self._designs))
        marks = []
        if {across.key, up.key} == {"mass_g", "displacement_mm"}:
            front = sorted((across.of(row), up.of(row)) for row in rows if row.get("pareto"))
            if len(front) > 1:
                x, y = zip(*front)
                self.plot.plot(x, y, pen=pg.mkPen(COLORS["text_dim"], width=1.5,
                                                  style=QtCore.Qt.PenStyle.DashLine), antialias=True)
                marks.append(tr("Dashed line · Pareto front"))
        for number, group in enumerate(groups):
            symbol, mark = list(_SYMBOLS.items())[number % len(_SYMBOLS)]
            members = [design for design in self._designs if getattr(design, key) == group]
            self._draw_points(members, across, up, series_color(number), symbol)
            name = material_name(group) if key == "material" else method_text(group)
            marks.append(f"<span style='color:{series_color(number)}'>{mark}</span> {name}")
        if any(design.state != MEETS for design in self._designs):
            marks.append(f"<span style='color:{COLORS['text_dim']}'>○ □ ▽</span> {tr('Outside limits or unverified')}")
        self.legend.setText("&nbsp;&nbsp;&nbsp;".join(marks))
        self._draw_limits(across, up)
        self._ring(across, up)

    def _draw_points(self, designs, across: Quantity, up: Quantity, color: str, symbol: str) -> None:
        spots = []
        for design in designs:
            x, y = across.of(design.row), up.of(design.row)
            if x is not None and y is not None:
                spots.append({"pos": (x, y), "data": design, "symbol": symbol, "size": 12,
                              "pen": pg.mkPen(color, width=2),
                              "brush": pg.mkBrush(color) if design.state == MEETS else pg.mkBrush(None)})
        item = pg.ScatterPlotItem(hoverable=True, hoverSize=16, tip=lambda x, y, data: self._tip(data, across, up))
        item.addPoints(spots)
        item.sigClicked.connect(self._clicked)
        self.plot.addItem(item)

    def _draw_limits(self, across: Quantity, up: Quantity) -> None:
        if not self._designs:
            return
        for quantity, angle in ((across, 90), (up, 0)):
            limits = {design.row["requirements"].get(quantity.key) for design in self._designs}
            limit = limits.pop() if len(limits) == 1 else None
            if limit:
                self.plot.addItem(pg.InfiniteLine(
                    pos=limit, angle=angle, pen=pg.mkPen(COLORS["danger"], width=1, style=QtCore.Qt.PenStyle.DashLine),
                    label=tr("Limit {value}", value=quantity.text({quantity.key: limit})),
                    labelOpts={"position": 0.87, "color": COLORS["text_dim"]}))

    def _ring(self, across: Quantity, up: Quantity) -> None:
        points = [(across.of(design.row), up.of(design.row)) for design in self._chosen if design in self._designs]
        points = [point for point in points if None not in point]
        if points:
            self.plot.addItem(pg.ScatterPlotItem(
                pos=points, size=22, symbol="o", pen=pg.mkPen(COLORS["text_main"], width=2), brush=pg.mkBrush(None)))

    def _tip(self, design: ShownDesign, across: Quantity, up: Quantity) -> str:
        return "\n".join([design.title, material_name(design.material), method_text(design.method, design.directions),
                          *(f"{quantity.name}: {quantity.text(design.row)}" for quantity in (across, up))])

    def _clicked(self, _item, points, event) -> None:
        if not len(points):
            return
        design = points[0].data()
        if event.double():
            self.opened.emit(design)
        else:
            self.selected.emit(design, bool(event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier))

    def shutdown(self) -> None:
        self.plot.clear()
        self.plot.close()
        self._designs.clear()
        self._chosen.clear()


__all__ = ["DesignChart"]
