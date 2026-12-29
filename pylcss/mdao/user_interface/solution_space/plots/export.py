# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Draw the plots of the Solution space page into files, at any size."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pyqtgraph as pg
from pyqtgraph.graphicsItems.ROI import Handle
from PySide6 import QtCore, QtGui

from pylcss.user_interface.report import Painting

__all__ = ["draw_plot", "draw_title", "plot_painting", "save_plot_vector"]

_PIXELS_PER_INCH = 116  # of a plot on paper; its text is then as large as that of the report
_MARGIN = 8  # pixels around a plot that is saved alone
_SHARPNESS = 3  # pixels of the picture for one of the plot


class _PaperPainter(QtGui.QPainter):
    """Lines with a width in pixels of the screen keep that width when the picture has more."""

    def setPen(self, pen) -> None:
        if isinstance(pen, QtGui.QPen) and pen.isCosmetic():
            pen = QtGui.QPen(pen)
            pen.setWidthF(pen.widthF() * _SHARPNESS)
        super().setPen(pen)


def _resize(view, size: QtCore.QSize) -> None:
    before = view.size()
    view.resize(size)
    if not view.isVisible():  # Qt tells a hidden view its size only when it is shown
        view.resizeEvent(QtGui.QResizeEvent(size, before))


def _fit_axes(items) -> None:
    """Give every axis room for its tick labels. It learns their size only while it draws them."""
    picture = QtGui.QPicture()
    painter = QtGui.QPainter(picture)
    for axis in (item for item in items if isinstance(item, pg.AxisItem) and item.isVisible()):
        axis.generateDrawSpecs(painter)
        axis.picture = None
    painter.end()
    for plot in (item for item in items if isinstance(item, pg.PlotItem)):
        plot.layout.activate()


@contextmanager
def _for_paper(view, size: QtCore.QSize | None = None) -> Iterator[None]:
    """Bring a plot to *size* and its marks to full sharpness, and back again afterwards.

    The plot itself is used, not a copy, so that zoom, rotation and hidden points are those on
    the page.
    """
    before, least, most = view.size(), view.minimumSize(), view.maximumSize()
    items = view.scene().items()
    marks = [item for item in items if hasattr(item, "setExportMode")]
    handles = [item for item in items
               if item.isVisible() and (isinstance(item, Handle) or getattr(item, "on_screen_only", False))]
    view.setUpdatesEnabled(False)
    try:
        if size is not None:
            view.setMinimumSize(0, 0)
            view.setMaximumSize(size)
            _resize(view, size)
        for mark in marks:
            mark.setExportMode(True, {"antialias": True, "resolutionScale": 1.0})
        for handle in handles:
            handle.hide()
        if size is not None:
            _fit_axes(items)
        view.scene().prepareForPaint()
        yield
    finally:
        for handle in handles:
            handle.show()
        for mark in marks:
            mark.setExportMode(False)
        view.setMinimumSize(least)
        view.setMaximumSize(most)
        _resize(view, before)
        view.setUpdatesEnabled(True)


def _render(view, painter: QtGui.QPainter, target: QtCore.QRectF) -> None:
    # The rectangle of the scene itself only ever grows, so it can be far larger than the plot.
    view.scene().render(painter, target, view.sceneRect())


def draw_plot(view, painter: QtGui.QPainter, target: QtCore.QRectF) -> None:
    """Draw a plot as it is on the page. *target* has the size of the plot."""
    with _for_paper(view):
        _render(view, painter, target)


def plot_painting(view) -> Painting:
    """The plot, laid out anew for the place that it gets in a report."""

    def paint(painter: QtGui.QPainter, place: QtCore.QRectF) -> None:
        scale = _PIXELS_PER_INCH / painter.device().logicalDpiX()
        size = QtCore.QSize(round(place.width() * scale), round(place.height() * scale))
        # Lines and tick labels have a size in pixels, so they are drawn at that of the screen.
        picture = QtGui.QImage(size * _SHARPNESS, QtGui.QImage.Format.Format_RGB32)
        picture.setDevicePixelRatio(_SHARPNESS)
        picture.fill(QtCore.Qt.GlobalColor.white)
        with _for_paper(view, size):
            pen = _PaperPainter(picture)
            pen.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            _render(view, pen, QtCore.QRectF(QtCore.QPointF(), QtCore.QSizeF(size)))
            pen.end()
        painter.drawImage(place, picture)

    return paint


def save_plot_vector(card, path: str | Path) -> None:
    """Write the title and the plot of a card as vector graphics, PDF or SVG by the ending."""
    view, title = card.plot_widget, card.title
    head = title.sizeHint().height() + 6
    size = QtCore.QSize(view.width() + 2 * _MARGIN, view.height() + head + 2 * _MARGIN)
    if Path(path).suffix.lower() == ".svg":
        from PySide6.QtSvg import QSvgGenerator

        device = QSvgGenerator()
        device.setFileName(str(path))
        device.setResolution(view.logicalDpiX())
        device.setSize(size)
        device.setViewBox(QtCore.QRect(QtCore.QPoint(), size))
    else:
        device = QtGui.QPdfWriter(str(path))
        # Tick labels are laid out for the screen; at another resolution they would not fit their places.
        dots = view.logicalDpiX()
        device.setResolution(dots)
        device.setPageSize(QtGui.QPageSize(
            QtCore.QSizeF(size) * (72.0 / dots), QtGui.QPageSize.Unit.Point, "",
            QtGui.QPageSize.SizeMatchPolicy.ExactMatch))
        device.setPageMargins(QtCore.QMarginsF())
    painter = QtGui.QPainter()
    if not painter.begin(device):
        raise OSError(str(path))
    try:
        draw_title(painter, QtCore.QPointF(_MARGIN, _MARGIN), title.text(), title.font())
        draw_plot(view, painter, QtCore.QRectF(QtCore.QPointF(_MARGIN, _MARGIN + head), QtCore.QSizeF(view.size())))
    finally:
        painter.end()


def draw_title(painter: QtGui.QPainter, place: QtCore.QPointF, html: str, font: QtGui.QFont) -> None:
    """Write a title with its subscripts, black as everything on paper."""
    document = QtGui.QTextDocument()
    document.setDocumentMargin(0)
    document.setDefaultFont(font)
    document.setHtml(f"<span style='color: black'>{html}</span>")
    painter.save()
    painter.translate(place)
    document.drawContents(painter)
    painter.restore()
