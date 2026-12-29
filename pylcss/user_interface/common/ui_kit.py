# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Small shared widgets and styles for the workspace pages."""

from __future__ import annotations

import html
from collections.abc import Iterable

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import percentage
from pylcss.user_interface.shell.icons import set_icon

from .theme_manager import COLORS, set_look

__all__ = [
    "CollapsibleSection",
    "FittingStack",
    "FlowLayout",
    "FormRows",
    "Notice",
    "OutcomeLabel",
    "PageTabs",
    "SegmentedControl",
    "SettingsColumn",
    "TwoLineButton",
    "field_hint",
    "show_percent",
]

_COLUMN_MARGINS = (14, 12, 14, 14)
_LABEL_WIDTH = 104


class Notice(QtWidgets.QLabel):
    """A box that says what needs attention; its links open the place to fix it."""

    def __init__(self, text: str = "") -> None:
        super().__init__()
        self._source = ""
        self._link_color = ""
        self.setObjectName("Notice")
        self.setTextFormat(QtCore.Qt.RichText)
        self.setWordWrap(True)
        self.setTextInteractionFlags(QtCore.Qt.LinksAccessibleByMouse | QtCore.Qt.LinksAccessibleByKeyboard)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        self._source = text
        # A style sheet cannot color the links of a label.
        self._link_color = COLORS["warn_text"]
        super().setText(text.replace("<a ", f"<a style='color: {self._link_color}' "))

    def show_lines(self, lines: Iterable[str]) -> None:
        """Show plain texts below each other; without any the box is hidden."""
        texts = list(dict.fromkeys(lines))
        self.setText("<br><br>".join(map(html.escape, texts)))
        self.setVisible(bool(texts))

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.StyleChange and self._link_color != COLORS["warn_text"]:
            self.setText(self._source)


class TwoLineButton(QtWidgets.QPushButton):
    """A wide button with a title and, if there is something to add, a line below it."""

    def __init__(self, title: str, text: str = "") -> None:
        super().__init__()
        self.setObjectName("TwoLineButton")
        self.setFocusPolicy(QtCore.Qt.TabFocus)  # a click leaves no frame behind
        self.setAccessibleName(title)
        self.setAccessibleDescription(text)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Minimum)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(1)
        labels = [QtWidgets.QLabel(title)]
        labels[0].setObjectName("ButtonTitle")
        if text:
            labels.append(field_hint(text))
        for label in labels:
            label.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
            layout.addWidget(label)

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt API
        width, layout = max(self.width(), 200), self.layout()
        height = layout.heightForWidth(width) if layout.hasHeightForWidth() else layout.sizeHint().height()
        return QtCore.QSize(width, height)

    minimumSizeHint = sizeHint

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        if event.oldSize().width() != event.size().width():
            self.updateGeometry()


class PageTabs(QtWidgets.QTabWidget):
    """Flat tabs that switch between the views of one page."""

    def __init__(self) -> None:
        super().__init__()
        self.setDocumentMode(True)
        self.tabBar().setDrawBase(False)


class OutcomeLabel(QtWidgets.QLabel):
    """How a run ended; anything but a good end is colored."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("Outcome")
        self.setWordWrap(True)

    def set_outcome(self, text: str, tone: str = "") -> None:
        """Show ``text``; ``tone`` is good, warning, bad or empty."""
        self.setText(text)
        set_look(self, tone=tone)


def show_percent(field: QtWidgets.QSpinBox | QtWidgets.QDoubleSpinBox) -> None:
    """Write the percent sign where the language has it: "5%", "5 %" or "%5"."""
    before, _, after = percentage("0%").partition("0")
    field.setPrefix(before)
    field.setSuffix(after)


class SegmentedControl(QtWidgets.QWidget):
    """Joined exclusive buttons; ``index_changed`` fires on user clicks only."""

    index_changed = QtCore.Signal(int)

    def __init__(self, labels, tips=()) -> None:
        super().__init__()
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._group = QtWidgets.QButtonGroup(self)
        self._group.setExclusive(True)
        labels = list(labels)
        leftmost, rightmost = 0, len(labels) - 1
        if QtGui.QGuiApplication.isRightToLeft():
            leftmost, rightmost = rightmost, leftmost
        ends = {leftmost: "left", rightmost: "right"}
        for index, label in enumerate(labels):
            button = QtWidgets.QPushButton(label)
            button.setObjectName("Segment")
            button.setProperty("place", ends.get(index, ""))
            button.setProperty("joined", index != leftmost)
            button.setCheckable(True)
            self._group.addButton(button, index)
            layout.addWidget(button)
        for button, tip in zip(self._group.buttons(), tips):
            button.setToolTip(tip)
        self._group.idClicked.connect(self.index_changed)

    def index(self) -> int:
        return self._group.checkedId()

    def set_index(self, index) -> None:
        """Select a segment, or pass None to clear the selection."""
        self._group.setExclusive(False)
        for button in self._group.buttons():
            button.setChecked(False)
        if index is not None:
            self._group.button(index).setChecked(True)
        self._group.setExclusive(True)


class CollapsibleSection(QtWidgets.QWidget):
    """A group of settings that folds; while closed, one line says what is set."""

    def __init__(self, title: str) -> None:
        super().__init__()
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self._toggle = QtWidgets.QPushButton()
        self._toggle.setObjectName("SectionHeader")
        self._toggle.setCursor(QtCore.Qt.PointingHandCursor)
        self._toggle.setIconSize(QtCore.QSize(10, 10))
        # A single & would become a keyboard mnemonic and disappear.
        self._toggle.setText(title.replace("&", "&&"))
        self._toggle.setCheckable(True)
        self._toggle.setChecked(True)
        self._toggle.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        root.addWidget(self._toggle)

        self._summary = field_hint("")
        self._summary.setContentsMargins(0, 0, 0, 8)
        root.addWidget(self._summary)
        self.body = QtWidgets.QWidget()
        self.body_layout = QtWidgets.QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 2, 0, 10)
        self.body_layout.setSpacing(8)
        root.addWidget(self.body)
        self._toggle.toggled.connect(self._on_toggled)
        self._on_toggled(True)

    def _on_toggled(self, expanded: bool) -> None:
        set_icon(self._toggle, "ph.caret-down" if expanded else "ph.caret-right")
        self.body.setVisible(expanded)
        self._summary.setVisible(not expanded and bool(self._summary.text()))

    def is_expanded(self) -> bool:
        return self._toggle.isChecked()

    def set_expanded(self, expanded: bool) -> None:
        self._toggle.setChecked(expanded)

    def set_summary(self, text: str) -> None:
        self._summary.setText(text)
        self._summary.setToolTip(text)
        self._summary.setVisible(not self.is_expanded() and bool(text))


def field_hint(text: str) -> QtWidgets.QLabel:
    """A quiet line of help below or beside a field."""
    label = QtWidgets.QLabel(text)
    label.setObjectName("FieldHint")
    label.setWordWrap(True)
    return label


class FormRows(QtWidgets.QFormLayout):
    """Rows of the settings column: labels share one width, fields take the rest."""

    def __init__(self, label_width: int = _LABEL_WIDTH) -> None:
        super().__init__()
        self._label_width = label_width
        self.setContentsMargins(0, 0, 0, 0)
        self.setHorizontalSpacing(10)
        self.setVerticalSpacing(8)
        self.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        self.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)

    def addRow(self, *args) -> None:  # noqa: N802 - Qt API
        super().addRow(*args)
        item = self.itemAt(self.rowCount() - 1, QtWidgets.QFormLayout.LabelRole)
        label = item.widget() if item is not None else None
        if isinstance(label, QtWidgets.QLabel):
            label.setFixedWidth(self._label_width)
            label.setWordWrap(True)


class SettingsColumn(QtWidgets.QScrollArea):
    """The scrolling column of settings that a page shows at the right."""

    def __init__(self, title: str) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        content = QtWidgets.QWidget()
        # A layout with an alignment gets too little height for texts that need more lines.
        column = QtWidgets.QVBoxLayout(content)
        column.setContentsMargins(*_COLUMN_MARGINS)
        self.body = QtWidgets.QVBoxLayout()
        self.body.setSpacing(9)
        column.addLayout(self.body)
        column.addStretch(1)
        self.title_label = QtWidgets.QLabel()
        self.title_label.setObjectName("PageTitle")
        self.title_label.setWordWrap(True)
        self.kind_label = field_hint("")
        heading = QtWidgets.QVBoxLayout()
        heading.setSpacing(1)
        heading.addWidget(self.title_label)
        heading.addWidget(self.kind_label)
        self.body.addLayout(heading)
        self.set_heading(title)
        self.setWidget(content)

    def set_heading(self, title: str, kind: str = "") -> None:
        """Name what the settings belong to, and its *kind* if the title is a name that the person chose."""
        self.title_label.setText(title)
        self.kind_label.setText(kind)
        self.kind_label.setVisible(bool(kind))

    def add_section(self, title: str, *, expanded: bool = True) -> CollapsibleSection:
        section = CollapsibleSection(title)
        section.set_expanded(expanded)
        self.body.addWidget(section)
        return section


class FittingStack(QtWidgets.QWidget):
    """Shows one page at a time and is only as tall as that page.

    A QStackedWidget reserves the height of its tallest page.
    """

    currentChanged = QtCore.Signal(int)  # noqa: N815 - as in QStackedWidget

    def __init__(self) -> None:
        super().__init__()
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self._layout = QtWidgets.QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._pages: list[QtWidgets.QWidget] = []
        self._current = -1

    def addWidget(self, page) -> int:  # noqa: N802 - as in QStackedWidget
        self._pages.append(page)
        self._layout.addWidget(page)
        page.setVisible(False)
        if self._current < 0:
            self.setCurrentIndex(0)
        return len(self._pages) - 1

    def currentIndex(self) -> int:  # noqa: N802 - as in QStackedWidget
        return self._current

    def currentWidget(self) -> QtWidgets.QWidget | None:  # noqa: N802 - as in QStackedWidget
        return self._pages[self._current] if self._pages else None

    def setCurrentIndex(self, index: int) -> None:  # noqa: N802 - as in QStackedWidget
        if index == self._current or not 0 <= index < len(self._pages):
            return
        self._current = index
        for number, page in enumerate(self._pages):
            page.setVisible(number == index)
        self.currentChanged.emit(index)


class FlowLayout(QtWidgets.QLayout):
    """Widgets in rows that wrap at the right edge."""

    def __init__(self, spacing: int = 8) -> None:
        super().__init__()
        self._items: list[QtWidgets.QLayoutItem] = []
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(spacing)

    def addItem(self, item) -> None:  # noqa: N802 - Qt API
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):  # noqa: N802 - Qt API
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):  # noqa: N802 - Qt API
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):  # noqa: N802 - Qt API
        return QtCore.Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        return self._place(QtCore.QRect(0, 0, width, 0), move=False)

    def setGeometry(self, rect: QtCore.QRect) -> None:  # noqa: N802 - Qt API
        super().setGeometry(rect)
        self._place(rect, move=True)

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt API
        return self.minimumSize()

    def minimumSize(self) -> QtCore.QSize:  # noqa: N802 - Qt API
        size = QtCore.QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        return size + QtCore.QSize(margins.left() + margins.right(), margins.top() + margins.bottom())

    def _place(self, rect: QtCore.QRect, *, move: bool) -> int:
        area = rect.marginsRemoved(self.contentsMargins())
        x, y, row_height = area.x(), area.y(), 0
        for item in self._items:
            if item.isEmpty():  # a hidden widget
                continue
            size = item.sizeHint()
            if x > area.x() and x + size.width() > area.right() + 1:
                x, y, row_height = area.x(), y + row_height + self.spacing() // 2, 0
            if move:
                place = QtCore.QRect(QtCore.QPoint(x, y), size.boundedTo(
                    QtCore.QSize(max(area.width(), 1), size.height())))
                item.setGeometry(QtWidgets.QStyle.visualRect(QtGui.QGuiApplication.layoutDirection(), area, place))
            x += size.width() + self.spacing()
            row_height = max(row_height, size.height())
        return y + row_height - rect.y() + self.contentsMargins().bottom()
