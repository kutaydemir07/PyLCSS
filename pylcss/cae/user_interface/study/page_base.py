# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Base of the pages in the settings column, and the small parts they share."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.model import Study
from pylcss.translation import tr
from pylcss.user_interface.common.language import listed
from pylcss.user_interface.common.theme_manager import set_look

from .form_rows import FieldGrid, SectionPanel, align_label_columns
from .forms import SettingsForm

if TYPE_CHECKING:  # pragma: no cover
    from .workbench import StudyWorkbench

# Left, top, right and bottom margin of every page in the settings column.
PAGE_MARGINS = (14, 12, 14, 14)
# Pixels that the name of a result may take beside its value.
_LONGEST_NAME = 150


def title_label(text: str) -> QtWidgets.QLabel:
    label = QtWidgets.QLabel(text)
    label.setObjectName("PageTitle")
    label.setWordWrap(True)
    return label


def section_host(section: SectionPanel) -> QtWidgets.QWidget:
    """A plain widget in *section*'s body to hold a layout of its own."""
    host = QtWidgets.QWidget()
    section.body_layout.addWidget(host)
    return host


def either(names) -> str:
    """The names as a choice, such as "STL, OBJ or STEP"."""
    names = list(names)
    if len(names) < 2:
        return "".join(names)
    return tr("{names} or {last}", names=listed(names[:-1]), last=names[-1])


def value_rows(section: SectionPanel) -> QtWidgets.QFormLayout:
    """Rows of a name and its value in *section*'s body."""
    form = QtWidgets.QFormLayout(section_host(section))
    form.setContentsMargins(0, 0, 0, 0)
    form.setHorizontalSpacing(10)
    form.setVerticalSpacing(4)
    form.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
    return form


class _ResultLabel(QtWidgets.QLabel):
    """Keep wrapped lines visible when a scroll bar reduces the space in a form."""

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        if self.wordWrap() and self.width() > 0:
            height = self.heightForWidth(self.width())
            if height > 0 and height != self.minimumHeight():
                self.setMinimumHeight(height)


def show_rows(form: QtWidgets.QFormLayout, rows: Iterable[tuple[str, ...]]) -> None:
    """Replace the rows of *form*. A third text of a row is the tool tip of its value."""
    while form.rowCount():
        form.removeRow(0)
    form.setGeometry(QtCore.QRect())  # with the same rectangle as before, Qt gives a wrapped value one line only
    for name, text, *tip in rows:
        value = _ResultLabel(text)
        value.setWordWrap(True)
        value.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        value.setToolTip(tip[0] if tip else "")
        set_look(value, strong=True)
        add_value(form, name, value)


def add_value(form: QtWidgets.QFormLayout, name: str, value: QtWidgets.QLabel) -> None:
    """A row of *form*. A long name wraps, so that the value stays on one line."""
    label = _ResultLabel(name)
    form.addRow(label, value)
    label.ensurePolished()
    if label.sizeHint().width() > _LONGEST_NAME:
        label.setFixedWidth(_LONGEST_NAME)
        label.setWordWrap(True)


class _TopAlignedLayout(QtWidgets.QVBoxLayout):
    """A top-aligned column whose size hint counts wrapped text at its width.

    A top-aligned layout is placed in a rectangle of its size hint, and Qt
    takes the height-for-width of wrapped labels only when it is smaller than
    that hint. A status line that wraps onto more lines then squeezes the
    rows above it, moving the controls under the pointer.
    """

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt API
        size = super().sizeHint()
        width = self.geometry().width()
        if width > 0 and self.hasHeightForWidth():
            size.setHeight(max(size.height(), self.heightForWidth(width)))
        return size


class Page(QtWidgets.QWidget):
    """Base of an editor page: a title and a vertical stack of widgets."""

    def __init__(self, workbench: "StudyWorkbench", title: str) -> None:
        super().__init__()
        self.workbench = workbench
        # The rows stay together at the top of a taller viewport. Do not limit the height
        # with a size policy: Qt takes the limit at another width, where less text wraps.
        self.body = _TopAlignedLayout(self)
        self.body.setContentsMargins(*PAGE_MARGINS)
        self.body.setSpacing(9)
        self.body.setAlignment(QtCore.Qt.AlignTop)
        self.title_label = title_label(title)
        self.body.addWidget(self.title_label)

    @property
    def study(self) -> Study:
        return self.workbench.study

    def form(self, block, sections) -> SettingsForm:
        form = SettingsForm(
            block, sections,
            base_dir=self.workbench.project_dir,
            code_editor=self.workbench.edit_code,
        )
        self.body.addWidget(form)
        return form

    def align_label_columns(self) -> None:
        """Keep one label column for all forms on the page, also when a choice shows other fields."""
        for form in self.findChildren(SettingsForm):
            form.changed.connect(lambda *_: align_label_columns(self))
        align_label_columns(self)

    def name_edit(self, value: str, on_commit) -> QtWidgets.QLineEdit:
        edit = QtWidgets.QLineEdit(value)
        edit.home(False)
        edit.editingFinished.connect(lambda: on_commit(edit) if edit.isModified() else None)
        row = FieldGrid()
        row.add_row(tr("Name"), edit)
        self.body.addWidget(row)
        return edit

    def shown(self) -> None:
        """Called when the page becomes the visible editor."""

    def geometry_shown(self) -> None:
        """Called when the 3D view shows the parts beside this page."""
