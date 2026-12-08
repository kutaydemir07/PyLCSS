# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Form widgets that edit the declared settings of a study item.

A :class:`SettingsForm` shows the fields of one settings block. Each field is a
:class:`Field`: the setting name, an optional label and unit, and an optional
rule that hides it when the current values make it irrelevant (a pressure value
for a force load, shell thickness for a solid mesh).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.studies.settings import SettingsBlock

from .labels import PROPERTY_LABELS, PROPERTY_TOOLTIPS

logger = logging.getLogger(__name__)

_C_LOCALE = QtCore.QLocale(QtCore.QLocale.C)


@dataclass(frozen=True)
class Field:
    """One editable setting of a form."""

    name: str
    label: str | None = None
    visible: Callable[[SettingsBlock], bool] | None = None
    tooltip: str | None = None
    minimum: float | None = None
    maximum: float | None = None
    multiline: bool = False
    file_filter: str = "All Files (*)"
    special_zero: str | None = None
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Section:
    """A titled group of fields; a collapsed one opens from its header."""

    title: str
    fields: Sequence[Field]
    visible: Callable[[SettingsBlock], bool] | None = None
    collapsed: bool = False


def property_label(name: str) -> str:
    return PROPERTY_LABELS.get(name) or name.replace("_", " ").strip().capitalize()


def format_number(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value if value is not None else "")
    if not math.isfinite(number):
        return str(number)
    if number == int(number) and abs(number) < 1e15:
        return f"{int(number)}"
    return f"{number:.6g}"


class NumberEdit(QtWidgets.QLineEdit):
    """Decimal entry that accepts scientific notation and commits on Enter/focus-out.

    A spin box rounds 7.85e-9 t/mm^3 to zero, and on a comma-decimal system it
    draws "5.000" as five thousand. A plain C-locale field avoids both.
    """

    committed = QtCore.Signal(float)

    def __init__(self, value: Any = 0.0, *, minimum: float | None = None,
                 maximum: float | None = None, special_zero: str | None = None,
                 scale: float = 1.0, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._minimum = minimum
        self._maximum = maximum
        self._special_zero = special_zero
        # The field shows and accepts value × scale (a display unit such as
        # kg/m³); value() and committed keep the setting's own unit.
        self._scale = float(scale)
        validator = QtGui.QDoubleValidator(self)
        validator.setLocale(_C_LOCALE)
        validator.setNotation(QtGui.QDoubleValidator.ScientificNotation)
        self.setValidator(validator)
        if special_zero:
            self.setPlaceholderText(special_zero)
        self._value = 0.0
        self.set_value(value)
        self.editingFinished.connect(self._commit)

    def value(self) -> float:
        return self._value

    def set_value(self, value: Any) -> None:
        try:
            self._value = float(value)
        except (TypeError, ValueError):
            self._value = 0.0
        if self._special_zero and self._value == 0.0:
            self.setText("")
        else:
            self.setText(format_number(self._value * self._scale))

    def _commit(self) -> None:
        text = self.text().strip()
        if not text and self._special_zero:
            number = 0.0
        else:
            try:
                number = float(text) / self._scale
            except ValueError:
                self.set_value(self._value)
                return
        if self._minimum is not None:
            number = max(float(self._minimum), number)
        if self._maximum is not None:
            number = min(float(self._maximum), number)
        changed = number != self._value
        self.set_value(number)
        if changed:
            self.committed.emit(number)


def format_force(value: float) -> str:
    """A force in N written with the prefix an engineer would use (kN, MN)."""
    magnitude = abs(float(value))
    sign = "−" if value < 0 else ""
    for scale, unit in ((1e6, "MN"), (1e3, "kN")):
        if magnitude >= scale:
            return f"{sign}{magnitude / scale:.4g} {unit}"
    return f"{sign}{magnitude:.4g} N"


class QuantityEdit(QtWidgets.QWidget):
    """A number field with the value restated in readable units beside it."""

    committed = QtCore.Signal(float)

    def __init__(self, value: Any, formatter: Callable[[float], str], *,
                 minimum: float | None = None, maximum: float | None = None,
                 parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._formatter = formatter
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.edit = NumberEdit(value, minimum=minimum, maximum=maximum)
        self.hint = QtWidgets.QLabel()
        self.hint.setStyleSheet("color: #8f98a5;")
        self.hint.setMinimumWidth(72)
        layout.addWidget(self.edit, 1)
        layout.addWidget(self.hint)
        self.edit.committed.connect(self._committed)
        self._show_hint()

    def set_value(self, value: Any) -> None:
        self.edit.set_value(value)
        self._show_hint()

    def setToolTip(self, text: str) -> None:  # noqa: N802 - Qt naming
        self.edit.setToolTip(text)

    def _committed(self, number: float) -> None:
        self._show_hint()
        self.committed.emit(number)

    def _show_hint(self) -> None:
        text = self._formatter(self.edit.value())
        self.hint.setText(f"= {text}" if text else "")


def _force_hint(value: float) -> str:
    # "= 500 N" beside 500 only repeats the field.
    return format_force(value) if abs(float(value)) >= 1e3 else ""


def format_speed(value: float) -> str:
    """A speed in mm/ms (= m/s) restated in km/h, as test speeds are quoted."""
    if float(value) == 0.0:
        return ""
    sign = "−" if value < 0 else ""
    return f"{sign}{abs(float(value)) * 3.6:.4g} km/h"


QUANTITY_FORMATTERS: dict[str, Callable[[float], str]] = {
    "force": _force_hint,
    "speed": format_speed,
}


def flush_pending_edits(root: QtWidgets.QWidget | None = None) -> None:
    """Commit any focused text/number editor before shortcuts like F5 or Ctrl+S run."""
    focused = QtWidgets.QApplication.focusWidget()
    if focused is None:
        return
    if root is not None and focused is not root and not root.isAncestorOf(focused):
        return
    if isinstance(focused, NumberEdit):
        focused._commit()
    elif isinstance(focused, TextBlockEdit):
        text = focused.toPlainText()
        if text != focused._committed_text:
            focused._committed_text = text
            focused.committed.emit(text)
    elif isinstance(focused, QtWidgets.QLineEdit):
        focused.editingFinished.emit()
    elif isinstance(focused, QtWidgets.QAbstractSpinBox):
        focused.interpretText()


class PathEdit(QtWidgets.QWidget):
    """Path field with a Browse button for a file or a folder."""

    committed = QtCore.Signal(str)

    def __init__(self, value: str, *, folder: bool = False, file_filter: str = "All Files (*)",
                 base_dir: Callable[[], str | None] | None = None,
                 parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._folder = folder
        self._filter = file_filter
        self._base_dir = base_dir
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.edit = QtWidgets.QLineEdit(str(value or ""))
        self.edit.editingFinished.connect(lambda: self.committed.emit(self.edit.text().strip()))
        browse = QtWidgets.QToolButton()
        browse.setText("…")
        browse.setToolTip("Browse")
        browse.clicked.connect(self._browse)
        layout.addWidget(self.edit, 1)
        layout.addWidget(browse)

    def _browse(self) -> None:
        start = self.edit.text().strip() or (self._base_dir() if self._base_dir else "") or ""
        if self._folder:
            path = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Folder", start)
        else:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select File", start, self._filter)
        if path:
            self.edit.setText(path)
            self.committed.emit(path)


class TextBlockEdit(QtWidgets.QPlainTextEdit):
    """Multi-line text committed when the field loses focus."""

    committed = QtCore.Signal(str)

    def __init__(self, value: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setPlainText(str(value or ""))
        self.setTabChangesFocus(True)
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        self.setFont(font)
        metrics = QtGui.QFontMetrics(font)
        self.setMinimumHeight(metrics.lineSpacing() * 5 + 12)
        self.setMaximumHeight(metrics.lineSpacing() * 12 + 12)
        self._committed_text = self.toPlainText()

    def focusOutEvent(self, event: QtGui.QFocusEvent) -> None:
        super().focusOutEvent(event)
        text = self.toPlainText()
        if text != self._committed_text:
            self._committed_text = text
            self.committed.emit(text)


class SettingsForm(QtWidgets.QWidget):
    """Edits the fields of one settings block; hides fields that do not apply."""

    changed = QtCore.Signal(str, object)

    def __init__(self, block: SettingsBlock, sections: Sequence[Section | Field], *,
                 base_dir: Callable[[], str | None] | None = None,
                 code_editor: Callable[[SettingsBlock, str], None] | None = None,
                 parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.block = block
        self._base_dir = base_dir
        self._code_editor = code_editor
        self._rows: list[tuple[Field, QtWidgets.QFormLayout, QtWidgets.QWidget, QtWidgets.QWidget]] = []
        self._groups: list[tuple[Section, QtWidgets.QWidget]] = []
        self.widgets: dict[str, QtWidgets.QWidget] = {}
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        loose: list[Field] = []
        for item in sections:
            if isinstance(item, Field):
                loose.append(item)
                continue
            if loose:
                layout.addWidget(self._form_widget(loose))
                loose = []
            group = self._collapsed_group(item) if item.collapsed else QtWidgets.QGroupBox(item.title)
            if not item.collapsed:
                group_layout = QtWidgets.QVBoxLayout(group)
                group_layout.setContentsMargins(8, 6, 8, 8)
                group_layout.addWidget(self._form_widget(item.fields))
            layout.addWidget(group)
            self._groups.append((item, group))
        if loose:
            layout.addWidget(self._form_widget(loose))
        self.refresh_visibility()

    # -- construction ------------------------------------------------------
    def _collapsed_group(self, section: Section) -> QtWidgets.QWidget:
        host = QtWidgets.QWidget()
        host_layout = QtWidgets.QVBoxLayout(host)
        host_layout.setContentsMargins(0, 0, 0, 0)
        host_layout.setSpacing(4)
        toggle = QtWidgets.QToolButton()
        toggle.setText(section.title)
        toggle.setCheckable(True)
        toggle.setArrowType(QtCore.Qt.RightArrow)
        toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        toggle.setAutoRaise(True)
        content = self._form_widget(section.fields)
        content.setVisible(False)
        toggle.toggled.connect(content.setVisible)
        toggle.toggled.connect(lambda expanded: toggle.setArrowType(
            QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow
        ))
        host_layout.addWidget(toggle, alignment=QtCore.Qt.AlignLeft)
        host_layout.addWidget(content)
        host.toggle = toggle
        return host

    def _form_widget(self, fields: Sequence[Field]) -> QtWidgets.QWidget:
        host = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(host)
        form.setContentsMargins(0, 0, 0, 0)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        form.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(5)
        for spec in fields:
            if not self.block.has_property(spec.name):
                logger.debug("%s has no setting %s", type(self.block).__name__, spec.name)
                continue
            editor = self._editor(spec)
            tooltip = spec.tooltip or PROPERTY_TOOLTIPS.get(spec.name)
            if tooltip:
                editor.setToolTip(str(tooltip))
            widget_type = self.block.spec(spec.name).widget_type
            if widget_type in {"bool", "checkbox"}:
                label = QtWidgets.QLabel("")
            else:
                label = QtWidgets.QLabel(spec.label or property_label(spec.name))
                if tooltip:
                    label.setToolTip(str(tooltip))
            if spec.options.get("span"):
                # A wide editor (a table) gets the full row under its label.
                form.addRow(label)
                form.addRow(editor)
            else:
                form.addRow(label, editor)
            self.widgets[spec.name] = editor
            self._rows.append((spec, form, label, editor))
        return host

    def _editor(self, spec: Field) -> QtWidgets.QWidget:
        block = self.block
        declared = block.spec(spec.name)
        value = block.get_property(spec.name)
        kind = declared.widget_type
        # A layout may supply its own editor: editor(block, commit) returns a
        # widget with set_value(value) and calls commit(value) on a change.
        factory = spec.options.get("editor")
        if factory is not None:
            return factory(block, lambda new_value, n=spec.name: self._set(n, new_value))
        if kind in {"bool", "checkbox"}:
            widget = QtWidgets.QCheckBox(spec.label or property_label(spec.name))
            widget.setChecked(bool(value))
            widget.toggled.connect(lambda checked, n=spec.name: self._set(n, bool(checked)))
            return widget
        if kind == "combo" or declared.items or spec.options.get("items"):
            # Items keep the stored value as data; "labels" may show a stored
            # value under a readable name (NearestToPoint as Nearest to Point).
            widget = QtWidgets.QComboBox()
            labels = spec.options.get("labels") or {}
            items = [str(item) for item in (spec.options.get("items") or declared.items)]
            if value is not None and str(value) not in items:
                items.append(str(value))
            for item in items:
                widget.addItem(str(labels.get(item, item)), item)
            widget.setCurrentIndex(max(0, widget.findData(str(value))))
            widget.currentIndexChanged.connect(
                lambda index, n=spec.name, w=widget: self._set(n, w.itemData(index))
            )
            return widget
        if kind == "int":
            widget = QtWidgets.QSpinBox()
            widget.setKeyboardTracking(False)
            low = int(spec.minimum) if spec.minimum is not None else 0
            high = int(spec.maximum) if spec.maximum is not None else 1_000_000_000
            widget.setRange(low, high)
            if spec.special_zero:
                widget.setSpecialValueText(spec.special_zero)
            try:
                widget.setValue(int(value or 0))
            except (TypeError, ValueError):
                widget.setValue(low)
            widget.valueChanged.connect(lambda number, n=spec.name: self._set(n, int(number)))
            return widget
        if kind == "float" and spec.options.get("quantity") in QUANTITY_FORMATTERS:
            widget = QuantityEdit(value, QUANTITY_FORMATTERS[spec.options["quantity"]],
                                  minimum=spec.minimum, maximum=spec.maximum)
            widget.committed.connect(lambda number, n=spec.name: self._set(n, number))
            return widget
        if kind == "float":
            widget = NumberEdit(value, minimum=spec.minimum, maximum=spec.maximum,
                                special_zero=spec.special_zero,
                                scale=float(spec.options.get("scale", 1.0)))
            widget.committed.connect(lambda number, n=spec.name: self._set(n, number))
            return widget
        if kind in {"file", "folder"}:
            widget = PathEdit(str(value or ""), folder=kind == "folder",
                              file_filter=spec.file_filter, base_dir=self._base_dir)
            widget.committed.connect(lambda text, n=spec.name: self._set(n, text))
            return widget
        if kind == "code":
            widget = QtWidgets.QPushButton("Edit Script…")
            widget.clicked.connect(lambda _checked=False, n=spec.name: self._edit_code(n))
            return widget
        if spec.multiline:
            widget = TextBlockEdit(str(value or ""))
            widget.committed.connect(lambda text, n=spec.name: self._set(n, text))
            return widget
        widget = QtWidgets.QLineEdit(str(value if value is not None else ""))
        widget.editingFinished.connect(
            lambda n=spec.name, w=widget: self._set(n, w.text())
        )
        return widget

    # -- behaviour -----------------------------------------------------------
    def _edit_code(self, name: str) -> None:
        if self._code_editor is not None:
            self._code_editor(self.block, name)

    def _set(self, name: str, value: Any) -> None:
        if self.block.get_property(name) == value:
            return
        self.block.set_property(name, value)
        self.refresh_values(skip=name)
        self.refresh_visibility()
        self.changed.emit(name, value)

    def refresh_values(self, skip: str | None = None) -> None:
        """Show the block's values again (a preset may have changed several)."""
        for spec, _form, _label, editor in self._rows:
            if spec.name == skip:
                continue
            value = self.block.get_property(spec.name)
            blocker = QtCore.QSignalBlocker(editor)
            try:
                if isinstance(editor, (NumberEdit, QuantityEdit)):
                    editor.set_value(value)
                elif isinstance(editor, QtWidgets.QCheckBox):
                    editor.setChecked(bool(value))
                elif isinstance(editor, QtWidgets.QComboBox):
                    # A value the combo does not offer (Picked in the rule
                    # list) leaves the shown item as it is.
                    index = editor.findData(str(value))
                    if index >= 0:
                        editor.setCurrentIndex(index)
                elif isinstance(editor, QtWidgets.QSpinBox):
                    editor.setValue(int(value or 0))
                elif isinstance(editor, PathEdit):
                    editor.edit.setText(str(value or ""))
                elif isinstance(editor, TextBlockEdit):
                    if editor.toPlainText() != str(value or ""):
                        editor.setPlainText(str(value or ""))
                        editor._committed_text = editor.toPlainText()
                elif isinstance(editor, QtWidgets.QLineEdit):
                    editor.setText(str(value if value is not None else ""))
                elif callable(getattr(editor, "set_value", None)):
                    editor.set_value(value)
            finally:
                del blocker

    def refresh_visibility(self) -> None:
        for spec, form, label, editor in self._rows:
            shown = True
            if spec.visible is not None:
                try:
                    shown = bool(spec.visible(self.block))
                except Exception:
                    logger.debug("Visibility rule of %s failed.", spec.name, exc_info=True)
            form.setRowVisible(editor, shown)
            if spec.options.get("span"):
                form.setRowVisible(label, shown)
            if shown:
                self.widgets[spec.name] = editor
        for section, group in self._groups:
            shown = True
            if section.visible is not None:
                try:
                    shown = bool(section.visible(self.block))
                except Exception:
                    shown = True
            group.setVisible(shown)
