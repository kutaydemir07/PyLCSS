# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""A form that edits the declared settings of a study item.

Each :class:`Field` names a setting and its label, and may hide it when the current
values make it irrelevant (a pressure value for a force load, a shell thickness for a
solid mesh).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Mapping, Sequence

from PySide6 import QtCore, QtWidgets

from pylcss.cae.studies.settings import SettingsBlock
from pylcss.translation import tr

from .entries import (
    CheckEntry,
    ChoiceEntry,
    IntegerEntry,
    NumberEdit,
    NumberListEdit,
    PathEdit,
    RestatedNumberEdit,
    TextBlockEdit,
    TextEdit,
)
from .form_rows import FieldGrid, SectionPanel, align_label_columns


@dataclass(frozen=True)
class Field:
    """One editable setting of a form."""

    name: str
    label: str
    visible: Callable[[SettingsBlock], bool] | None = None
    tooltip: str | None = None
    minimum: float | None = None
    maximum: float | None = None
    special_zero: str | None = None  # shown instead of 0 or of an empty path
    suffix: str = ""  # after a whole number
    scale: float = 1.0  # the shown number is the setting times this, e.g. for kg/m³
    restate: Callable[[float], str] | None = None  # the number in another unit, shown beside it
    numbers: str = ""  # a text with several numbers: "list", or "rows" of them
    multiline: bool = False
    file_filter: str = tr("All files (*)")
    items: Sequence[str] | None = None  # instead of the declared choices
    labels: Mapping[str, str] | None = None  # readable names of choices
    editor: Callable[[SettingsBlock, Callable[..., None]], QtWidgets.QWidget] | None = None
    """An editor of its own: a widget with set_value(), which calls the second argument with a new value,
    and with the other settings that it changed by name."""
    text: Callable[[SettingsBlock], str] | None = None  # the value of such an editor in the report
    also: Callable[[SettingsBlock, Any], dict[str, Any]] | None = None  # other settings that a new value changes
    titled: bool = True  # an editor of its own may bring its label
    wide: bool = False  # the editor gets the full row under its label


@dataclass(frozen=True)
class Section:
    """A titled group of fields; its header opens and closes it.

    *collapsed* sets how it starts, for some sections by the settings.
    """

    title: str
    fields: Sequence[Field]
    visible: Callable[[SettingsBlock], bool] | None = None
    collapsed: bool | Callable[[SettingsBlock], bool] = False

    def starts_closed(self, block: SettingsBlock) -> bool:
        return self.collapsed(block) if callable(self.collapsed) else self.collapsed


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
        self._rows: list[tuple[Field, QtWidgets.QLabel | None, QtWidgets.QWidget]] = []
        self._groups: list[tuple[Section, SectionPanel]] = []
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
            group = SectionPanel(item.title, collapsed=item.starts_closed(block))
            group.body_layout.addWidget(self._form_widget(item.fields))
            layout.addWidget(group)
            self._groups.append((item, group))
        if loose:
            layout.addWidget(self._form_widget(loose))
        self.refresh_visibility()

    def section(self, title: str) -> SectionPanel | None:
        """The section with *title*, to add buttons or notes under its fields."""
        for section, group in self._groups:
            if section.title == title:
                return group
        return None

    # -- construction ------------------------------------------------------
    def _form_widget(self, fields: Sequence[Field]) -> QtWidgets.QWidget:
        form = FieldGrid()
        for field in fields:
            if not self.block.has_property(field.name):
                continue  # an older kind of settings without this one
            editor = self._editor(field)
            label = None
            if field.titled and not isinstance(editor, CheckEntry):
                label = QtWidgets.QLabel(tr(field.label))
            if field.tooltip:
                for widget in filter(None, (label, editor)):
                    widget.setToolTip(field.tooltip)
            form.add_row(label, editor, wide=field.wide)
            self.widgets[field.name] = editor
            self._rows.append((field, label, editor))
        return form

    def _editor(self, field: Field) -> QtWidgets.QWidget:
        commit = partial(self._set, field)
        if field.editor is not None:
            return field.editor(self.block, commit)
        if self.block.spec(field.name).widget_type == "code":
            button = QtWidgets.QPushButton(tr("Edit script…"))
            button.clicked.connect(lambda _checked=False: self._code_editor(self.block, field.name))
            return button
        entry = self._entry(field, self.block.get_property(field.name))
        entry.committed.connect(commit)
        return entry

    def _entry(self, field: Field, value: Any) -> QtWidgets.QWidget:
        declared = self.block.spec(field.name)
        kind = declared.widget_type
        limits = {"minimum": field.minimum, "maximum": field.maximum}
        if kind in {"bool", "checkbox"}:
            return CheckEntry(tr(field.label), value)
        if kind == "combo" or declared.items or field.items:
            return ChoiceEntry(field.items or declared.items, value, field.labels)
        if kind == "int":
            return IntegerEntry(value, special_zero=field.special_zero, suffix=field.suffix, **limits)
        if kind == "float" and field.restate is not None:
            return RestatedNumberEdit(value, field.restate, **limits)
        if kind == "float":
            return NumberEdit(value, special_zero=field.special_zero, scale=field.scale, **limits)
        if kind in {"file", "folder"}:
            return PathEdit(str(value or ""), folder=kind == "folder", file_filter=field.file_filter,
                            base_dir=self._base_dir, placeholder=field.special_zero)
        if field.numbers:
            return NumberListEdit(value, rows=field.numbers == "rows")
        return TextBlockEdit(value) if field.multiline else TextEdit(value)

    # -- behavior -----------------------------------------------------------
    def _set(self, field: Field, value: Any, **others: Any) -> None:
        if field.also is not None and self.block.get_property(field.name) != value:
            others = {**field.also(self.block, value), **others}
        values = {field.name: value, **others}
        if all(self.block.get_property(name) == new for name, new in values.items()):
            return
        for name, new in values.items():
            self.block.set_property(name, new)
        self.refresh_values(skip=field.name)
        self.refresh_visibility()
        self.changed.emit(field.name, value)

    def refresh_values(self, skip: str | None = None) -> None:
        """Show the block's values again (a preset may have changed several)."""
        for field, _label, editor in self._rows:
            if field.name != skip and hasattr(editor, "set_value"):
                with QtCore.QSignalBlocker(editor):
                    editor.set_value(self.block.get_property(field.name))

    def refresh_visibility(self) -> None:
        for field, label, editor in self._rows:
            shown = field.visible is None or bool(field.visible(self.block))
            editor.setVisible(shown)
            if label is not None:
                label.setVisible(shown)
            if shown:
                self.widgets[field.name] = editor
        for section, group in self._groups:
            group.setVisible(section.visible is None or bool(section.visible(self.block)))
        align_label_columns(self)
