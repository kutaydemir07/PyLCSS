# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The settings of a solver that seldom need a change."""

from __future__ import annotations

from dataclasses import replace

from PySide6 import QtCore, QtWidgets

from pylcss.mdao.optimization import Settings
from pylcss.translation import tr
from pylcss.user_interface.common.choices import choose
from pylcss.user_interface.common.ui_kit import FormRows, Notice

from .number_field import NumberField
from .setting_fields import MORE_FIELDS, SCALE_NAMES, SettingField

__all__ = ["MoreSettings"]


class MoreSettings(QtWidgets.QWidget):
    """The fields that the solver reads. ``edited`` gives the key and the new value."""

    edited = QtCore.Signal(str, object)

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self._settings = settings
        self.editors: dict[str, NumberField | QtWidgets.QComboBox] = {}
        self._form = FormRows()
        for field in MORE_FIELDS:
            label = QtWidgets.QLabel(field.label)
            editor = self._editor(field)
            for widget in (label, editor):
                widget.setToolTip(field.tip)
            editor.setAccessibleName(field.label)
            self._form.addRow(label, editor)
            self.editors[field.key] = editor
        self.lbl_notice = Notice()  # why an entry was refused
        self.lbl_notice.hide()
        self.btn_reset = QtWidgets.QPushButton(tr("Restore defaults"))
        self.btn_reset.clicked.connect(self._reset)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addLayout(self._form)
        layout.addWidget(self.lbl_notice)
        layout.addWidget(self.btn_reset, 0, QtCore.Qt.AlignLeft)
        self.show_settings(settings)

    def _editor(self, field: SettingField) -> NumberField | QtWidgets.QComboBox:
        if field.key == "scaling_mode":
            combo = QtWidgets.QComboBox()
            for mode, name in SCALE_NAMES.items():
                combo.addItem(name, mode)
            combo.currentIndexChanged.connect(lambda _index: self.edited.emit(field.key, combo.currentData()))
            return combo
        edit = NumberField(
            getattr(self._settings, field.key),
            lambda number: replace(self._settings, **{field.key: number}),
            empty=field.empty,
        )
        edit.committed.connect(lambda number: self.edited.emit(field.key, number))
        edit.notice_changed.connect(self._show_notice)
        edit.setProperty("entryNoticeLabel", True)  # the line below shows it, so no tooltip
        return edit

    def show_settings(self, settings: Settings) -> None:
        self._settings = settings
        defaults, changed = Settings(), False
        for field in MORE_FIELDS:
            editor, value = self.editors[field.key], getattr(settings, field.key)
            with QtCore.QSignalBlocker(editor):
                if isinstance(editor, NumberField):
                    editor.set_value(value)
                else:
                    choose(editor, value)
            read = settings.method in field.methods
            self._form.setRowVisible(editor, read)
            changed |= read and value != getattr(defaults, field.key)
        self.btn_reset.setVisible(changed)

    def _show_notice(self, text: str) -> None:
        self.lbl_notice.setText(text)
        self.lbl_notice.setVisible(bool(text))

    def _reset(self) -> None:
        defaults = Settings()
        self._show_notice("")
        for field in MORE_FIELDS:
            if self._settings.method in field.methods:
                self.edited.emit(field.key, getattr(defaults, field.key))
