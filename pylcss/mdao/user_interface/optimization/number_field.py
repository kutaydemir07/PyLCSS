# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""An entry for a number of any size, such as 1e-6."""

from __future__ import annotations

from collections.abc import Callable

from PySide6 import QtCore, QtWidgets

from pylcss.cae.user_interface.number_input import (
    clear_entry_notice,
    format_number,
    parse_decimal,
    show_entry_notice,
)
from pylcss.translation import tr, tr_message

__all__ = ["NumberField"]


class NumberField(QtWidgets.QLineEdit):
    """Takes the entry on Enter or when the focus leaves, if ``check`` accepts it.

    ``check`` raises ``ValueError`` for a wrong value. The field then says why and keeps
    the old value. ``empty`` is shown instead of ``None``, which an empty entry stands for.
    """

    committed = QtCore.Signal(object)
    notice_changed = QtCore.Signal(str)

    def __init__(
        self,
        value: float | None,
        check: Callable[[float | None], object],
        *,
        empty: str = "",
    ) -> None:
        super().__init__()
        self._check = check
        self._optional = bool(empty)
        self.refused = False  # whether the last entry was not taken
        self.setPlaceholderText(empty)
        self.set_value(value)
        self.textEdited.connect(lambda _text: clear_entry_notice(self))
        self.editingFinished.connect(self._commit)

    def value(self) -> float | None:
        return self._value

    def set_value(self, value: float | None) -> None:
        self._value = value
        self.setText(self._shown())

    def _shown(self) -> str:
        return "" if self._value is None else format_number(self._value)

    def _commit(self) -> None:
        text = self.text().strip()
        if text == self._shown():
            return
        self.refused = False
        try:
            value = None if not text and self._optional else parse_decimal(text)
            self._check(value)
        except ValueError as exc:
            self.refused = True
            self.setText(self._shown())
            kept = self._shown() or self.placeholderText()
            show_entry_notice(
                self, tr("{reason} {value} was kept.", reason=tr_message(exc), value=kept)
            )
            return
        self.set_value(value)
        self.committed.emit(value)
