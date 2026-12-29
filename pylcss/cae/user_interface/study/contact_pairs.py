# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Connection type of named part pairs in an FEA assembly.

Like Ansys contact regions: the automatic search connects every touching
pair with the study's connection type, and a row here sets another type
(Bonded, Frictionless, Frictional or None) for one pair.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from PySide6 import QtCore, QtWidgets

from pylcss.cae.solver_backends.calculix_connections import (
    DEFAULT_PAIR_TYPE,
    PAIR_CONNECTION_TYPES,
)
from pylcss.cae.studies.settings import SettingsBlock
from pylcss.translation import tr, tr_name
from pylcss.user_interface.common.choices import shown_value
from pylcss.user_interface.common.language import listed

from .entries import NumberEdit

_HEADERS = (tr("Pair"), tr("Type"), tr("Friction"), "")


def _key(first: str, second: str) -> frozenset[str]:
    return frozenset((str(first).casefold(), str(second).casefold()))


class ContactPairTable(QtWidgets.QWidget):
    """One row per part pair: type, friction coefficient and a remove button."""

    def __init__(
        self,
        block: SettingsBlock,
        part_names: Sequence[str],
        commit: Callable[[list[dict[str, Any]]], None],
        parent: QtWidgets.QWidget | None = None,
        *,
        selection_sets: dict | None = None,
    ) -> None:
        super().__init__(parent)
        self.block = block
        self._part_names = [str(name) for name in part_names]
        self._commit = commit
        self._selection_sets = selection_sets if selection_sets is not None else {}
        self._pairs: list[dict[str, Any]] = []
        self._built = False
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self._grid_host = QtWidgets.QWidget()
        self._grid = QtWidgets.QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(6)
        self._grid.setVerticalSpacing(4)
        self._grid.setColumnStretch(0, 1)
        layout.addWidget(self._grid_host)
        self._empty = QtWidgets.QLabel(tr("Every touching pair uses the connection type above."))
        self._empty.setWordWrap(True)
        self._empty.setEnabled(False)
        layout.addWidget(self._empty)
        self._add = QtWidgets.QPushButton(tr("Add pair"))
        self._add.setToolTip(tr("Set the connection type of one part pair."))
        self._add.clicked.connect(self._show_add_menu)
        layout.addWidget(self._add, alignment=QtCore.Qt.AlignLeft)
        self.set_value(block.get_property("contact_pairs"))

    # -- value -------------------------------------------------------------
    def set_value(self, value: Any) -> None:
        pairs = [dict(pair) for pair in value or [] if isinstance(pair, dict)]
        if self._built and pairs == self._pairs:
            return
        self._pairs = pairs
        self._rebuild()

    def _changed(self) -> None:
        self._rebuild()
        self._commit([dict(pair) for pair in self._pairs])

    # -- rows --------------------------------------------------------------
    def _rebuild(self) -> None:
        self._built = True
        while self._grid.count():
            widget = self._grid.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._grid_host.setVisible(bool(self._pairs))
        self._empty.setVisible(not self._pairs)
        self._add.setEnabled(bool(self.free_pairs()))
        if not self._pairs:
            return
        for column, title in enumerate(_HEADERS):
            header = QtWidgets.QLabel(title)
            header.setEnabled(False)
            self._grid.addWidget(header, 0, column)
        for row, pair in enumerate(self._pairs, start=1):
            names = [tr_name(name) for name in pair.get("parts") or []]
            name = QtWidgets.QLabel(" – ".join(names))
            name.setWordWrap(True)
            name.setToolTip(tr("{first} and {second}", first=names[0], second=names[1])
                            if len(names) == 2 else listed(names))
            self._grid.addWidget(name, row, 0)
            pair_type = str(pair.get("type") or "")
            kind = QtWidgets.QComboBox()
            options = list(PAIR_CONNECTION_TYPES)
            if pair_type not in options:
                options.append(pair_type)
            for option in options:
                kind.addItem(shown_value(option), option)
            kind.setCurrentIndex(max(0, kind.findData(pair_type)))
            kind.currentIndexChanged.connect(
                lambda _index, r=row - 1, w=kind: self._set_field(r, "type", w.currentData())
            )
            self._grid.addWidget(kind, row, 1)
            friction = NumberEdit(pair.get("friction", 0.0), minimum=0.0)
            friction.setEnabled(pair_type == "Frictional")
            friction.setToolTip(tr("Coulomb friction coefficient of a frictional pair."))
            friction.setFixedWidth(64)
            friction.committed.connect(
                lambda number, r=row - 1: self._set_field(r, "friction", float(number))
            )
            self._grid.addWidget(friction, row, 2)
            remove = QtWidgets.QToolButton()
            remove.setText("✕")
            remove.setAutoRaise(True)
            remove.setToolTip(tr("Remove this pair. The two parts then use the connection type above."))
            remove.clicked.connect(lambda _checked=False, r=row - 1: self._remove(r))
            self._grid.addWidget(remove, row, 3)
            if len(names) == 2 and self._selection_sets and pair_type != "None":
                scopes = QtWidgets.QToolButton()
                scopes.setText(tr("Faces…"))
                scopes.setToolTip(tr("Limit the connection to named face selections."))
                scopes.clicked.connect(lambda _checked=False, r=row - 1: self._edit_scopes(r))
                self._grid.addWidget(scopes, row, 4)

    def _edit_scopes(self, row: int) -> None:
        pair = self._pairs[row]
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle(tr("Assembly interface faces"))
        form = QtWidgets.QFormLayout(dialog)
        combos = []
        current = list(pair.get("selection_sets") or ()) + [None, None]
        for index, name in enumerate(pair["parts"]):
            combo = QtWidgets.QComboBox()
            combo.addItem(tr("Automatic"))
            for label, scope in self._selection_sets.items():
                if (scope.get_property("part") == name and scope.get_property("entity_type") == "Face"
                        and not scope.is_condition()):
                    combo.addItem(tr_name(label), label)
            combo.setCurrentIndex(max(0, combo.findData(current[index])))
            form.addRow(tr_name(name), combo)
            combos.append(combo)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self._set_field(row, "selection_sets", [combo.currentData() for combo in combos])

    # -- edits -------------------------------------------------------------
    def free_pairs(self) -> list[tuple[str, str]]:
        """Part pairs without a row yet."""
        listed = {_key(*pair.get("parts", ("", ""))[:2]) for pair in self._pairs}
        return [
            (first, second)
            for index, first in enumerate(self._part_names)
            for second in self._part_names[index + 1 :]
            if _key(first, second) not in listed
        ]

    def _show_add_menu(self) -> None:
        menu = QtWidgets.QMenu(self)
        for first, second in self.free_pairs():
            action = menu.addAction(tr("{first} and {second}", first=tr_name(first), second=tr_name(second)))
            action.triggered.connect(lambda _checked=False, a=first, b=second: self.add_pair(a, b))
        menu.exec(self._add.mapToGlobal(QtCore.QPoint(0, self._add.height())))

    def add_pair(self, first: str, second: str) -> None:
        """Add a row for *first* and *second* with the study's connection type."""
        if _key(first, second) not in {_key(*pair) for pair in self.free_pairs()}:
            return
        mode = str(self.block.get_property("assembly_connection") or "Automatic Bonded")
        try:
            friction = float(self.block.get_property("contact_friction") or 0.0)
        except (TypeError, ValueError):
            friction = 0.0
        self._pairs.append(
            {
                "parts": [first, second],
                "type": DEFAULT_PAIR_TYPE.get(mode, "Bonded"),
                "friction": friction,
            }
        )
        self._changed()

    def _set_field(self, row: int, name: str, value: Any) -> None:
        if self._pairs[row].get(name) == value:
            return
        self._pairs[row] = {**self._pairs[row], name: value}
        self._changed()

    def _remove(self, row: int) -> None:
        del self._pairs[row]
        self._changed()
