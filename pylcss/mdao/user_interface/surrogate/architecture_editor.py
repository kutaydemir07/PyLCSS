# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Define a neural network for a surrogate, as a list of layers or as PyTorch code."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.translation import N_, tr, tr_message
from pylcss.user_interface.common.ui_kit import OutcomeLabel, PageTabs, field_hint

__all__ = ["ArchitectureEditor"]

_LAYERS, _CODE = 0, 1
_LABELS = {
    "linear": N_("Linear"),
    "resblock": N_("Residual block"),
    "layernorm": N_("Layer normalization"),
    "batchnorm": N_("Batch normalization"),
    "dropout": N_("Dropout"),
    "activation": N_("Activation"),
}
_ACTIVATIONS = {
    "silu": "SiLU",
    "gelu": "GELU",
    "relu": "ReLU",
    "leaky_relu": "Leaky ReLU",
    "elu": "ELU",
    "mish": "Mish",
    "tanh": "Tanh",
    "sigmoid": "Sigmoid",
    "none": N_("None"),
}
# Names that earlier versions accepted.
_SAME_ACTIVATION = {
    "swish": "silu",
    "leakyrelu": "leaky_relu",
    "logistic": "sigmoid",
    "identity": "none",
    "linear": "none",
}
_WITH_UNITS = ("linear", "resblock")
_WITH_ACTIVATION = ("linear", "resblock", "activation")
_WITH_DROPOUT = ("linear", "resblock", "dropout")
_NEW_LAYERS = {
    "linear": {"units": 64, "activation": "silu", "dropout": 0.0},
    "resblock": {"units": 64, "activation": "silu", "dropout": 0.0},
    "layernorm": {},
    "dropout": {"dropout": 0.1},
}
# On six engineering functions, with 100 and 500 samples, the first one had 10 to 60 %
# less error than wider networks, residual networks and random Fourier features.
_TEMPLATES = {
    N_("Three linear layers"): [("linear", 64)] * 3,
    N_("Residual network"): [("linear", 64), ("resblock", 64), ("resblock", 64)],
}
_CODE_TEMPLATE = '''class Surrogate(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, out_features),
        )

    def forward(self, x):
        return self.net(x)
'''


class ArchitectureEditor(QtWidgets.QWidget):
    """The layers or the code of a network, and how it is trained."""

    def __init__(self, port_counts: Callable[[], tuple[int, int]] = lambda: (4, 1)) -> None:
        super().__init__()
        self._port_counts = port_counts
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        self.modes = PageTabs()
        self.modes.addTab(self._layers_page(), tr("Layers"))
        self.modes.addTab(self._code_page(), tr("PyTorch code"))
        layout.addWidget(self.modes, 1)
        layout.addWidget(self._training_box())
        self._use_template(next(iter(_TEMPLATES)))

    # -- layers --------------------------------------------------------------------
    def _layers_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(0, 8, 0, 8)
        buttons = QtWidgets.QHBoxLayout()
        add = QtWidgets.QMenu(self)
        for kind in _NEW_LAYERS:
            add.addAction(tr(_LABELS[kind]), lambda kind=kind: self.add_layer(kind))
        self.btn_add = QtWidgets.QPushButton(tr("Add layer"))
        self.btn_add.setMenu(add)
        self.btn_remove = QtWidgets.QPushButton(tr("Remove"))
        self.btn_remove.clicked.connect(self.remove_layer)
        self.btn_up = QtWidgets.QPushButton(tr("Move up"))
        self.btn_up.clicked.connect(lambda: self.move_layer(-1))
        self.btn_down = QtWidgets.QPushButton(tr("Move down"))
        self.btn_down.clicked.connect(lambda: self.move_layer(1))
        templates = QtWidgets.QMenu(self)
        for name in _TEMPLATES:
            templates.addAction(tr(name), lambda name=name: self._use_template(name))
        self.btn_templates = QtWidgets.QPushButton(tr("Templates"))
        self.btn_templates.setMenu(templates)
        for button in (self.btn_add, self.btn_remove, self.btn_up, self.btn_down):
            buttons.addWidget(button)
        buttons.addStretch()
        buttons.addWidget(self.btn_templates)
        layout.addLayout(buttons)

        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            [tr("Layer"), tr("Units"), tr("Activation"), tr("Dropout")]
        )
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.horizontalHeader().setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(42)
        self.table.currentCellChanged.connect(lambda *_: self._allow_moves())
        layout.addWidget(self.table, 1)
        layout.addWidget(field_hint(tr("A linear layer to the outputs of the function follows.")))
        return page

    def _use_template(self, name: str) -> None:
        self.show_layers(
            [{"type": kind, **_NEW_LAYERS[kind], "units": units} for kind, units in _TEMPLATES[name]]
        )

    def show_layers(self, layers: list[Mapping[str, Any]], selected: int = -1) -> None:
        self.table.setRowCount(0)
        for layer in layers:
            self._append(layer)
        self.table.setCurrentCell(selected, 0)
        self._allow_moves()

    def layers(self) -> list[dict[str, Any]]:
        return [self._layer(row) for row in range(self.table.rowCount())]

    def add_layer(self, kind: str) -> None:
        """Insert a layer below the selected one, or at the end."""
        layers, row = self.layers(), self.table.currentRow()
        row = len(layers) if row < 0 else row + 1
        layers.insert(row, {"type": kind, **_NEW_LAYERS[kind]})
        self.show_layers(layers, row)

    def remove_layer(self) -> None:
        layers, row = self.layers(), self.table.currentRow()
        if 0 <= row < len(layers):
            del layers[row]
            self.show_layers(layers, min(row, len(layers) - 1))

    def move_layer(self, distance: int) -> None:
        layers, row = self.layers(), self.table.currentRow()
        target = row + distance
        if row >= 0 and 0 <= target < len(layers):
            layers[row], layers[target] = layers[target], layers[row]
            self.show_layers(layers, target)

    def _allow_moves(self) -> None:
        row, count = self.table.currentRow(), self.table.rowCount()
        self.btn_remove.setEnabled(row >= 0)
        self.btn_up.setEnabled(row > 0)
        self.btn_down.setEnabled(0 <= row < count - 1)

    def _append(self, layer: Mapping[str, Any]) -> None:
        kind = str(layer.get("type", "")).lower()
        row = self.table.rowCount()
        self.table.insertRow(row)
        name = QtWidgets.QTableWidgetItem(tr(_LABELS.get(kind, kind)))
        name.setData(QtCore.Qt.UserRole, kind)
        self.table.setItem(row, 0, name)
        if kind in _WITH_UNITS:
            units = QtWidgets.QSpinBox()
            units.setRange(1, 4096)
            units.setValue(int(layer.get("units", 64)))
            self.table.setCellWidget(row, 1, units)
        if kind in _WITH_ACTIVATION:
            activation = QtWidgets.QComboBox()
            for key, label in _ACTIVATIONS.items():
                activation.addItem(tr(label), key)
            key = str(layer.get("activation", "none")).lower()
            activation.setCurrentIndex(
                max(activation.findData(_SAME_ACTIVATION.get(key, key)), 0)
            )
            self.table.setCellWidget(row, 2, activation)
        if kind in _WITH_DROPOUT:
            dropout = QtWidgets.QDoubleSpinBox()
            dropout.setRange(0.0, 0.95)
            dropout.setSingleStep(0.05)
            dropout.setValue(float(layer.get("rate", layer.get("dropout", 0.0))))
            self.table.setCellWidget(row, 3, dropout)

    def _layer(self, row: int) -> dict[str, Any]:
        layer: dict[str, Any] = {"type": self.table.item(row, 0).data(QtCore.Qt.UserRole)}
        units, activation, dropout = (self.table.cellWidget(row, column) for column in (1, 2, 3))
        if units is not None:
            layer["units"] = units.value()
        if activation is not None:
            layer["activation"] = activation.currentData()
        if dropout is not None:
            layer["dropout"] = dropout.value()
        return layer

    # -- code ----------------------------------------------------------------------
    def _code_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(0, 8, 0, 8)
        layout.addWidget(
            field_hint(tr("Write a subclass of nn.Module that takes the numbers of inputs and outputs."))
        )
        self.code = QtWidgets.QPlainTextEdit(_CODE_TEMPLATE)
        self.code.setObjectName("CodeField")
        self.code.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        layout.addWidget(self.code, 1)
        row = QtWidgets.QHBoxLayout()
        self.btn_check = QtWidgets.QPushButton(tr("Check the code"))
        self.btn_check.clicked.connect(self.check_code)
        self.lbl_check = OutcomeLabel()
        self.code.textChanged.connect(lambda: self.lbl_check.set_outcome(""))
        row.addWidget(self.btn_check)
        row.addWidget(self.lbl_check, 1)
        layout.addLayout(row)
        return page

    def check_code(self) -> None:
        """Run the network once for as many inputs and outputs as the function has."""
        from pylcss.mdao.surrogate_modeling.custom_architecture import compile_custom_code

        try:
            compile_custom_code(self.code.toPlainText(), *self._port_counts())
        except Exception as exc:
            self.lbl_check.set_outcome(tr("The code fails: {e}", e=tr_message(exc)), "bad")
        else:
            self.lbl_check.set_outcome(tr("The code runs."), "good")

    # -- training ------------------------------------------------------------------
    def _training_box(self) -> QtWidgets.QWidget:
        box = QtWidgets.QGroupBox(tr("Training"))
        grid = QtWidgets.QGridLayout(box)
        self.combo_optimizer = QtWidgets.QComboBox()
        self.combo_optimizer.addItems(["AdamW", "Adam", "SGD", "RMSprop"])
        self.spin_rate = _decimal_box(1e-6, 1.0, 0.003, 6, 0.001)
        self.spin_decay = _decimal_box(0.0, 0.1, 1e-4, 5, 1e-4)
        self.spin_batch = _number_box(1, 4096, 32)
        self.spin_epochs = _number_box(1, 100_000, 1000)
        self.spin_epochs.setToolTip(tr("Passes through the samples, at most"))
        self.spin_patience = _number_box(1, 10_000, 100)
        self.spin_patience.setToolTip(tr("Stop after this many epochs without a smaller error."))
        fields = (
            (tr("Optimizer"), self.combo_optimizer),
            (tr("Learning rate"), self.spin_rate),
            (tr("Weight decay"), self.spin_decay),
            (tr("Batch size"), self.spin_batch),
            (tr("Epochs"), self.spin_epochs),
            (tr("Patience"), self.spin_patience),
        )
        for number, (name, field) in enumerate(fields):
            row, column = divmod(number, 3)
            grid.addWidget(QtWidgets.QLabel(name), row, 2 * column)
            grid.addWidget(field, row, 2 * column + 1)
            grid.setColumnStretch(2 * column + 1, 1)
        return box

    # -- settings ------------------------------------------------------------------
    def get_config(self) -> dict[str, Any]:
        """Return the settings as projects store them and the training reads them."""
        return {
            "custom_arch_mode": "visual" if self.modes.currentIndex() == _LAYERS else "code",
            "custom_spec": {"layers": self.layers()},
            "custom_code": self.code.toPlainText().strip(),
            "optimizer": self.combo_optimizer.currentText(),
            "learning_rate": self.spin_rate.value(),
            "weight_decay": self.spin_decay.value(),
            "epochs": self.spin_epochs.value(),
            "batch_size": self.spin_batch.value(),
            "patience": self.spin_patience.value(),
        }

    def set_config(self, config: Mapping[str, Any]) -> None:
        """Show saved settings; missing ones stay as they are."""
        mode = config.get("custom_arch_mode", "visual")
        self.modes.setCurrentIndex(_LAYERS if mode == "visual" else _CODE)
        layers = config.get("custom_spec", {}).get("layers")
        if layers is not None:
            self.show_layers(layers)
        if "custom_code" in config:
            self.code.setPlainText(config["custom_code"])
        self.combo_optimizer.setCurrentIndex(
            max(self.combo_optimizer.findText(config.get("optimizer", "")), 0)
        )
        for key, field in (
            ("learning_rate", self.spin_rate),
            ("weight_decay", self.spin_decay),
            ("epochs", self.spin_epochs),
            ("batch_size", self.spin_batch),
            ("patience", self.spin_patience),
        ):
            if key in config:
                field.setValue(config[key])


def _number_box(lowest: int, highest: int, value: int) -> QtWidgets.QSpinBox:
    box = QtWidgets.QSpinBox()
    box.setRange(lowest, highest)
    box.setValue(value)
    return box


def _decimal_box(
    lowest: float, highest: float, value: float, decimals: int, step: float
) -> QtWidgets.QDoubleSpinBox:
    box = QtWidgets.QDoubleSpinBox()
    box.setDecimals(decimals)
    box.setRange(lowest, highest)
    box.setSingleStep(step)
    box.setValue(value)
    return box
