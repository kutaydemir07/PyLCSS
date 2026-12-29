# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Add CalculiX keywords to the model or to a step of the input file."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.cae.solver_backends.calculix_keywords import LAST_STEP, MODEL, STEP, keyword_problem
from pylcss.cae.studies.model import Study
from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.theme_manager import set_look

_SHOWN_DATA_LINES = 6  # Of a keyword in the input file.
_Place = tuple[str, int]


class KeywordDialog(QtWidgets.QDialog):
    """One text for each place on the left, and the input file of the last run on the right."""

    def __init__(self, study: Study, input_file: str = "", parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("CalculiX keywords"))
        self.resize(980, 620)
        self._texts: dict[_Place, str] = {}
        for edit in study.keyword_edits:
            place = (MODEL, 0) if edit.get("action") == MODEL else (STEP, int(edit.get("step_index", 0)))
            self._texts[place] = "\n".join(filter(None, (self._texts.get(place), str(edit.get("text") or "").strip("\n"))))

        self._places, labels = zip(*_places(study, self._texts))
        self.place = QtWidgets.QComboBox()
        self.place.addItems(labels)
        self.text = _code_field()
        self.text.setPlaceholderText("*CONTROLS, PARAMETERS=TIME INCREMENTATION")
        self.problem = QtWidgets.QLabel()
        self.problem.setWordWrap(True)
        set_look(self.problem, tone="bad")
        self.problem.hide()
        self.input_file = _code_field()
        self.input_file.setReadOnly(True)
        self.input_file.setPlaceholderText(tr("The input file is shown here after a run."))
        self.input_file.setPlainText("\n".join(_outline(input_file)))

        editor = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(editor)
        column.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel(tr("Add to")))
        row.addWidget(self.place, 1)
        column.addLayout(row)
        column.addWidget(self.text, 1)
        column.addWidget(self.problem)
        reference = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(reference)
        column.setContentsMargins(0, 0, 0, 0)
        title = QtWidgets.QLabel(tr("Input file of the last run"))
        title.setFixedHeight(self.place.sizeHint().height())
        column.addWidget(title)
        column.addWidget(self.input_file, 1)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.addWidget(editor)
        splitter.addWidget(reference)
        splitter.setHandleWidth(12)
        splitter.setSizes([480, 480])
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(splitter, 1)
        layout.addWidget(buttons)

        used = [row for row, place in enumerate(self._places) if self._texts.get(place)]
        self.place.setCurrentIndex(used[0] if used else len(self._places) - 1)
        self._shown: _Place = self._places[self.place.currentIndex()]
        self.text.setPlainText(self._texts.get(self._shown, ""))
        self.place.currentIndexChanged.connect(self._show_place)
        self.text.setFocus()

    def edits(self) -> list[dict[str, Any]]:
        """The texts as the study stores them."""
        self._texts[self._shown] = self.text.toPlainText().strip("\n")
        return [
            {"action": action, **({} if action == MODEL else {"step_index": step}), "text": text}
            for (action, step), text in self._texts.items() if text.strip()
        ]

    def accept(self) -> None:
        for edit in self.edits():
            problem = keyword_problem(edit["text"])
            if problem:
                self.place.setCurrentIndex(self._places.index((edit["action"], edit.get("step_index", 0))))
                self.problem.setText(tr_message(problem))
                self.problem.show()
                return
        super().accept()

    def _show_place(self) -> None:
        self._texts[self._shown] = self.text.toPlainText().strip("\n")
        self._shown = self._places[self.place.currentIndex()]
        self.text.setPlainText(self._texts.get(self._shown, ""))
        self.problem.hide()


def _code_field() -> QtWidgets.QPlainTextEdit:
    field = QtWidgets.QPlainTextEdit()
    field.setObjectName("CodeField")
    field.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
    return field


def _places(study: Study, texts: dict[_Place, str]) -> Iterator[tuple[_Place, str]]:
    yield (MODEL, 0), tr("Model, before the first step")
    offered = set()
    if study.solver.get_property("analysis_type") == "Multi-Step":
        for number, step in enumerate(study.solver.get_property("analysis_steps") or []):
            offered.add(number)
            yield (STEP, number), tr("Step {number}: {name}", number=number + 1, name=step.get("name") or "")
    else:
        offered.add(LAST_STEP)
        yield (STEP, LAST_STEP), tr("Analysis step")
    for action, number in texts:
        if action == STEP and number not in offered:
            yield (STEP, number), tr("Step {number} of the input file", number=number + 1)


def _outline(path: str) -> Iterator[str]:
    """The input file without most of its node and element lines."""
    if not path or not Path(path).is_file():
        return
    hidden = data_lines = 0
    with open(path, encoding="utf-8", errors="replace") as stream:
        for line in stream:
            data_lines = 0 if line.startswith("*") else data_lines + 1
            if data_lines > _SHOWN_DATA_LINES:
                hidden += 1
                continue
            if hidden:
                yield tr("** {count:,} more lines", count=hidden)
                hidden = 0
            yield line.rstrip("\n")
