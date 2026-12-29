# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The answer at the top of the settings column: what was found and how sure it is."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.language import listed
from pylcss.user_interface.common.ui_kit import Notice

from .results import SolutionResult, good_share

__all__ = ["OUTDATED_TEXT", "ResultCard"]

OUTDATED_TEXT = tr("The model or a setting changed. Compute again to update.")


class ResultCard(QtWidgets.QWidget):
    """The table below the plots shows the ranges; the card says what they are worth."""

    seed_reused = QtCore.Signal(int)
    test_wanted = QtCore.Signal()

    def __init__(self) -> None:
        super().__init__()
        self._seed: int | None = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 6)
        layout.setSpacing(4)
        self.lbl_outdated = Notice(OUTDATED_TEXT)
        self.lbl_headline = _label("GroupTitle")
        self.lbl_share = _label("ResultHighlightValue")
        self.lbl_share_note = _label("FieldHint")
        self.lbl_detail = _label("")
        self.lbl_note = _label("FieldHint")
        self.lbl_facts = _label("FieldHint")
        self.btn_test = QtWidgets.QPushButton(tr("Test this box"))
        self.btn_test.setToolTip(tr("Evaluate random designs in the box and count the good ones"))
        self.btn_test.clicked.connect(self.test_wanted)
        self.btn_reuse_seed = QtWidgets.QPushButton(tr("Keep this seed"))
        self.btn_reuse_seed.setObjectName("LinkButton")
        self.btn_reuse_seed.setCursor(QtCore.Qt.PointingHandCursor)
        self.btn_reuse_seed.setToolTip(tr("Use the same seed again, so that the next run repeats this one."))
        self.btn_reuse_seed.clicked.connect(lambda: self.seed_reused.emit(self._seed))
        for label in (self.lbl_outdated, self.lbl_headline, self.lbl_share, self.lbl_share_note,
                      self.lbl_detail, self.lbl_note):
            layout.addWidget(label)
        layout.addWidget(self.btn_test, 0, QtCore.Qt.AlignLeft)
        layout.addWidget(self.lbl_facts)
        layout.addWidget(self.btn_reuse_seed, 0, QtCore.Qt.AlignLeft)
        self.show_message("")

    def show_message(self, headline: str, detail: str = "", *, can_test: bool = False) -> None:
        """Show a state without a result."""
        self._set_texts(headline, detail=detail)
        self.lbl_outdated.hide()
        self.btn_test.setVisible(can_test)
        self.setVisible(bool(headline or detail))

    def show_result(
        self, result: SolutionResult, *, outdated: bool, edited: bool = False, can_test: bool = False, note: str = ""
    ) -> None:
        """Show a run; *edited* says that the box on the plots is no longer the one of the run."""
        headline, detail = tr_message(result.headline), tr_message(result.detail)
        share = share_note = ""
        if edited:
            headline = tr("Box changed by hand")
            detail = tr("Its share of good designs is not known.")
        elif result.share is not None:
            share = f"\u2265 {good_share(result.share)}"
            share_note = tr("of the designs in the box are good ({confidence:.0f}% confidence, {checks:,} checks)",
                            confidence=100.0 * result.confidence, checks=result.checks)
        facts = []
        if result.evaluations:
            facts.append(tr("{evaluations:,} evaluations", evaluations=result.evaluations))
        if result.elapsed:
            facts.append(f"{result.elapsed:.2f} s")
        if result.seed is not None:
            facts.append(tr("seed {seed}", seed=result.seed) if facts else tr("Seed {seed}", seed=result.seed))
        notes = [note] if edited else [note, tr_message(result.narrow_note), tr_message(result.spread_note)]
        self._set_texts(headline, share, share_note, detail, "\n".join(filter(None, notes)), listed(facts),
                        result.seed)
        self.lbl_outdated.setVisible(outdated)
        self.lbl_share.setEnabled(not outdated)
        self.btn_test.setVisible(can_test)
        self.show()

    def _set_texts(self, headline, share="", share_note="", detail="", note="", facts="", seed=None) -> None:
        for label, text in (
            (self.lbl_headline, headline),
            (self.lbl_share, share),
            (self.lbl_share_note, share_note),
            (self.lbl_detail, detail),
            (self.lbl_note, note),
            (self.lbl_facts, facts),
        ):
            label.setText(text)
            label.setVisible(bool(text))
        self._seed = seed
        self.btn_reuse_seed.setVisible(seed is not None)


def _label(name: str) -> QtWidgets.QLabel:
    label = QtWidgets.QLabel()
    label.setObjectName(name)
    label.setWordWrap(True)
    return label
