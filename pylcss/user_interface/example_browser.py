# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Browser for the examples that come with PyLCSS."""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import N_, tr, tr_message
from pylcss.user_interface.common.choices import shown_value
from pylcss.user_interface.common.grouped_list import GroupedList
from pylcss.user_interface.common.language import in_reading_direction, margins, start_side


_REPO_ROOT = Path(__file__).resolve().parents[2]
_GROUPS = (N_("Getting started"), N_("Engineering"), N_("Verification"))
# Shown in this order. Each text comes from the example file itself.
_SECTIONS = (
    ("loads", N_("Loads and conditions")),
    ("design_variables", N_("Design variables")),
    ("limits", N_("Constraints and objective")),
    ("published", N_("Published result")),
    ("result", N_("PyLCSS result")),
    ("simplifications", N_("Simplifications")),
)


@dataclass(frozen=True, slots=True)
class ExampleSummary:
    """What the browser shows before an example is opened."""

    path: Path
    group: str
    title: str
    analysis: str
    problem: str
    loads: tuple[str, ...] = ()
    design_variables: tuple[str, ...] = ()
    limits: tuple[str, ...] = ()
    published: tuple[str, ...] = ()
    result: tuple[str, ...] = ()
    simplifications: tuple[str, ...] = ()
    sources: tuple[tuple[str, str], ...] = ()

    def searchable_text(self) -> str:
        parts = [tr(self.group), self.analysis]
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, str):
                parts.append(tr_message(value))
            elif isinstance(value, tuple):
                parts.extend(tr_message(item if isinstance(item, str) else item[0]) for item in value)
        return " ".join(parts).casefold()


def _text_list(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return ()
    return tuple(str(item).strip() for item in value if str(item).strip())


def _sources(value: Any) -> tuple[tuple[str, str], ...]:
    """Return (name, address) pairs; only web addresses become links."""
    sources = []
    for item in value if isinstance(value, list) else ():
        if isinstance(item, Mapping) and str(item.get("name") or "").strip():
            url = str(item.get("url") or "").strip()
            sources.append((str(item["name"]).strip(), url if url.startswith("https://") else ""))
    return tuple(sources)


def _summary(path: Path, info: Mapping[str, Any], *, title: str, analysis: str) -> ExampleSummary:
    group = str(info.get("group") or "")
    return ExampleSummary(
        path=path,
        group=group if group in _GROUPS else tr("Engineering"),
        title=str(info.get("title") or title),
        analysis=analysis,
        problem=str(info.get("problem") or ""),
        sources=_sources(info.get("sources")),
        **{name: _text_list(info.get(name)) for name, _heading in _SECTIONS},
    )


def _study_analysis(data: Mapping[str, Any]) -> str:
    """Name of the analysis, found without building any geometry."""
    kind = str(data.get("kind") or "")
    if kind == "fea":
        solver = data.get("solver") if isinstance(data.get("solver"), dict) else {}
        analysis = str(solver.get("analysis_type") or "Static Structural")
        names = {"Static Structural": tr("FEA"), "Modal": tr("Modal analysis")}
        return names.get(analysis) or shown_value(analysis)
    return {
        "crash": tr("Crash"),
        "topopt": tr("Topology optimization"),
        "generative": tr("Generative design"),
        "cfd": tr("CFD"),
        "shape_opt": tr("Shape optimization"),
        "size_opt": tr("Size optimization"),
        "lattice": tr("Lattice infill"),
    }.get(kind) or tr("Study")


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _load_cad_examples() -> list[ExampleSummary]:
    examples = []
    for path in sorted((_REPO_ROOT / "data" / "cad_environment").rglob("*.study")):
        data = _read_json(path)
        if data is None or data.get("format") != "pylcss-study":
            continue
        info = data.get("info") if isinstance(data.get("info"), dict) else {}
        examples.append(
            _summary(path, info, title=str(data.get("name") or path.stem), analysis=_study_analysis(data))
        )
    return examples


def _load_modeling_examples() -> list[ExampleSummary]:
    examples = []
    for path in sorted((_REPO_ROOT / "data" / "modeling_environment").glob("*.json")):
        data = _read_json(path)
        if data is None:
            continue
        info = {name[1:]: value for name, value in data.items() if name.startswith("_")}
        systems = data.get("systems") if isinstance(data.get("systems"), list) else []
        count = len(systems)
        analysis = tr("System model") if count < 2 else tr("System model, {count} systems", count=count)
        examples.append(_summary(path, info, title=path.stem, analysis=analysis))
    return examples


def bundled_examples(kind: str) -> list[ExampleSummary]:
    """Return bundled examples for ``design``, ``modeling`` or ``all``."""
    examples = []
    if kind in ("design", "all"):
        examples += _load_cad_examples()
    if kind != "design":
        examples += _load_modeling_examples()
    return sorted(examples, key=lambda example: _GROUPS.index(example.group))


def _details_html(example: ExampleSummary) -> str:
    esc = html.escape

    def shown(text: str) -> str:
        return esc(tr_message(text))

    parts = [f"<h3>{tr('Problem')}</h3><p>{shown(example.problem)}</p>"] if example.problem else []
    for name, heading in _SECTIONS:
        items = getattr(example, name)
        if items:
            rows = "".join(f"<li>{shown(item)}</li>" for item in items)
            parts.append(f"<h3>{tr(heading)}</h3><ul>{rows}</ul>")
    if example.sources:
        rows = "".join(
            f'<li><a href="{esc(url, quote=True)}">{shown(name)}</a></li>' if url else f"<li>{shown(name)}</li>"
            for name, url in example.sources
        )
        parts.append(f"<h3>{tr('Sources')}</h3><ul>{rows}</ul>")
    return "".join(parts)


class ExampleBrowserDialog(QtWidgets.QDialog):
    """Choose an example after reading its problem, limits and results."""

    def __init__(self, kind: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._examples = bundled_examples(kind)
        self._selected_path: Path | None = None
        self.setWindowTitle(tr("Examples"))
        self.resize(1080, 650)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(14, 14, 14, 14)
        outer.setSpacing(12)
        self._search = search = QtWidgets.QLineEdit()
        search.setPlaceholderText(tr("Search examples"))
        search.setClearButtonEnabled(True)
        outer.addWidget(search)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self._tree = GroupedList()
        self._tree.follow_keys_of(search)
        self._tree.setObjectName("ExampleList")
        self._tree.setColumnCount(2)
        self._tree.setHeaderHidden(True)
        self._tree.setRootIsDecorated(False)
        self._tree.setItemsExpandable(False)
        self._tree.setIndentation(0)
        self._tree.setColumnWidth(0, 330)
        splitter.addWidget(self._tree)

        detail = QtWidgets.QWidget()
        detail_layout = QtWidgets.QVBoxLayout(detail)
        detail_layout.setContentsMargins(margins(16, 6, 0, 0))
        self._title = QtWidgets.QLabel()
        self._title.setObjectName("PageTitle")
        self._title.setWordWrap(True)
        detail_layout.addWidget(self._title)
        self._analysis = QtWidgets.QLabel()
        self._analysis.setObjectName("PageSubtitle")
        self._analysis.setWordWrap(True)
        detail_layout.addWidget(self._analysis)
        self._details = QtWidgets.QTextBrowser()
        self._details.setObjectName("ExampleDetails")
        self._details.setOpenExternalLinks(True)
        self._details.document().setDefaultStyleSheet(
            "h3 { font-size: 13px; font-weight: 600; margin: 14px 0 3px; } p { margin: 0; }"
            f"ul {{ margin: 0; -qt-list-indent: 0; margin-{start_side()}: 14px; }}"
            "li { margin: 2px 0; }"
        )
        detail_layout.addWidget(self._details, 1)
        splitter.addWidget(detail)
        splitter.setSizes([540, 520])
        splitter.setChildrenCollapsible(False)
        outer.addWidget(splitter, 1)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Open | QtWidgets.QDialogButtonBox.Cancel
        )
        self._open_button = buttons.button(QtWidgets.QDialogButtonBox.Open)
        self._open_button.setText(tr("Open"))
        self._open_button.setEnabled(False)
        buttons.accepted.connect(self._accept_selection)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

        self._populate()
        self._tree.currentItemChanged.connect(self._show_item)
        self._tree.itemActivated.connect(lambda *_args: self._accept_selection())
        search.textChanged.connect(self._filter)
        if self._tree.topLevelItemCount():
            self._tree.setCurrentItem(self._tree.topLevelItem(0).child(0))

    @property
    def selected_path(self) -> Path | None:
        return self._selected_path

    def _populate(self) -> None:
        groups: dict[str, QtWidgets.QTreeWidgetItem] = {}
        for index, example in enumerate(self._examples):
            group = groups.get(example.group)
            if group is None:
                group = QtWidgets.QTreeWidgetItem([tr(example.group), ""])
                group.setFlags(QtCore.Qt.ItemIsEnabled)
                font = group.font(0)
                font.setWeight(QtGui.QFont.DemiBold)
                group.setFont(0, font)
                groups[example.group] = group
                self._tree.addTopLevelItem(group)
                group.setFirstColumnSpanned(True)
                group.setExpanded(True)
            child = QtWidgets.QTreeWidgetItem([tr_message(example.title), example.analysis])
            child.setForeground(1, self.palette().color(QtGui.QPalette.PlaceholderText))
            child.setData(0, QtCore.Qt.UserRole, index)
            group.addChild(child)

    def _show_item(
        self,
        current: QtWidgets.QTreeWidgetItem | None,
        _previous: QtWidgets.QTreeWidgetItem | None,
    ) -> None:
        index = current.data(0, QtCore.Qt.UserRole) if current is not None else None
        if not isinstance(index, int):
            self._selected_path = None
            self._open_button.setEnabled(False)
            self._title.clear()
            self._analysis.clear()
            self._details.clear()
            return
        example = self._examples[index]
        self._selected_path = example.path
        self._open_button.setEnabled(True)
        self._title.setText(tr_message(example.title))
        self._analysis.setText(example.analysis)
        self._details.setHtml(in_reading_direction(_details_html(example)))

    def _filter(self, text: str) -> None:
        needle = text.strip().casefold()
        first_match = None
        for group_index in range(self._tree.topLevelItemCount()):
            group = self._tree.topLevelItem(group_index)
            visible_children = 0
            for child_index in range(group.childCount()):
                child = group.child(child_index)
                example = self._examples[child.data(0, QtCore.Qt.UserRole)]
                visible = not needle or needle in example.searchable_text()
                child.setHidden(not visible)
                visible_children += int(visible)
                if visible and first_match is None:
                    first_match = child
            group.setHidden(visible_children == 0)
            if visible_children:
                group.setExpanded(True)

        # Open must never act on an example that the search has hidden.
        current = self._tree.currentItem()
        if current is None or current.isHidden() or current.parent() is None:
            self._tree.setCurrentItem(first_match)
        if first_match is None:
            self._title.setText(tr("No matching example"))

    def _accept_selection(self) -> None:
        if self._selected_path is not None:
            self.accept()


def choose_bundled_example(
    kind: str,
    parent: QtWidgets.QWidget | None = None,
) -> Path | None:
    """Open the browser and return the chosen file path."""
    dialog = ExampleBrowserDialog(kind, parent)
    return dialog.selected_path if dialog.exec() else None


__all__ = [
    "ExampleBrowserDialog",
    "ExampleSummary",
    "bundled_examples",
    "choose_bundled_example",
]
