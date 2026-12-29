# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The window of the user guide."""

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import is_right_to_left, tr
from pylcss.user_interface.common.grouped_list import GroupedList
from pylcss.user_interface.common.language import in_reading_direction
from pylcss.user_interface.common.theme_manager import COLORS

from .guide import SECTIONS, TITLES, page_html, page_text, title_text


class HelpWidget(QtWidgets.QWidget):
    """The user guide: list of pages at the left, page at the right, search in titles and texts."""

    def __init__(self) -> None:
        super().__init__()
        self._current_key = TITLES[0]
        self._page_texts: dict[str, str] = {}
        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal, self)
        self._splitter.setHandleWidth(1)

        self._sidebar = QtWidgets.QWidget()
        self._sidebar.setObjectName("helpSidebar")
        self._sidebar.setMinimumWidth(200)
        side_layout = QtWidgets.QVBoxLayout(self._sidebar)
        side_layout.setContentsMargins(10, 12, 10, 10)
        side_layout.setSpacing(8)
        self._search = QtWidgets.QLineEdit()
        self._search.setPlaceholderText(tr("Search the user guide"))
        self._search.setClearButtonEnabled(True)
        self._search.textChanged.connect(self._find)
        side_layout.addWidget(self._search)
        self._tree = GroupedList()
        self._tree.follow_keys_of(self._search)
        self._tree.setHeaderHidden(True)
        self._tree.setIndentation(14)
        self._tree.setUniformRowHeights(True)
        self._tree.itemClicked.connect(self._on_tree_click)
        self._tree.currentItemChanged.connect(
            lambda current, _prev: self._on_tree_click(current, 0) if current is not None else None
        )
        side_layout.addWidget(self._tree, 1)

        self._browser = QtWidgets.QTextBrowser()
        self._browser.setOpenExternalLinks(True)
        self._browser.setObjectName("GuidePage")
        self._browser.document().setDocumentMargin(26)

        self._splitter.addWidget(self._sidebar)
        self._splitter.addWidget(self._browser)
        self._splitter.setSizes([240, 810])
        self._splitter.setCollapsible(0, False)
        self._splitter.setCollapsible(1, False)

        root.addWidget(self._splitter)

        self.build_tree()
        first = self._tree.topLevelItem(0).child(0)
        self._tree.setCurrentItem(first)
        self._show_page(self._current_key)

    def build_tree(self) -> None:
        self._tree.clear()
        for section, titles in SECTIONS.items():
            parent = QtWidgets.QTreeWidgetItem([title_text(section)])
            parent.setFlags(parent.flags() & ~QtCore.Qt.ItemIsSelectable)
            font = parent.font(0)
            font.setBold(True)
            parent.setFont(0, font)
            self._tree.addTopLevelItem(parent)
            for title in titles:
                item = QtWidgets.QTreeWidgetItem([title_text(title)])
                item.setData(0, QtCore.Qt.UserRole, title)
                parent.addChild(item)
            parent.setExpanded(True)

    def _find(self, query: str) -> None:
        """List the pages with *query* and open the best one."""
        self._filter_tree(query)
        words = query.strip().casefold()
        pages = [
            section.child(row)
            for section in map(self._tree.topLevelItem, range(self._tree.topLevelItemCount()))
            for row in range(section.childCount()) if not section.child(row).isHidden()
        ]
        if words and pages:
            in_title = [page for page in pages if words in page.text(0).casefold()]
            shown = self._tree.currentItem()
            if in_title or shown not in pages:
                self._tree.setCurrentItem((in_title or pages)[0])
        self._mark_words()

    def _mark_words(self) -> None:
        """Show where the searched words stand on the open page."""
        words, marks = self._search.text().strip(), []
        if words:
            look = QtGui.QTextCharFormat()
            look.setBackground(QtGui.QColor(COLORS["selection"]))
            document = self._browser.document()
            place = document.find(words)
            while not place.isNull():
                mark = QtWidgets.QTextEdit.ExtraSelection()
                mark.cursor, mark.format = place, look
                marks.append(mark)
                place = document.find(words, place)
        self._browser.setExtraSelections(marks)
        if marks:
            place = QtGui.QTextCursor(marks[0].cursor)
            place.clearSelection()
            self._browser.setTextCursor(place)
            self._browser.ensureCursorVisible()

    def _filter_tree(self, query: str) -> None:
        """Show only the pages with *query* in the title or the text."""
        query = query.strip().casefold()
        if query and not self._page_texts:
            self._page_texts = {title: f"{title_text(title)} {page_text(title)}".casefold() for title in TITLES}
        for section in map(self._tree.topLevelItem, range(self._tree.topLevelItemCount())):
            found = False
            for page in map(section.child, range(section.childCount())):
                shown = not query or query in self._page_texts[page.data(0, QtCore.Qt.UserRole)]
                page.setHidden(not shown)
                found |= shown
            section.setHidden(not found)
            if query and found:
                section.setExpanded(True)

    def _on_tree_click(self, item: QtWidgets.QTreeWidgetItem, _column: int) -> None:
        key = item.data(0, QtCore.Qt.UserRole)
        if key:
            self._show_page(str(key))

    def _show_page(self, key: str) -> None:
        self._current_key = key
        page = page_html(key)
        if is_right_to_left():
            page = page.replace("<table>", '<table width="100%">')  # Qt puts a narrower one into the right margin
        self._browser.setHtml(in_reading_direction(page))
        self._browser.verticalScrollBar().setValue(0)
        self._mark_words()

    def apply_theme(self, _theme_name: str) -> None:
        """Show the page in the colors of the theme."""
        self._show_page(self._current_key)
