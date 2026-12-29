# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Editor for the CadQuery script of a part."""

from __future__ import annotations

import logging

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr
from pylcss.user_interface.common.code_editor import CodeEditor as _CodeEditor

logger = logging.getLogger(__name__)

__all__ = ["CadCodeEditorDialog"]


class CadCodeEditorDialog(QtWidgets.QDialog):
    """Dialog to edit the CadQuery script of a part. It works like the function editor of the Model
    page: the list at the right holds the parameters of the part and the most common CadQuery
    commands, and a double click inserts one.
    """

    # (display, snippet, tooltip).  Snippet is inserted at cursor on double-click.
    _CHEATSHEET = (
        (tr("Primitives"), None, None),
        (
            "cq.Workplane('XY')",
            "cq.Workplane('XY')",
            tr("Start on the XY plane (X right, Y up, Z out)."),
        ),
        (
            ".box(L, W, H)",
            ".box(L, W, H)",
            tr("Centered box with L along X, W along Y, H along Z."),
        ),
        (
            ".circle(R).extrude(H)",
            ".circle(R).extrude(H)",
            tr("Circle of radius R, extruded by H along the normal of the workplane."),
        ),
        (
            ".sphere(R)",
            ".sphere(R)",
            tr("Sphere of radius R at the origin of the workplane."),
        ),
        (
            ".cylinder(H, R)",
            ".cylinder(H, R)",
            tr("Cylinder along Z with height H and radius R, centered at the origin."),
        ),
        (tr("Sketch and extrude"), None, None),
        (
            ".polyline([(x,y),…]).close().extrude(H)",
            ".polyline([(0,0),(1,0),(1,1),(0,1)]).close().extrude(H)",
            tr("Closed polygon from 2D points, extruded by H."),
        ),
        (
            ".workplane(offset=z)",
            ".workplane(offset=z)",
            tr("Move the workplane by `z` along its normal."),
        ),
        (tr("Modifications"), None, None),
        (
            ".faces('>Z').workplane().hole(d)",
            ".faces('>Z').workplane().hole(d)",
            tr("Through hole of diameter `d` from the top face."),
        ),
        (
            ".edges('|Z').fillet(r)",
            ".edges('|Z').fillet(r)",
            tr("Round vertical edges with radius `r`."),
        ),
        (
            ".edges('|Z').chamfer(c)",
            ".edges('|Z').chamfer(c)",
            tr("Chamfer vertical edges by `c`."),
        ),
        (
            ".shell(-t)",
            ".faces('>Z').shell(-t)",
            tr("Hollow the solid with wall thickness `t` (negative: inward)."),
        ),
        (".translate((x,y,z))", ".translate((x, y, z))", tr("Move by (x, y, z).")),
        (
            ".rotate((0,0,0),(0,0,1), deg)",
            ".rotate((0,0,0), (0,0,1), deg)",
            tr("Rotate by `deg` degrees about the Z axis."),
        ),
        (tr("Booleans and assemblies"), None, None),
        (".union(other)", ".union(other)", tr("Boolean union with another shape.")),
        (".cut(other)", ".cut(other)", tr("Subtract another shape.")),
        (".intersect(other)", ".intersect(other)", tr("Boolean intersection.")),
        (
            "cq.Assembly()",
            "asm = cq.Assembly()\nasm.add(part, name='name')\nresult = asm",
            tr("Build an assembly. The parts stay separate and keep their names."),
        ),
        (tr("Result"), None, None),
        (
            "result = …",
            "result = ",
            tr("PyLCSS uses `result`, then `shape`, then `assembly`.\n"
               "Assign a CadQuery Workplane, Shape or Assembly."),
        ),
    )

    def __init__(self, code: str, node=None, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.node = node
        self.setWindowTitle(tr("Edit script"))
        self.resize(1200, 720)
        self.showMaximized()

        main_layout = QtWidgets.QHBoxLayout(self)

        # -- left: editor and buttons -----------------------------------
        editor_panel = QtWidgets.QWidget()
        ev = QtWidgets.QVBoxLayout(editor_panel)
        self.editor = _CodeEditor([])
        self.editor.setPlainText(code or "")
        ev.addWidget(self.editor)

        btn_row = QtWidgets.QHBoxLayout()
        help_btn = QtWidgets.QPushButton(tr("Help"))
        help_btn.setToolTip(tr("What a script can use"))
        help_btn.clicked.connect(self._show_help)
        btn_row.addWidget(help_btn)
        find_btn = QtWidgets.QPushButton(tr("Find and replace\u2026"))
        find_btn.clicked.connect(self._show_find_replace)
        btn_row.addWidget(find_btn)
        btn_row.addStretch()
        ok_cancel = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        ok_cancel.accepted.connect(self.accept)
        ok_cancel.rejected.connect(self.reject)
        btn_row.addWidget(ok_cancel)
        ev.addLayout(btn_row)

        # -- right: parameters and commands -----------------------------
        sidebar = QtWidgets.QWidget()
        sidebar.setFixedWidth(320)
        sv = QtWidgets.QVBoxLayout(sidebar)

        sv.setContentsMargins(10, 0, 0, 0)
        parameters = QtWidgets.QLabel(tr("Parameters"))
        parameters.setObjectName("GroupTitle")
        sv.addWidget(parameters)
        self.params_list = QtWidgets.QListWidget()
        self.params_list.setToolTip(tr("Double-click to insert a parameter name"))
        sv.addWidget(self.params_list)
        self.params_list.itemDoubleClicked.connect(self._insert_param)

        snippets = QtWidgets.QLabel(tr("CadQuery snippets"))
        snippets.setObjectName("GroupTitle")
        sv.addWidget(snippets)
        self.cheat_list = QtWidgets.QListWidget()
        self.cheat_list.setToolTip(tr("Double-click to insert a snippet"))
        self._populate_cheat_sheet(self.cheat_list)
        sv.addWidget(self.cheat_list)
        self.cheat_list.itemDoubleClicked.connect(self._insert_cheat)

        if node is not None:
            self._refresh_params()

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.addWidget(editor_panel)
        splitter.addWidget(sidebar)
        splitter.setStretchFactor(0, 1)
        main_layout.addWidget(splitter)

    # ──────────────────────────────────────────────────────────────
    def _refresh_params(self):
        self.params_list.clear()
        names = list(self.node.parameter_names()) if hasattr(self.node, "parameter_names") else []
        for name in names:
            self.params_list.addItem(name)
        self.editor.update_variables(names)

    def _populate_cheat_sheet(self, list_widget: QtWidgets.QListWidget) -> None:
        header_flags = QtCore.Qt.ItemFlags(QtCore.Qt.NoItemFlags)
        header_font = list_widget.font()
        header_font.setBold(True)
        for display, snippet, tooltip in self._CHEATSHEET:
            item = QtWidgets.QListWidgetItem(display)
            if snippet is None:
                item.setFlags(header_flags)
                item.setFont(header_font)
            else:
                item.setData(QtCore.Qt.UserRole, snippet)
                if tooltip:
                    item.setToolTip(tooltip)
            list_widget.addItem(item)

    def _insert_param(self, item: QtWidgets.QListWidgetItem) -> None:
        self.editor.insertPlainText(item.text())
        self.editor.setFocus()

    def _insert_cheat(self, item: QtWidgets.QListWidgetItem) -> None:
        snippet = item.data(QtCore.Qt.UserRole)
        if not snippet:
            return
        self.editor.insertPlainText(snippet)
        self.editor.setFocus()

    # ──────────────────────────────────────────────────────────────
    def _show_help(self) -> None:
        QtWidgets.QMessageBox.information(
            self,
            tr("Edit script"),
            tr("Assign the finished shape or assembly to `result`.\n\n"
               "The script can use cq (CadQuery), math, np (NumPy) and every parameter "
               "of the part by its name, for example L, W and H.\n\n"
               "Inside a function, pass the parameters as default arguments:\n"
               "    def make_part(L=L, W=W):\n"
               "        return cq.Workplane('XY').box(L, W, 5)\n\n"
               "Use an assembly for several parts:\n"
               "    asm = cq.Assembly()\n"
               "    asm.add(part_a, name='a')\n"
               "    asm.add(part_b, name='b')\n"
               "    result = asm\n\n"
               "Double-click a parameter or a snippet in the sidebar to insert it."),
        )

    def _show_find_replace(self) -> None:
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle(tr("Find and replace"))
        dlg.resize(400, 150)
        layout = QtWidgets.QVBoxLayout(dlg)

        find_row = QtWidgets.QHBoxLayout()
        find_row.addWidget(QtWidgets.QLabel(tr("Find:")))
        find_edit = QtWidgets.QLineEdit()
        find_row.addWidget(find_edit)
        layout.addLayout(find_row)

        repl_row = QtWidgets.QHBoxLayout()
        repl_row.addWidget(QtWidgets.QLabel(tr("Replace:")))
        repl_edit = QtWidgets.QLineEdit()
        repl_row.addWidget(repl_edit)
        layout.addLayout(repl_row)

        btns = QtWidgets.QHBoxLayout()
        find_btn = QtWidgets.QPushButton(tr("Find"))
        replace_btn = QtWidgets.QPushButton(tr("Replace"))
        replace_all_btn = QtWidgets.QPushButton(tr("Replace all"))
        btns.addWidget(find_btn)
        btns.addWidget(replace_btn)
        btns.addWidget(replace_all_btn)
        layout.addLayout(btns)

        def do_find():
            txt = find_edit.text()
            if not txt:
                return
            if not self.editor.find(txt):
                cursor = self.editor.textCursor()
                cursor.movePosition(QtGui.QTextCursor.Start)
                self.editor.setTextCursor(cursor)
                self.editor.find(txt)

        def do_replace():
            txt = find_edit.text()
            new = repl_edit.text()
            if not txt:
                return
            cursor = self.editor.textCursor()
            if cursor.hasSelection() and cursor.selectedText() == txt:
                cursor.insertText(new)
            do_find()

        def do_replace_all():
            txt = find_edit.text()
            new = repl_edit.text()
            if not txt:
                return
            content = self.editor.toPlainText().replace(txt, new)
            self.editor.setPlainText(content)

        find_edit.returnPressed.connect(do_find)
        find_btn.clicked.connect(do_find)
        replace_btn.clicked.connect(do_replace)
        replace_all_btn.clicked.connect(do_replace_all)
        dlg.exec()

    def get_code(self) -> str:
        return self.editor.toPlainText()
