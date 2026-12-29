# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The open project: one file for CAE and MDAO, one Save, and what is not saved yet."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple, Protocol

from PySide6 import QtCore, QtWidgets

from pylcss.project import (
    OPEN_FILTER,
    PROJECT_FILTER,
    PROJECT_SUFFIX,
    Manifest,
    ProjectError,
    ProjectSource,
    ProjectWriter,
    project_file_for,
    read_source,
    sanitize_project_name,
)
from pylcss.project.links import set_open_project
from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.code_question import ask_to_run_code, bullets
from pylcss.user_interface.common.fields import enter_typed_value

logger = logging.getLogger(__name__)

__all__ = [
    "CAE",
    "MDAO",
    "MODEL_ITEM",
    "ProjectItem",
    "ProjectPart",
    "ProjectSession",
    "results_item",
]

CAE, MDAO = "cae", "mdao"
MODEL_ITEM = tr("Model and settings")  # of the MDAO part, in the list of saved things
_CHECK_INTERVAL_MS = 1500
_Buttons = QtWidgets.QMessageBox.StandardButton


class ProjectItem(NamedTuple):
    """One line of the list that says what is saved."""

    workspace: str  # CAE or MDAO
    name: str
    state: str  # "saved", "unsaved", or "none" for a result that does not exist


def results_item(study: str) -> str:
    """The name of a study's results in the list of saved things."""
    return tr("{study}: results", study=study)


class ProjectPart(Protocol):
    """What a workspace does for the project it shows."""

    def read(self, source: ProjectSource) -> list[str]:
        """Read the files without a change to the window.

        Returns what would run Python code that was not approved on this computer.
        Raises ``ProjectError`` if the project cannot be opened.
        """

    def show(self, run_code: bool) -> tuple[list[str], list[str]]:
        """Replace what is open by what was read; returns remarks and unreadable parts."""

    def write(self, writer: ProjectWriter) -> list[str]:
        """Give everything to ``writer``; returns remarks for the user."""

    def saved(self, source: ProjectSource) -> list[str]:
        """The project was saved as ``source``; returns remarks for the user."""

    def mark_saved(self) -> None:
        """What is open now needs no saving."""

    def is_modified(self) -> bool:
        """Whether closing now would lose something."""

    def status(self) -> list[ProjectItem]: ...

    def suggested_name(self) -> str: ...


class ProjectSession(QtCore.QObject):
    """New, Open, and Save for the workspaces of one application window.

    A workspace joins with :meth:`add_part` when its window is created. A part of the
    project whose workspace is not open, or not installed, is kept as it is. The
    windows make sure that nothing is computed before they call :meth:`new`,
    :meth:`open`, or :meth:`confirm_close`.
    """

    changed = QtCore.Signal()  # the name, or something that status() and is_modified() say

    def __init__(self, window: QtWidgets.QWidget) -> None:
        super().__init__(window)
        self._window = window
        self._parts: dict[str, ProjectPart] = {}
        self._windows: dict[str, Any] = {}
        self._source = _nothing()
        self._last_state: object = None
        # Whether the code of the MDAO blocks may run before the person asks for a run:
        # they made the blocks here, or trust whoever did.
        self.may_run_code = True
        self.file: Path | None = None  # the project file; None until the first save
        self._timer = QtCore.QTimer(self, interval=_CHECK_INTERVAL_MS)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()

    # --- what is open -----------------------------------------------------------------

    @property
    def name(self) -> str:
        """The name of the project; empty for a new one."""
        return self.file.stem if self.file else self._source.name

    @property
    def path(self) -> Path | None:
        """The file that opens this project again; ``None`` if there is none yet."""
        older = self._source.older_file
        return self.file or (None if older is None or _is_bundled(older) else older)

    def studies(self) -> list[tuple[str, str]]:
        """Name and path of the saved studies, as MDAO blocks address them."""
        if self.file is None:
            return []
        return [(entry.name, entry.file) for entry in self._source.manifest.studies]

    def add_part(self, name: str, window: Any) -> None:
        """Let the window of a workspace take part, and show it the open project."""
        waiting = self._waiting_items(name)
        self._parts[name] = _make_part(name, window, self)
        self._windows[name] = window
        if waiting and not self._show([name], self._source, self.file):
            self.file = None  # saving must not replace what could not be shown
        self.refresh()

    def _waiting_items(self, name: str) -> list[ProjectItem]:
        """What the project holds for a workspace that is not open."""
        source = self._source
        if name == MDAO:
            names = [MODEL_ITEM, *source.manifest.mdao_results] if source.mdao_folder else []
            return [ProjectItem(MDAO, item, "saved") for item in names]
        if source.folder is None:
            return [ProjectItem(CAE, path.stem, "saved") for path in source.study_paths]
        items = []
        for entry in source.manifest.studies:
            items.append(ProjectItem(CAE, entry.name, "saved"))
            state = "saved" if entry.has_result else "none"
            items.append(ProjectItem(CAE, results_item(entry.name), state))
        return items

    def is_empty(self) -> bool:
        """Whether there is nothing to save or to close."""
        return self.path is None and not self.status()

    def is_modified(self) -> bool:
        """Whether anything is in no file yet, be it only an example that was opened."""
        return self.has_changes() or any(item.state == "unsaved" for item in self.status())

    def has_changes(self, names: Iterable[str] = (CAE, MDAO)) -> bool:
        """Whether closing now would lose work: a change or a result."""
        return any(part.is_modified() for name, part in self._parts.items() if name in names)

    def status(self) -> list[ProjectItem]:
        """Every study and every analysis, and whether it is saved."""
        items = []
        for name in (CAE, MDAO):
            part = self._parts.get(name)
            items += part.status() if part is not None else self._waiting_items(name)
        return items

    def refresh(self) -> None:
        """Tell the window if something was changed or saved since the last look."""
        state = (self.path, self.name, self.is_modified(), self.status())
        if state != self._last_state:
            self._last_state = state
            self.changed.emit()

    @contextmanager
    def unchanged(self) -> Iterator[None]:
        """What happens inside needs no saving, unless there already were changes."""
        clean = [part for part in self._parts.values() if not part.is_modified()]
        yield
        for part in clean:
            part.mark_saved()

    def start_from_loaded_systems(self, trusted: bool) -> None:
        """An example or a systems file replaced the MDAO blocks.

        The studies stay open. The next save asks for a place, so that the new model
        never replaces the one that was saved before.
        """
        self.may_run_code = trusted
        self._source.mdao_folder = self._source.older_file = None
        self._source.name = ""
        self.file = None
        set_open_project(None, {})
        self._parts[MDAO].start_unsaved()
        self.refresh()

    # --- questions before something is lost -------------------------------------------

    def confirm_close(self) -> bool:
        """Offer to save; ``False`` means that the person wants to stay."""
        return self._offer_to_save((CAE, MDAO))

    def confirm_discard(self, name: str) -> bool:
        """The same for the changes of one workspace, whose content will be replaced."""
        return self._offer_to_save((name,))

    def _offer_to_save(self, names: Sequence[str]) -> bool:
        enter_typed_value()
        if not self.has_changes(names):
            return True
        unsaved = [
            item.name for item in self.status()
            if item.workspace in names and item.state == "unsaved"
        ]
        answer = QtWidgets.QMessageBox.question(
            self._window,
            tr("Unsaved changes"),
            (tr("Save the changes to {name}?", name=self.name) if self.name else tr("Save the changes to this project?"))
            + f"\n\n{bullets(unsaved)}",
            _Buttons.Save | _Buttons.Discard | _Buttons.Cancel,
            _Buttons.Save,
        )
        return self.save() if answer == _Buttons.Save else answer == _Buttons.Discard

    def _ask(self, title: str, text: str) -> bool:
        answer = QtWidgets.QMessageBox.question(
            self._window, title, text, _Buttons.Yes | _Buttons.No, _Buttons.No
        )
        return answer == _Buttons.Yes

    # --- new and open -----------------------------------------------------------------

    def new(self) -> bool:
        """Start an empty project; returns whether that happened."""
        return self.confirm_close() and self._show(list(self._parts), _nothing(), None)

    def open(self, path: str | Path | None = None) -> bool:
        """Open a project or an older file, asking for one if ``path`` is not given."""
        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self._window, tr("Open project"), str(self._projects_folder()), OPEN_FILTER
            )
        if not path:
            return False
        try:
            source = read_source(path)
            if not self.confirm_close():
                return False
            if source.folder is not None:
                source = read_source(path)  # it may just have been saved
        except (OSError, ProjectError) as exc:
            QtWidgets.QMessageBox.critical(self._window, tr("The project was not opened"), tr_message(exc))
            return False
        return self._show(list(self._parts), source, source.file, asks=True)

    def _show(
        self,
        names: Sequence[str],
        source: ProjectSource,
        file: Path | None,
        *,
        asks: bool = False,
    ) -> bool:
        """Show ``source`` in some workspaces; ``asks`` lets the person still say no."""
        # The MDAO part goes first: it can still fail, and then nothing was replaced.
        names = sorted(names, key=lambda name: name != MDAO)
        parts = [self._parts[name] for name in names]
        notes: list[str] = []
        unreadable: list[str] = []

        def show(part: ProjectPart) -> None:
            remarks, gaps = part.show(run_code)
            notes.extend(remarks)
            unreadable.extend(gaps)

        try:
            code = {name: part.read(source) for name, part in zip(names, parts)}
            run_code: bool | None = True
            if any(code.values()):
                run_code = self._ask_to_run_code(source.name, code, cancel=asks)
                if run_code is None:
                    return False
            self._run_steps(tr("Opening the project"), [(tr("Opening\u2026"), show, part) for part in parts])
        except (OSError, ProjectError) as exc:
            QtWidgets.QMessageBox.critical(self._window, tr("The project was not opened"), tr_message(exc))
            return False

        self._source = source
        # Saving must not replace files that could not be read.
        self.file = None if unreadable else file
        set_open_project(source.folder, source.manifest.study_links)
        for name in names:
            opened = getattr(self._windows[name], "project_opened", None)
            if opened is not None:
                opened()
        if MDAO in names:  # its pages adapt their settings to the model that was loaded
            self._parts[MDAO].mark_saved()
        self.refresh()
        self._say(tr("Opened {name}", name=source.name) if source.name else tr("New project"))
        if notes or unreadable:
            text = tr("The project was opened, but:") + "\n\n" + bullets([*unreadable, *notes])
            if unreadable:
                text += "\n\n" + tr("Save will ask for a new location, so the original files are not overwritten.")
            QtWidgets.QMessageBox.warning(self._window, tr("Project opened"), text)
        return True

    def _ask_to_run_code(self, name: str, code: Mapping[str, Sequence[str]], *, cancel: bool) -> bool | None:
        """``True`` to allow the project's code, ``False`` to only look, else cancel."""
        without = {
            MDAO: tr("Without it you can look at the MDAO model and its results."),
            CAE: tr("Without it, studies with a Python script stay closed."),
        }
        return ask_to_run_code(
            self._window,
            "project",
            name,
            [text for texts in code.values() for text in texts],
            without=" ".join(without[part] for part, texts in code.items() if texts),
            cancel=cancel,
        )

    # --- save -------------------------------------------------------------------------

    def save(self) -> bool:
        """Save everything; asks for a place the first time."""
        enter_typed_value()
        return self.save_as() if self.file is None else self._write(self.file)

    def save_as(self) -> bool:
        """Ask where the project goes; returns whether it was saved."""
        enter_typed_value()
        name = self.file.stem if self.file else self._suggested_name()
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self._window,
            tr("Save project"),
            str(self._projects_folder() / f"{name}{PROJECT_SUFFIX}"),
            PROJECT_FILTER,
        )
        if not chosen:
            return False
        file = project_file_for(chosen)
        # The dialog has asked already if the chosen file itself exists.
        if file.exists() and file != self.file and file != Path(chosen).resolve():
            if not self._ask(tr("Replace the project?"), tr("There is already a project in\n{folder}\n\nReplace it?", folder=file.parent)):
                return False
        return self._write(file)

    def _suggested_name(self) -> str:
        names = (self._source.name, *(part.suggested_name() for part in self._parts.values()))
        return sanitize_project_name(next((name for name in names if name), ""))

    def _projects_folder(self) -> Path:
        """Where the dialogs start: beside the last project, never in the program."""
        source = self._source
        beside = [source.folder, source.mdao_folder, *source.study_paths]
        folder = next((path.parent for path in beside if path is not None), None)
        if folder is not None and not _is_bundled(folder):
            return folder
        return Path(
            QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.DocumentsLocation)
        )

    def _write(self, file: Path) -> bool:
        if file == self.file and _saved_at(file) not in ("", self._source.manifest.saved_at):
            if not self._ask(
                tr("Changed in another window"),
                tr("{name} was saved in another PyLCSS window after you opened it here. "
                "Replace that version with yours?", name=file.name),
            ):
                return False
        notes: list[str] = []
        try:
            with ProjectWriter(file, self._source) as writer:
                self._run_steps(
                    tr("Saving the project"),
                    [
                        (tr("Saving the studies\u2026"), self._write_studies, writer, notes),
                        (tr("Saving the MDAO model\u2026"), self._write_mdao, writer, notes),
                        (tr("Finishing\u2026"), writer.commit),
                    ],
                )
                notes += writer.notes
            source = read_source(file)
        except Exception as exc:
            logger.exception("The project could not be saved")
            QtWidgets.QMessageBox.critical(
                self._window,
                tr("The project was not saved"),
                f"{file}\n\n{tr_message(exc)}\n\n" + tr("An earlier version of this file has not been changed."),
            )
            return False
        self._source, self.file = source, file
        set_open_project(source.folder, source.manifest.study_links)
        for part in self._parts.values():
            notes += part.saved(source)
        _trust(file)
        self.refresh()
        self._say(tr("Saved {file}", file=file))
        if notes:
            QtWidgets.QMessageBox.information(
                self._window, tr("Project saved"), tr("The project was saved, but:") + "\n\n" + bullets(notes)
            )
        return True

    def _write_studies(self, writer: ProjectWriter, notes: list[str]) -> None:
        if CAE in self._parts:
            notes += self._parts[CAE].write(writer)
        elif self._source.folder is not None:
            for entry in self._source.manifest.studies:
                writer.keep_study(entry)
            writer.manifest.active_study = self._source.manifest.active_study
        else:
            for path in self._source.study_paths:
                writer.import_study(path)

    def _write_mdao(self, writer: ProjectWriter, notes: list[str]) -> None:
        if MDAO in self._parts:
            notes += self._parts[MDAO].write(writer)
        else:
            writer.keep_mdao()
        writer.link_studies()

    # --- shared -----------------------------------------------------------------------

    def _say(self, text: str) -> None:
        """Show ``text`` in the status lines; statusBar() would add one where there is none."""
        for window in (self._window, *self._windows.values()):
            for line in window.findChildren(QtWidgets.QStatusBar):
                line.showMessage(text, 6000)

    def _run_steps(self, title: str, steps: Sequence[tuple]) -> None:
        """Run ``(label, function, *arguments)`` steps on the GUI thread, one by one."""
        dialog = QtWidgets.QProgressDialog(title, "", 0, len(steps), self._window)
        dialog.setCancelButton(None)
        dialog.setWindowTitle(title)
        dialog.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(400)
        try:
            for index, (label, run, *arguments) in enumerate(steps):
                dialog.setLabelText(label)
                dialog.setValue(index)
                run(*arguments)
        finally:
            # Also stops its timer, which would show it again while a message is open.
            dialog.reset()
            dialog.deleteLater()


def _nothing() -> ProjectSource:
    return ProjectSource("", Manifest(""))


def _make_part(name: str, window: Any, session: ProjectSession) -> ProjectPart:
    if name == CAE:
        from pylcss.cae.user_interface.study.project_part import CaePart

        return CaePart(window)
    from pylcss.mdao.user_interface.project_part import MdaoPart

    return MdaoPart(window, session)


def _is_bundled(path: Path) -> bool:
    """Whether a file came with the program, as the examples do."""
    from pylcss.config import BASE_DIR

    return path.is_relative_to(Path(BASE_DIR).parent)


def _saved_at(file: Path) -> str:
    """When the file on the drive was saved; empty if it is gone or damaged."""
    try:
        return read_source(file).manifest.saved_at
    except (OSError, ProjectError):
        return ""


def _trust(file: Path) -> None:
    """Remember that the project was saved on this computer."""
    from pylcss.mdao.trust import trust_file

    trust_file(file)
