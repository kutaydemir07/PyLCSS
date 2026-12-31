# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Non-design regions: layers at chosen faces of the design space that stay solid."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.cae.design_studio.topology_optimization.geometry.non_design import (
    NonDesignLayers,
    cached_non_design_layers,
    design_domain_shape,
    face_signature,
    keep_non_design_layers,
    read_non_design_regions,
)
from pylcss.cae.user_interface.study.entries import NumberEdit
from pylcss.cae.user_interface.study.form_rows import SectionPanel
from pylcss.cae.user_interface.study.workers import TaskWorker
from pylcss.translation import tr, tr_message, tr_n
from pylcss.user_interface.common.language import dotted
from pylcss.user_interface.shell import set_icon


class NonDesignPreview(QtCore.QObject):
    """Builds the layers in the background and draws them over the design space."""

    # Why the layers cannot be built, or an empty text.
    problem = QtCore.Signal(str)

    def __init__(self, workbench) -> None:
        super().__init__(workbench)
        self._workbench = workbench
        self._worker: TaskWorker | None = None
        self._building: tuple[Any, ...] | None = None

    def show_layers(self) -> None:
        """Draw the layers of the shown study; build them first if needed."""
        bench = self._workbench
        settings, part = bench.study.solver, bench.design_domain()
        if part is None:
            return
        try:
            layers = cached_non_design_layers(settings, part)
        except ValueError as exc:
            self._draw(None)
            self.problem.emit(str(exc))
            return
        if layers is None:
            self._build(settings, part)
        else:
            self.problem.emit("")
            self._draw(layers)

    def _draw(self, layers: NonDesignLayers | None) -> None:
        bench = self._workbench
        if bench.is_picking() or not bench.shows_page("solver"):
            return
        bench.viewer.render_regions([layers.mesh] if layers is not None and layers.mesh is not None else [])

    def _build(self, settings, part) -> None:
        from pylcss.cae.background.cad_jobs import run_non_design_layers

        regions = settings.get_property("non_design_regions")
        building = (settings, regions, part)
        if self._building is not None and all(old is new or old == new for old, new in zip(self._building, building)):
            return
        if self._worker is not None:
            self._worker.requestInterruption()
        worker = TaskWorker(
            lambda: run_non_design_layers(regions, part, cancel_callback=worker.isInterruptionRequested),
            self._workbench)
        self._worker, self._building = worker, building

        def finished() -> bool:
            """Forget the job; False if a newer one replaced it."""
            if self._worker is not worker:
                return False
            self._worker = self._building = None
            return True

        def done(built) -> None:
            if not finished():
                return
            layers = NonDesignLayers(regions, design_domain_shape(part), tuple(built["shapes"]), tuple(built["mesh"]))
            keep_non_design_layers(settings, layers)
            if self._workbench.study is not None and self._workbench.study.solver is settings:
                self.show_layers()

        def failed(message: str) -> None:
            if finished():
                self._draw(None)
                self.problem.emit(message)

        worker.succeeded.connect(done, QtCore.Qt.QueuedConnection)
        worker.failed.connect(failed, QtCore.Qt.QueuedConnection)
        worker.finished.connect(worker.deleteLater)
        worker.start()


class NonDesignRegions(SectionPanel):
    """The list of regions with their thickness, and the choice of their faces in the 3D view."""

    changed = QtCore.Signal()

    def __init__(self, workbench, first_thickness: Callable[[], float] = lambda: 1.0) -> None:
        """*first_thickness* gives the thickness in mm of a new region."""
        super().__init__(tr("Non-design regions"))
        self._workbench = workbench
        self._first_thickness = first_thickness
        self._settings = workbench.study.solver
        self._preview = workbench.non_design_preview
        self._rows = QtWidgets.QWidget()
        self.body_layout.addWidget(self._rows)
        self.used = QtWidgets.QCheckBox(tr("Use these regions"))
        self.used.toggled.connect(self._set_used)
        self.body_layout.addWidget(self.used)
        self.add = QtWidgets.QPushButton(tr("Add region…"))
        self.add.setToolTip(tr("Select faces that keep a solid layer, such as bolt seats and the faces with loads "
                               "and supports."))
        self.add.clicked.connect(lambda: self._choose_faces(None))
        self.body_layout.addWidget(self.add)
        self.message = QtWidgets.QLabel()
        self.message.setObjectName("EntryNotice")
        self.message.setWordWrap(True)
        self.message.hide()
        self.body_layout.addWidget(self.message)
        self._preview.problem.connect(self._show_problem)
        self._fill()

    # -- list ----------------------------------------------------------------------

    def regions(self) -> list[dict[str, Any]]:
        try:
            return read_non_design_regions(self._settings.get_property("non_design_regions"))
        except ValueError:
            return []

    def _fill(self) -> None:
        rows = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(rows)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(0, 1)
        regions = self.regions()
        if regions:
            grid.addWidget(QtWidgets.QLabel(tr("Thickness (mm)")), 0, 1, 1, 3)
        for index, region in enumerate(regions):
            name = region.get("name") or tr("Region {index}", index=index + 1)
            faces = tr_n("{count} face", "{count} faces", len(region["face_indices"]))
            label = QtWidgets.QLabel(dotted(name, faces))
            label.setWordWrap(True)
            grid.addWidget(label, index + 1, 0)
            thickness = NumberEdit(region["thickness_mm"], minimum=0.001, unit="mm")
            thickness.setMaximumWidth(80)
            thickness.setAccessibleName(tr("Thickness of {region} (mm)", region=name))
            thickness.committed.connect(lambda value, i=index: self._set_thickness(i, value))
            grid.addWidget(thickness, index + 1, 1)
            grid.addWidget(self._button("ph.pencil-simple", tr("Change the faces of {region}", region=name),
                                        lambda i=index: self._choose_faces(i)), index + 1, 2)
            grid.addWidget(self._button("ph.trash", tr("Remove {region}", region=name),
                                        lambda i=index: self._remove(i)), index + 1, 3)
        self.body_layout.replaceWidget(self._rows, rows)
        self._rows.deleteLater()
        self._rows = rows
        rows.setVisible(bool(regions))
        with QtCore.QSignalBlocker(self.used):
            self.used.setChecked(bool(self._settings.get_property("non_design_enabled")))
        self.used.setVisible(bool(regions))

    @staticmethod
    def _button(icon: str, text: str, action) -> QtWidgets.QToolButton:
        button = QtWidgets.QToolButton()
        set_icon(button, icon)
        button.setToolTip(text)
        button.setAccessibleName(text)
        button.clicked.connect(lambda: action())
        return button

    def _store(self, regions: list[dict[str, Any]]) -> None:
        self._settings.set_property("non_design_regions", json.dumps(regions))
        self._notify()

    def _notify(self) -> None:
        self.changed.emit()
        self._preview.show_layers()

    def _set_used(self, used: bool) -> None:
        self._settings.set_property("non_design_enabled", used)
        self._notify()

    def _set_thickness(self, index: int, value: float) -> None:
        regions = self.regions()
        regions[index]["thickness_mm"] = value
        self._store(regions)

    def _remove(self, index: int) -> None:
        regions = self.regions()
        regions.pop(index)
        self._store(regions)
        self._fill()

    def _show_problem(self, message: str) -> None:
        self.message.setText(tr_message(message))
        self.message.setVisible(bool(message))

    # -- faces -----------------------------------------------------------------------

    def set_picking(self, active: bool) -> None:
        # While picking, the bar above the 3D view holds Done and Cancel.
        self.add.setVisible(not active)
        self._rows.setEnabled(not active)

    def _choose_faces(self, index: int | None) -> None:
        self._workbench.pick_design_space_faces(
            self, [] if index is None else self.regions()[index]["face_indices"],
            lambda indices: self._set_faces(index, indices))

    def _set_faces(self, index: int | None, indices: list[int]) -> None:
        if indices:
            faces = design_domain_shape(self._workbench.design_domain()).Faces()
            chosen = {"face_indices": indices, "face_signatures": [face_signature(faces[i]) for i in indices]}
            regions = self.regions()
            if index is None:
                regions.append({**chosen, "thickness_mm": self._first_thickness()})
                self._settings.set_property("non_design_enabled", True)
            else:
                regions[index].update(chosen)
            self._store(regions)
            self._fill()
        else:
            self._preview.show_layers()


__all__ = ["NonDesignPreview", "NonDesignRegions"]
