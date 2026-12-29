# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Settings page of a lattice infill."""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.design_studio.topology_optimization.geometry.mesh_lattice import MESH_EDGES
from pylcss.cae.design_studio.topology_optimization.manufacturing.lattice_families import FAMILIES, family_for
from pylcss.cae.design_studio.topology_optimization.manufacturing.structures import ManufacturingStructureOptions
from pylcss.cae.user_interface.study.forms import SettingsForm
from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.choices import shown_value

from .cell_view import CellView
from .infill_layout import has_mesh_file, infill_layout, is_graded

#: Wait after the last change before the sizes are calculated again.
_PLAN_DELAY_MS = 150


def _groups() -> list[tuple[str, list]]:
    """The unit cells of the list under their headings."""
    families = list(FAMILIES.values())
    return [
        (tr("Surfaces (TPMS)"), [f for f in families if f.is_tpms and f.wall_mode == "sheet"]),
        (tr("Skeletal surfaces"), [f for f in families if f.is_tpms and f.wall_mode != "sheet"]),
        (tr("Struts"), [f for f in families if f.is_strut]),
        (tr("Extruded patterns"), [f for f in families if f.is_prismatic]),
        (tr("Random and mesh-based"), [f for f in families if f.kind in {"spinodoid", "voronoi", "mesh"}]),
    ]


def _fill_with_cells(box: QtWidgets.QComboBox) -> None:
    model = QtGui.QStandardItemModel(box)
    for title, families in _groups():
        heading = QtGui.QStandardItem(title)
        heading.setFlags(QtCore.Qt.NoItemFlags)
        font = heading.font()
        font.setBold(True)
        heading.setFont(font)
        model.appendRow(heading)
        for family in families:
            item = QtGui.QStandardItem(shown_value(family.display_name))
            item.setData(family.display_name, QtCore.Qt.UserRole)
            model.appendRow(item)
    box.setModel(model)
    box.setMaxVisibleItems(24)


class LatticeInfillForm(QtWidgets.QWidget):
    """The settings, a picture of the unit cell and the sizes that will be built."""

    changed = QtCore.Signal(str, object)

    def __init__(self, settings, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.settings = settings
        self.form = SettingsForm(settings, infill_layout())
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.form)
        self.view = CellView()
        self.sizes = QtWidgets.QLabel()
        self.sizes.setWordWrap(True)
        cells = self.form.section(tr("Cells")).body_layout
        cells.insertWidget(0, self.view)
        cells.addWidget(self.sizes)

        self._fill_lists()
        self.form.widgets["infill_mesh_lattice_file"].edit.setPlaceholderText(tr("Tetrahedra of the part"))
        self.form.widgets["infill_grading_formula"].setPlaceholderText("0.15 + 0.40 * zn")
        self.form.widgets["infill_cell_size_formula"].setPlaceholderText("4 + 8 * zn")
        self.form.changed.connect(self._changed)
        self._timer = QtCore.QTimer(self, singleShot=True, interval=_PLAN_DELAY_MS)
        self._timer.timeout.connect(self.show_sizes)
        self._show_cell()
        self.show_sizes()

    def advanced(self) -> QtWidgets.QWidget:
        """The last section, for a page that shows other sections before it."""
        return self.form.section(tr("More settings"))

    # -- lists that depend on the cell ------------------------------------------

    def _fill_lists(self) -> None:
        cells = self.form.widgets["structure_mode"]
        with QtCore.QSignalBlocker(cells):
            _fill_with_cells(cells)
            family = family_for(self.settings.get_property("structure_mode"))
            cells.setCurrentIndex(cells.findData(family.display_name if family is not None else ""))
        struts = self.form.widgets["infill_mesh_lattice_cell"]
        self._fill(struts, "infill_mesh_lattice_cell", [(MESH_EDGES, tr("Along the mesh edges"))] + [
            (family.display_name, tr("{cell} in each hexahedron", cell=shown_value(family.display_name)))
            for family in FAMILIES.values() if family.is_strut])
        self._fill_second_cell()

    def _fill_second_cell(self) -> None:
        """Offer the surfaces that can blend with the chosen one."""
        first = family_for(self.settings.get_property("structure_mode"))
        kind = (first.kind, first.wall_mode) if first is not None and first.is_tpms else None
        offered = [family.display_name for family in FAMILIES.values()
                   if (family.kind, family.wall_mode) == kind and family is not first]
        if self.settings.get_property("infill_hybrid_second_family") not in offered:
            self.settings.set_property("infill_hybrid_second_family", "")
        self._fill(self.form.widgets["infill_hybrid_second_family"], "infill_hybrid_second_family",
                   [("", tr("None"))] + [(name, shown_value(name)) for name in offered])
        self.form.refresh_visibility()

    def _fill(self, box: QtWidgets.QComboBox, name: str, items) -> None:
        with QtCore.QSignalBlocker(box):
            box.clear()
            for value, label in items:
                box.addItem(label, value)
            box.setCurrentIndex(max(0, box.findData(self.settings.get_property(name))))

    # -- changes ------------------------------------------------------------------

    def _changed(self, name: str, value) -> None:
        if name == "structure_mode":
            self._fill_second_cell()
        self._show_cell()
        self._timer.start()
        self.changed.emit(name, value)

    def _show_cell(self) -> None:
        self.view.show_cell(self._pictured_cell())

    def _pictured_cell(self) -> ManufacturingStructureOptions | None:
        """One cell with the settings that change its look; there is none for the cells of a mesh."""
        get = self.settings.get_property
        family = family_for(get("structure_mode"))
        if family is None or family.is_mesh_lattice:
            return None
        density = get("lattice_target_relative_density")
        if is_graded(self.settings):
            density = 0.5 * (get("infill_grading_min_density") + get("infill_grading_max_density"))
        edges = [get(f"infill_cell_size_{name}mm") for name in ("", "y_", "z_")]
        own_edges = get("infill_cell_size_mode") == "Manual" and self.settings.has_own_cell_edges() and edges[0] > 0.0
        y, z = (edge / edges[0] if own_edges and edge > 0.0 else 1.0 for edge in edges[1:])
        try:
            return ManufacturingStructureOptions(
                mode=family.key, cell_size_voxels=1.0, cell_size_y_voxels=y, cell_size_z_voxels=z,
                member_thickness_voxels=0.0, variable_density=False, target_relative_density=density,
                extrusion_axis=get("infill_extrusion_axis"),
                normalize_tpms_thickness=bool(get("infill_normalize_tpms_thickness")),
                **{f"spinodoid_theta_{axis}": get(f"infill_spinodoid_theta_{axis}") for axis in "xyz"})
        except ValueError:
            return None

    def show_sizes(self) -> None:
        """Write the sizes of the cells that these settings give."""
        self.sizes.setText(self._sizes_text())

    def _sizes_text(self) -> str:
        part = self.settings.get_input_value("design_domain", None)
        if part is None:
            return ""
        try:
            plan = self.settings.estimate_infill(part)
        except ValueError as exc:
            return tr_message(exc)
        family = family_for(self.settings.get_property("structure_mode"))
        lines = []
        if not has_mesh_file(self.settings) and self.settings.get_property("infill_cell_size_mode") != "Manual":
            lines.append(tr("Cell size: {size:.3g} mm", size=plan.cells.x))
        if family.kind in ("voronoi", "mesh"):  # irregular cells
            thinnest = tr("Thinnest strut: about {size:.2g} mm", size=plan.member)
        elif family.has_struts:
            thinnest = tr("Thinnest strut: {size:.2g} mm", size=plan.member)
        else:
            thinnest = tr("Thinnest wall: {size:.2g} mm", size=plan.member)
        lines.append(thinnest)
        if self.settings.get_property("infill_skin_mode") == "Automatic":
            lines.append(tr("Skin thickness: {size:.2g} mm", size=plan.skin))
        return "\n".join(lines)


__all__ = ["LatticeInfillForm"]
