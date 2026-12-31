# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The designs of a study as one model for the cards, the table and the chart, also while they are calculated."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from PySide6 import QtCore, QtGui

from pylcss.cae.studies.generative_design.comparison import MEETS, MISSES, UNCHECKED
from pylcss.translation import tr

from .values import (
    BY_KEY, QUANTITIES, STATE_NAMES, Quantity, design_name, known_quantities, material_name, method_text, target_text,
)

FINISHED_STATES = (MEETS, MISSES, UNCHECKED)


@dataclass(eq=False)
class ShownDesign:
    """A design that waits, runs, has failed or is finished."""

    name: str
    material: str
    method: str
    directions: tuple[str, ...]
    target: float | None
    target_unit: str
    # The corners of the design space, so that all pictures have the same scale
    bounds: Mapping[str, Any]
    state: str = "Waiting"
    error: str = ""
    row: dict[str, Any] | None = None
    output: dict[str, Any] | None = None
    # How far a running design is
    stage: str = ""
    iteration: int = 0
    iterations: int = 0
    mass: float | None = None
    course: dict[str, Any] | None = None
    outline: dict[str, Any] | None = None
    picture: QtGui.QImage | None = field(default=None, repr=False)
    # What the picture shows, and when it was drawn
    picture_of: Any = field(default=None, repr=False)
    drawn_at: int = 0

    @property
    def number(self) -> int:
        return int(self.name.rpartition(" ")[2])

    @property
    def title(self) -> str:
        return design_name(self.name)

    @property
    def finished(self) -> bool:
        return self.row is not None

    def values(self) -> Mapping[str, Any]:
        """The values of a finished design, and the mass so far of a running one."""
        return self.row if self.row is not None else {"mass_g": self.mass}

    def finish(self, output: dict[str, Any]) -> None:
        self.output, self.row, self.outline = output, output["design"], None
        self.state = self.row["state"]


def designs_of_result(result: Any) -> list[ShownDesign]:
    """The designs of a study result, with those that failed or were stopped at their place."""
    shown, bounds = [], result.primary["bounds"]
    for name, output in result.results.items():
        row = output["design"]
        design = ShownDesign(name, row["material"], row["method"], tuple(row["directions"]), row["target"],
                             row["target_unit"], bounds)
        design.finish(output)
        shown.append(design)
    for row in result.primary.get("missing_designs") or ():
        shown.append(ShownDesign(row["name"], row["material"], row["method"], tuple(row["directions"]), row["target"],
                                 row["unit"], bounds, state=row["state"], error=row["error"]))
    return sorted(shown, key=lambda design: design.number)


def design_of_state(state: Any, bounds: Mapping[str, Any]) -> ShownDesign:
    """The design that a run has just started or found from an earlier run."""
    plan = state.design
    shown = ShownDesign(state.name, plan.material["name"], plan.choice.method, plan.choice.directions, plan.target,
                        plan.unit, bounds)
    follow_state(shown, state)
    return shown


def follow_state(shown: ShownDesign, state: Any) -> None:
    """Take over how far the run of this design is."""
    shown.state, shown.stage, shown.error = state.state, state.stage, state.error
    shown.iteration, shown.iterations = state.iteration, state.iterations
    shown.mass, shown.course = state.mass, state.course
    if state.outline is not None:
        shown.outline = state.outline
    if state.output is not None:
        shown.output = state.output
        if state.output.get("design"):  # from an earlier run
            shown.finish(state.output)


# -- model --------------------------------------------------------------------------------
_TEXT_COLUMNS = (("name", tr("Design")), ("state", tr("State")), ("material", tr("Material")), ("method", tr("Manufacturing")),
                 ("target", tr("Allowed mass")))


class DesignModel(QtCore.QAbstractTableModel):
    """One row for each design. The first columns are texts, the others the quantities that the designs have."""

    DESIGN = QtCore.Qt.ItemDataRole.UserRole + 1
    SORT = QtCore.Qt.ItemDataRole.UserRole + 2

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self.designs: list[ShownDesign] = []
        self.columns: list[tuple[str, str] | Quantity] = []

    # -- content --------------------------------------------------------------------------
    def show_designs(self, designs: Iterable[ShownDesign]) -> None:
        self.beginResetModel()
        self.designs = list(designs)
        self._find_columns()
        self.endResetModel()

    def _find_columns(self) -> None:
        texts = [column for column in _TEXT_COLUMNS
                 if column[0] != "target" or any(design.target is not None for design in self.designs)]
        self.columns = [*texts, *known_quantities(self.rows())]

    def rows(self) -> list[Mapping[str, Any]]:
        return [design.row for design in self.designs if design.row is not None]

    def changed(self, design: ShownDesign) -> None:
        """Show the new state of a design."""
        if design not in self.designs:
            return
        if design.finished and known_quantities(self.rows()) != [c for c in self.columns if isinstance(c, Quantity)]:
            self.layoutAboutToBeChanged.emit()
            self._find_columns()
            self.layoutChanged.emit()
        number = self.designs.index(design)
        self.dataChanged.emit(self.index(number, 0), self.index(number, len(self.columns) - 1))

    def design(self, name: str) -> ShownDesign | None:
        return next((design for design in self.designs if design.name == name), None)

    # -- Qt ---------------------------------------------------------------------------------
    def rowCount(self, parent=QtCore.QModelIndex()) -> int:  # noqa: B008, N802 - Qt API
        return 0 if parent.isValid() else len(self.designs)

    def columnCount(self, parent=QtCore.QModelIndex()) -> int:  # noqa: B008, N802 - Qt API
        return 0 if parent.isValid() else len(self.columns)

    def headerData(self, section, orientation, role=QtCore.Qt.ItemDataRole.DisplayRole):  # noqa: N802 - Qt API
        if orientation != QtCore.Qt.Orientation.Horizontal or not 0 <= section < len(self.columns):
            return None
        column = self.columns[section]
        if role == QtCore.Qt.ItemDataRole.DisplayRole:
            return column.label(self.rows()) if isinstance(column, Quantity) else column[1]
        if role == QtCore.Qt.ItemDataRole.TextAlignmentRole:
            side = QtCore.Qt.AlignmentFlag.AlignRight if isinstance(column, Quantity) else QtCore.Qt.AlignmentFlag.AlignLeft
            return side | QtCore.Qt.AlignmentFlag.AlignVCenter
        return None

    def data(self, index, role=QtCore.Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        design, column = self.designs[index.row()], self.columns[index.column()]
        if role == self.DESIGN:
            return design
        if role == self.SORT:
            return column.of(design.values()) if isinstance(column, Quantity) else (
                design.number if column[0] == "name" else self.text(design, column))
        if role == QtCore.Qt.ItemDataRole.DisplayRole:
            return self.text(design, column)
        if role == QtCore.Qt.ItemDataRole.TextAlignmentRole and isinstance(column, Quantity):
            return QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        if role == QtCore.Qt.ItemDataRole.AccessibleTextRole:
            return f"{design.title}, {STATE_NAMES.get(design.state, design.state)}"
        return None

    @staticmethod
    def text(design: ShownDesign, column: tuple[str, str] | Quantity) -> str:
        if isinstance(column, Quantity):
            return _number_text(column, design)
        return {
            "name": design.title + (" ★" if design.row and design.row["favorite"] else ""),
            "state": STATE_NAMES.get(design.state, design.state),
            "material": material_name(design.material), "method": method_text(design.method, design.directions),
            "target": target_text(design.target, design.target_unit)}[column[0]]


def _number_text(quantity: Quantity, design: ShownDesign) -> str:
    """The number alone; the header has the unit."""
    text = quantity.text(design.values())
    unit = design.values().get("currency") if quantity.key == "cost" else quantity.unit
    return text.removesuffix(f" {unit}") if unit and quantity.key != "elapsed_s" else text


class DesignFilter(QtCore.QSortFilterProxyModel):
    """The designs that the user wants to see, in the chosen order."""

    def __init__(self, model: DesignModel) -> None:
        super().__init__(model.parent())  # as a child of the model it would be deleted twice
        self.setSourceModel(model)
        self.setSortRole(DesignModel.SORT)
        self.setDynamicSortFilter(True)
        # Names of hidden materials, methods and states
        self.hidden: dict[str, set[str]] = {"material": set(), "method": set(), "state": set()}
        self.favorites_only = self.one_of_each_shape = self.pareto_only = False

    def is_active(self) -> bool:
        return self.favorites_only or self.one_of_each_shape or self.pareto_only or any(self.hidden.values())

    def changed(self) -> None:
        self.beginFilterChange()
        self.endFilterChange(QtCore.QSortFilterProxyModel.Direction.Rows)

    def reset(self) -> None:
        for names in self.hidden.values():
            names.clear()
        self.favorites_only = self.one_of_each_shape = self.pareto_only = False
        self.changed()

    def filterAcceptsRow(self, row, _parent) -> bool:  # noqa: N802 - Qt API
        design = self.sourceModel().designs[row]
        return self._matches(design) and (not self.one_of_each_shape or self._first_of_its_shape(design))

    def _matches(self, design: ShownDesign) -> bool:
        if any(getattr(design, key) in names for key, names in self.hidden.items()):
            return False
        if self.favorites_only and not (design.row and design.row["favorite"]):
            return False
        return not self.pareto_only or bool(design.row and design.row.get("pareto"))

    def _first_of_its_shape(self, design: ShownDesign) -> bool:
        """The lightest design of the group that meets the requirements stands for the group."""
        if not design.finished:
            return False
        if not design.row["shape_group"]:
            return True
        group = [other for other in self.sourceModel().designs
                 if other.finished and other.row["shape_group"] == design.row["shape_group"] and self._matches(other)]
        return design is min(group, key=lambda other: (other.state != MEETS, other.row["mass_g"], other.number))

    def lessThan(self, left, right) -> bool:  # noqa: N802 - Qt API
        """Designs without the value come last in both directions."""
        first, second = left.data(DesignModel.SORT), right.data(DesignModel.SORT)
        descending = self.sortOrder() == QtCore.Qt.SortOrder.DescendingOrder
        if first is None or second is None:
            return (first is None and second is not None) == descending and first is not second
        return first < second

    def sort_by(self, key: str) -> None:
        """Sort by the number of the design or by a quantity, the better one first."""
        model = self.sourceModel()
        for number, column in enumerate(model.columns):
            if (column.key if isinstance(column, Quantity) else column[0]) == key:
                down = key in BY_KEY and BY_KEY[key].less is False
                self.sort(number, QtCore.Qt.SortOrder.DescendingOrder if down else QtCore.Qt.SortOrder.AscendingOrder)
                return

    def shown_designs(self) -> list[ShownDesign]:
        return [self.index(row, 0).data(DesignModel.DESIGN) for row in range(self.rowCount())]


def table_text(designs: Iterable[ShownDesign], separator: str = ",") -> str:
    """The designs as CSV with full numbers."""
    import csv
    import io

    designs = list(designs)
    rows = [design.row for design in designs if design.row]
    quantities = known_quantities(rows)
    file = io.StringIO()
    target = csv.writer(file, delimiter=separator, lineterminator="\n")
    target.writerow([title for _key, title in _TEXT_COLUMNS] + [quantity.label(rows) for quantity in quantities]
                    + [tr("Mass limit (g)"), tr("Minimum safety factor"), tr("Displacement limit (mm)"),
                       tr("Governing stress case"), tr("Governing displacement case"),
                       tr("Pareto front"), tr("Reason")])
    for design in designs:
        values = design.row or {}
        numbers = [quantity.of(values) for quantity in quantities]
        limits = values.get("requirements") or {}
        reasons = [design.error] if design.error else values.get("reasons", ())
        target.writerow([DesignModel.text(design, column) for column in _TEXT_COLUMNS]
                        + ["" if number is None else f"{number:.12g}" for number in numbers]
                        + [limits.get("mass_g"), limits.get("safety_factor"), limits.get("displacement_mm") or "",
                           values.get("stress_case"), values.get("displacement_case"), values.get("pareto"),
                           " ".join(reasons)])
    return file.getvalue()


__all__ = ["DesignFilter", "DesignModel", "QUANTITIES", "ShownDesign", "design_of_state", "designs_of_result",
           "follow_state", "table_text"]
