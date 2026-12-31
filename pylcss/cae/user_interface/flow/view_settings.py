# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""What is drawn of a flow. The study keeps these settings, so a result opens as it was left."""

from __future__ import annotations

from typing import Any

import numpy as np

from pylcss.cae.solver_backends.openfoam.flow_field import AXES, FlowField
from pylcss.cae.studies.settings import SettingsBlock

__all__ = ["FlowView"]

_NAMES = "XYZ"


class FlowView(SettingsBlock):
    KIND = "flow view"
    TITLE = "Flow view"

    def declare(self) -> None:
        self.create_property("field", "Velocity", widget_type="combo", items=("Velocity",))
        self.create_property("scale", "Automatic", widget_type="combo", items=("Automatic", "Custom"))
        self.create_property("low", 0.0, widget_type="float")
        self.create_property("high", 1.0, widget_type="float")
        self.create_property("walls", "Solid", widget_type="combo", items=("Solid", "Transparent", "Hidden"))
        self.create_property("wall_colors", True, widget_type="bool")
        # Cut plane
        self.create_property("plane", True, widget_type="bool")
        self.create_property("plane_axis", "Y", widget_type="combo", items=tuple(AXES))
        self.create_property("plane_place", 0.0, widget_type="float")  # mm
        self.create_property("plane_colors", True, widget_type="bool")
        self.create_property("plane_mesh", False, widget_type="bool")
        self.create_property("arrows", False, widget_type="bool")
        self.create_property("arrow_count", 400, widget_type="int")
        # Streamlines
        self.create_property("lines", False, widget_type="bool")
        self.create_property("line_start", "Inlets", widget_type="combo",
                             items=("Around the part", "Inlets", "Cut plane", "Whole region"))
        self.create_property("line_count", 80, widget_type="int")
        # Isosurface
        self.create_property("surface", False, widget_type="bool")
        self.create_property("surface_field", "Velocity", widget_type="combo", items=("Velocity",))
        self.create_property("surface_value", 0.0, widget_type="float")

    @classmethod
    def of(cls, flow: FlowField, saved: dict[str, Any] | None = None) -> FlowView:
        """The settings that suit *flow*, with those that were *saved* for the study."""
        view = cls()
        external, flat = bool(flow.payload.get("external")), flow.flat_axis
        axis = flat if flat is not None else _open_axis(flow)
        view.update({"plane_axis": _NAMES[axis], "plane_place": float(f"{flow.middle(axis):.6g}"),
                     "walls": "Solid" if external else "Transparent"})
        if flow.fields:
            # Around a part a cut plane would be a wall of one color that hides half of the streamlines.
            view.update({"line_start": flow.seed_places[0], "lines": flat is None, "plane": flat is not None or not external,
                         "line_count": 60 if external and flat is None else 80,
                         "field": "Pressure" if external and flat is None else "Velocity",
                         "surface_value": float(f"{np.mean(flow.range('Velocity')[:2]):.3g}")})
        else:  # only a mesh
            view.update({"walls": "Solid", "plane": True, "plane_colors": False, "plane_mesh": True})
        saved = {name: value for name, value in (saved or {}).items() if view.has_property(name)}
        if flat is not None:  # another plane would cut the one layer of cells
            for name in ("plane", "plane_axis", "plane_place"):
                saved.pop(name, None)
        view.update(saved)
        view.fit(flow)
        return view

    def fit(self, flow: FlowField) -> None:
        """Replace what *flow* does not have."""
        known = (*flow.fields, *flow.wall_fields)
        if known and self.get_property("field") not in known:
            self.set_property("field", known[0])
        if known and self.get_property("surface_field") not in flow.fields:
            self.set_property("surface_field", flow.fields[0])
        if self.get_property("line_start") not in flow.seed_places:
            self.set_property("line_start", flow.seed_places[0])
        low, high = flow.bounds[self.axis]
        self.set_property("plane_place", float(np.clip(float(self.get_property("plane_place")), low, high)))

    @property
    def axis(self) -> int:
        return AXES[self.get_property("plane_axis")]


def _open_axis(flow: FlowField) -> int:
    """Across which axis a plane shows most of the flow."""
    if flow.payload.get("external"):
        reference = flow.payload.get("reference") or {}
        side = np.abs(np.cross(reference.get("stream") or (1, 0, 0), reference.get("lift") or (0, 0, 1)))
        if side.max() > 0.9:
            return int(side.argmax())
    sizes = [float(_area(flow.cut(axis, flow.middle(axis)))) for axis in range(3)]
    return int(np.argmax(sizes))


def _area(plane: Any) -> float:
    from pylcss.cae.solver_backends.openfoam.flow_field import surface_area

    return surface_area(plane)
