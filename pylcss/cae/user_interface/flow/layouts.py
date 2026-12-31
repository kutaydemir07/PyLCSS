# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The settings that each step of a CFD study shows, with their labels and units."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6 import QtCore, QtWidgets

from pylcss.cae.solver_backends.openfoam.case import K_EPSILON, LAMINAR
from pylcss.cae.solver_backends.openfoam.flow_field import AXES, FlowField
from pylcss.cae.studies.cfd import AROUND, CUSTOM_FLUID, STEADY, TRANSIENT
from pylcss.cae.studies.conditions import INLET, OPENING, OUTLET, WALL
from pylcss.cae.studies.model import Study
from pylcss.cae.studies.settings import SettingsBlock
from pylcss.cae.user_interface.study.entries import NumberEdit
from pylcss.cae.user_interface.study.forms import Field, Section
from pylcss.cae.user_interface.study.layouts.rules import both, is_on, none_of, one_of
from pylcss.translation import tr

from .texts import field_name

__all__ = ["boundary_layout", "fluid_layout", "mesh_layout", "region_layout", "solver_layout", "view_layout"]

_AROUND = one_of("region", AROUND)


def region_layout(study: Study) -> list:
    components = one_of("stream_direction", "Components")
    one_direction = none_of("stream_direction", "Components")
    automatic = tr("Automatic")
    return [
        Field("region", tr("Region")),
        *([Field("stl_unit", tr("Unit of the STL file"))] if study.parts and study.part().geometry.is_mesh_source() else []),
        Field("two_dimensional", tr("Two-dimensional flow"),
              tooltip=tr("For parts with the same cross section all along one axis. The mesh is one cell thick.")),
        Field("across_axis", tr("Axis across the flow"), visible=is_on("two_dimensional")),
        Section(tr("Freestream"), [
            Field("stream_direction", tr("Direction")),
            Field("stream_speed", tr("Velocity (m/s)"), visible=one_direction, minimum=0.0),
            *(Field(f"stream_{axis}", tr("Velocity {axis} (m/s)", axis=axis.upper()), visible=components) for axis in "xyz"),
            Field("stream_intensity", tr("Turbulence intensity (%)"), minimum=0.0, maximum=50.0,
                  tooltip=tr("About 0.1 % in a good wind tunnel, 1 % or more in the open air.")),
            Field("stream_viscosity_ratio", tr("Eddy viscosity ratio"), minimum=0.0,
                  tooltip=tr("Turbulent viscosity of the freestream divided by the viscosity of the fluid.")),
        ], visible=_AROUND),
        Section(tr("Region size"), [
            Field("room_ahead", tr("Upstream (mm)"), minimum=0.0, special_zero=automatic),
            Field("room_behind", tr("Downstream (mm)"), minimum=0.0, special_zero=automatic),
            Field("room_beside", tr("To the sides (mm)"), minimum=0.0, special_zero=automatic),
            Field("ground", tr("Ground")),
            Field("ground_side", tr("Ground side"), visible=none_of("ground", "None")),
            Field("ground_clearance", tr("Gap to the part (mm)"), visible=none_of("ground", "None"), minimum=0.0),
            Field("symmetry", tr("Symmetry plane")),
            Field("symmetry_side", tr("Omitted side"), visible=none_of("symmetry", "None")),
        ], visible=_AROUND),
        Section(tr("Force coefficients"), [
            Field("reference_area_by", tr("Reference area")),
            Field("reference_area", tr("Area (mm²)"), visible=one_of("reference_area_by", "Custom"), minimum=0.0),
        ], visible=_AROUND, collapsed=True),
    ]


def fluid_layout() -> list:
    own = one_of("fluid", CUSTOM_FLUID)
    heat = is_on("heat_transfer")
    return [
        Field("fluid", tr("Fluid")),
        Field("temperature", tr("Temperature (°C)"),
              tooltip=tr("The properties of the fluid are taken at this temperature. The freestream and a "
                         "closed region start with it.")),
        Field("density", tr("Density (kg/m³)"), visible=own, minimum=0.0),
        Field("viscosity", tr("Viscosity (mPa·s)"), visible=own, minimum=0.0),
        Field("heat_capacity", tr("Heat capacity (J/(kg·K))"), visible=both(own, heat), minimum=0.0),
        Field("conductivity", tr("Thermal conductivity (W/(m·K))"), visible=both(own, heat), minimum=0.0),
        Field("expansion", tr("Thermal expansion (1/K)"), visible=both(own, heat), minimum=0.0),
        Section(tr("Heat"), [
            Field("heat_transfer", tr("Heat transfer")),
            Field("buoyancy", tr("Buoyancy"), visible=heat, tooltip=tr("Warm fluid rises. The density changes with the temperature.")),
            Field("gravity_direction", tr("Gravity points to"), visible=both(heat, is_on("buoyancy"))),
        ]),
        Section(tr("Turbulence"), [
            Field("turbulence", tr("Model"), tooltip=tr(
                "k-omega SST suits most flows. Realizable k-epsilon suits free jets and mixing. Spalart-Allmaras is meant "
                "for wings with attached flow. A pipe flow is laminar below a Reynolds number of 2300.")),
            Field("wall_treatment", tr("Near-wall treatment"), visible=none_of("turbulence", LAMINAR, K_EPSILON), tooltip=tr(
                "Wall functions need few cells. Resolving the walls takes many thin layers and gives better heat transfer "
                "and separation. Automatic resolves the walls of slow or narrow flows.")),
        ]),
    ]


def boundary_layout(study: Study) -> list:
    """The fields of a boundary condition, by its type."""
    heat = study.solver.has_heat
    turbulent = study.solver.is_turbulent
    inlet, outlet, opening, wall = (one_of("boundary_type", kind) for kind in (INLET, OUTLET, OPENING, WALL))

    def flow_by(kind: str):
        return lambda block: (inlet(block) and block.get_property("inlet_by") == kind) or (
            outlet(block) and block.get_property("outlet_by") == kind)

    def enters(block) -> bool:
        """Whether fluid may come in through it, which then needs a temperature and turbulence."""
        return inlet(block) or opening(block)

    def pressure(block) -> bool:
        return opening(block) or flow_by("Total pressure")(block) or flow_by("Static pressure")(block)

    moving, rotating = one_of("motion", "Moving"), one_of("motion", "Rotating")
    rough = none_of("motion", "Frictionless")
    components = both(inlet, one_of("inlet_by", "Velocity components"))
    fields = [
        Field("boundary_type", tr("Type")),
        Field("inlet_by", tr("Given by"), visible=inlet),
        Field("outlet_by", tr("Given by"), visible=outlet),
        Field("velocity", tr("Velocity (m/s)"), visible=both(inlet, one_of("inlet_by", "Velocity")), minimum=0.0),
        *(Field(f"velocity_{axis}", tr("Velocity {axis} (m/s)", axis=axis.upper()), visible=components) for axis in "xyz"),
        Field("volume_flow", tr("Volume flow (m³/h)"), visible=flow_by("Volume flow"), minimum=0.0),
        Field("mass_flow", tr("Mass flow (kg/s)"), visible=flow_by("Mass flow"), minimum=0.0),
        Field("pressure", tr("Pressure (Pa)"), visible=pressure,
              tooltip=tr("Above the pressure of the surroundings. Entering fluid starts from rest at this pressure.")),
        Field("developed", tr("Developed flow profile"),
              visible=both(inlet, one_of("inlet_by", "Velocity", "Volume flow", "Mass flow")),
              tooltip=tr("The velocity falls to zero at the walls, as after a long straight pipe.")),
        Field("motion", tr("Motion"), visible=wall),
        *(Field(f"wall_velocity_{axis}", tr("Velocity {axis} (m/s)", axis=axis.upper()), visible=both(wall, moving))
          for axis in "xyz"),
        Field("rotation_speed", tr("Speed (rpm)"), visible=both(wall, rotating)),
        Field("rotation_axis", tr("Axis along"), visible=both(wall, rotating)),
        *(Field(f"axis_point_{axis}", tr("Axis through {axis} (mm)", axis=axis.upper()), visible=both(wall, rotating))
          for axis in "xyz"),
    ]
    if turbulent:
        fields.append(Field("roughness", tr("Roughness (mm)"), visible=both(wall, rough), minimum=0.0, special_zero=tr("Smooth"),
                            tooltip=tr("Equivalent sand-grain roughness. It needs wall functions and the model k-omega SST or Realizable k-epsilon.")))
    if heat:
        def heated(kind: str):
            return both(wall, both(rough, one_of("heat", kind)))

        fields += [
            Field("fluid_temperature", tr("Fluid temperature (°C)"), visible=enters),
            Field("heat", tr("Heat"), visible=both(wall, rough)),
            Field("wall_temperature", tr("Temperature (°C)"), visible=heated("Temperature")),
            Field("heat_flux", tr("Heat flux into the fluid (W/m²)"), visible=heated("Heat flux")),
            Field("heat_power", tr("Heat into the fluid (W)"), visible=heated("Heat power")),
            Field("heat_transfer", tr("Heat transfer coefficient (W/(m²·K))"), visible=heated("Convection"), minimum=0.0),
            Field("outside_temperature", tr("Outside temperature (°C)"), visible=heated("Convection")),
        ]
    if not turbulent:
        return fields
    return [*fields, Section(tr("Inlet turbulence"), [
        Field("turbulence_intensity", tr("Intensity (%)"), minimum=0.0, maximum=100.0),
        Field("turbulence_length", tr("Mixing length (mm)"), minimum=0.0, special_zero=tr("Automatic"),
              tooltip=tr("Automatic takes 7 % of the hydraulic diameter of the opening.")),
    ], visible=enters, collapsed=True)]


def mesh_layout() -> list:
    own = one_of("fineness", "Custom")
    return [
        Field("fineness", tr("Fineness")),
        Field("cell_size", tr("Cell size in the flow (mm)"), visible=own, minimum=0.0),
        Field("wall_cell_size", tr("Cell size at walls (mm)"), visible=own, minimum=0.0,
              tooltip=tr("Every refinement halves the cells, so the size is rounded to the cell size divided by 2, 4, 8 and so on.")),
        Field("refine_curved", tr("Refine faces with a small radius")),
        Field("refine_wake", tr("Refine the wake"), visible=_AROUND),
        Section(tr("Wall layers"), [
            Field("wall_layers", tr("Add layers along the walls")),
            Field("first_layer", tr("First layer height (mm)"), visible=is_on("wall_layers"), minimum=0.0,
                  special_zero=tr("Automatic"), tooltip=tr("Automatic follows from the flow at the walls and the expected y+.")),
            Field("layer_growth", tr("Growth rate"), visible=is_on("wall_layers"), minimum=1.01, maximum=2.0),
        ]),
    ]


def solver_layout() -> list:
    steady, transient = one_of("time", STEADY), one_of("time", TRANSIENT)
    return [
        Field("time", tr("Flow")),
        Field("iterations", tr("Maximum iterations"), visible=steady, minimum=1, maximum=1000000),
        Field("stop_when_steady", tr("Stop when results no longer change"), visible=steady,
              tooltip=tr("Ends the run when forces, flows and pressures have not changed for 100 iterations.")),
        Field("steady_tolerance", tr("Allowed change (%)"), visible=both(steady, is_on("stop_when_steady")), minimum=1e-4, maximum=10.0),
        Field("end_time", tr("End time (s)"), visible=transient, minimum=0.0),
        Field("saved_times", tr("Saved times"), visible=transient, minimum=1, maximum=2000),
        Section(tr("Numerics"), [
            Field("accuracy", tr("Accuracy"), tooltip=tr("First order smears the flow. Use it only to get a difficult case started.")),
            Field("relaxation", tr("Relaxation"), visible=steady,
                  tooltip=tr("Conservative changes less in each iteration. Use it when the run diverges.")),
            Field("residual_tolerance", tr("Residual limit"), visible=steady, minimum=1e-12, maximum=1e-2),
            Field("courant", tr("Maximum Courant number"), visible=transient, minimum=0.01, maximum=50.0,
                  tooltip=tr("Cells that the flow may cross in one time step. It sets the size of the time steps.")),
        ], collapsed=True),
        Section(tr("Computer"), [
            Field("cores", tr("Processor cores"), minimum=0, maximum=512, special_zero=tr("Automatic")),
            Field("time_limit_h", tr("Time limit (h)"), minimum=0.0),
            Field("external_work_dir", tr("Case folder"), special_zero=tr("Automatic"),
                  tooltip=tr("OpenFOAM files of each run. Automatic keeps the last six runs.")),
        ], collapsed=True),
    ]


# -- what is drawn of a result -------------------------------------------------------------
_MANY_CELLS = 400_000  # a cut through more takes too long to follow the slider


class _PlaceSlider(QtWidgets.QWidget):
    """Moves the cut plane through the region, or takes its place in mm."""

    _STEPS = 400

    def __init__(self, flow: FlowField, view: SettingsBlock, commit: Callable[..., None]) -> None:
        super().__init__()
        self._flow, self._view, self._commit = flow, view, commit
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setRange(0, self._STEPS)
        self.slider.setAccessibleName(tr("Position of the cut plane"))
        self.slider.setTracking(flow.grid.GetNumberOfCells() < _MANY_CELLS)
        self.slider.valueChanged.connect(self._moved)
        self.edit = NumberEdit(0.0, unit="mm")
        self.edit.setFixedWidth(76)
        self.edit.committed.connect(self._entered)
        row.addWidget(self.slider, 1)
        row.addWidget(self.edit)
        self.set_value(view.get_property("plane_place"))

    def _limits(self) -> tuple[float, float]:
        low, high = self._flow.bounds[AXES[self._view.get_property("plane_axis")]]
        return float(low), float(high)

    def set_value(self, value: Any) -> None:
        low, high = self._limits()
        self.edit.set_value(float(value))
        with QtCore.QSignalBlocker(self.slider):
            self.slider.setValue(round(self._STEPS * (float(value) - low) / ((high - low) or 1.0)))

    def _moved(self, step: int) -> None:
        low, high = self._limits()
        place = float(f"{low + (high - low) * step / self._STEPS:.4g}")
        self.edit.set_value(place)
        self._commit(min(max(place, low), high))

    def _entered(self, place: float) -> None:
        low, high = self._limits()
        self.set_value(min(max(place, low), high))
        self._commit(min(max(place, low), high))


def _plane_fields(flow: FlowField) -> list:
    """Where the cut plane is; a two-dimensional flow has no choice."""
    plane = is_on("plane")
    return [] if flow.flat_axis is not None else [
        Field("plane_axis", tr("Normal to"), visible=plane,
              also=lambda _view, axis: {"plane_place": flow.middle(AXES[axis])}),
        Field("plane_place", tr("Position (mm)"), visible=plane, wide=True,
              editor=lambda view, commit: _PlaceSlider(flow, view, commit)),
    ]


def _mesh_view_layout(flow: FlowField) -> list:
    return [Section(tr("View"), [Field("walls", tr("Surface")), Field("plane", tr("Show the cut plane")),
                                 *_plane_fields(flow)])]


def view_layout(flow: FlowField) -> list:
    """The settings of the view of *flow*."""
    if not flow.fields:
        return _mesh_view_layout(flow)
    names = {name: field_name(name) for name in (*flow.fields, *flow.wall_fields)}
    own, plane, lines, surface = one_of("scale", "Custom"), is_on("plane"), is_on("lines"), is_on("surface")
    flat = flow.flat_axis is not None
    # At a wall the speed is zero.
    says_something_there = one_of("field", "Pressure", "Total pressure", "Pressure coefficient", "Temperature")
    not_only_there = none_of("field", *flow.wall_fields)
    return [
        Field("field", tr("Field"), items=list(names), labels=names),
        Field("scale", tr("Color scale")),
        Field("low", tr("Lower limit"), visible=own),
        Field("high", tr("Upper limit"), visible=own),
        Field("walls", tr("Walls"), visible=not_only_there),
        Field("wall_colors", tr("Color walls by the field"), visible=says_something_there),
        Section(tr("Cut plane"), [
            Field("plane", tr("Show the cut plane")),
            *_plane_fields(flow),
            Field("plane_colors", tr("Colors"), visible=both(plane, not_only_there)),
            Field("plane_mesh", tr("Mesh"), visible=plane),
            Field("arrows", tr("Velocity arrows"), visible=plane),
            Field("arrow_count", tr("Number of arrows"), visible=both(plane, is_on("arrows")), minimum=20, maximum=5000),
        ]),
        Section(tr("Streamlines"), [
            Field("lines", tr("Show streamlines")),
            Field("line_start", tr("Start"), items=list(flow.seed_places), visible=lines),
            Field("line_count", tr("Number of lines"), visible=lines, minimum=2, maximum=1000),
        ], collapsed=flat),
        Section(tr("Isosurface"), [
            Field("surface", tr("Show an isosurface"), tooltip=tr("The surface on which a field has one value.")),
            Field("surface_field", tr("Field"), visible=surface, items=list(flow.fields),
                  labels={name: field_name(name) for name in flow.fields},
                  also=lambda _view, field: {"surface_value": float(f"{sum(flow.range(field)[:2]) / 2:.3g}")}),
            Field("surface_value", tr("Value"), visible=surface),
        ], collapsed=True),
    ]
