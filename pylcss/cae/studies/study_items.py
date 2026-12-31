# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""What a study is made of: parts, local mesh sizes and load cases, with their form in the study file."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .conditions import LoadSettings
from .geometry import GeometrySettings
from .materials import MaterialSettings
from .meshing import BeamSectionSettings, ShellSectionSettings
from .selection import SelectionSettings
from .settings import require_number


def _saved_number(value: Any) -> float:
    """A number from a study file; NaN when it is missing or unreadable.

    The study still opens, ``Study.issues`` names the field, and no run starts
    until it holds a number.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


# What a body is in a generative design study
DESIGN_SPACE, PRESERVED, OBSTACLE = BODY_ROLES = ("Design space", "Preserved", "Obstacle")


@dataclass
class Part:
    """One body of the study: its geometry, material and shell section."""

    name: str
    geometry: GeometrySettings = field(default_factory=GeometrySettings)
    material: MaterialSettings = field(default_factory=MaterialSettings)
    section: ShellSectionSettings = field(default_factory=ShellSectionSettings)
    beam_section: BeamSectionSettings = field(default_factory=BeamSectionSettings)
    role: str = DESIGN_SPACE

    def to_dict(self) -> dict[str, Any]:
        data = {
            "name": self.name,
            "geometry": self.geometry.to_dict()["settings"],
            "material": self.material.to_dict(),
        }
        section = self.section.to_dict()["settings"]
        if section:
            data["shell_section"] = section
        beam_section = self.beam_section.to_dict()["settings"]
        if beam_section:
            data["beam_section"] = beam_section
        if self.role != DESIGN_SPACE:
            data["role"] = self.role
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Part:
        name = str(data.get("name") or "Part")
        material = data.get("material") or {}
        return cls(
            name=name,
            geometry=GeometrySettings(name, data.get("geometry") or {}),
            material=MaterialSettings(
                str(material.get("name") or "Material"), material.get("settings") or {}
            ),
            section=ShellSectionSettings("Shell section", data.get("shell_section") or {}),
            beam_section=BeamSectionSettings("Beam Section", data.get("beam_section") or {}),
            role=data["role"] if data.get("role") in BODY_ROLES else DESIGN_SPACE,
        )


@dataclass
class MeshControl:
    """Local CAD face sizing override for a part mesh."""

    name: str
    part: str = ""
    size_mm: float = 2.0
    selection: SelectionSettings = field(
        default_factory=lambda: SelectionSettings("Face sizing")
    )

    def to_dict(self) -> dict[str, Any]:
        sel = self.selection.to_dict()["settings"]
        sel.pop("part", None)
        return {
            "name": self.name,
            "part": self.part,
            "size_mm": float(self.size_mm),
            "selection": sel,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MeshControl:
        name = str(data.get("name") or "Face sizing")
        part = str(data.get("part") or "")
        size_mm = _saved_number(data.get("size_mm"))
        sel_data = dict(data.get("selection") or {})
        if part:
            sel_data["part"] = part
        return cls(
            name=name,
            part=part,
            size_mm=size_mm,
            selection=SelectionSettings(name, sel_data),
        )


# Name of the load case of a study that defines none. Saved results and limits refer to it, so its
# spelling must not change.
ONLY_LOAD_CASE = "Load Case 1"


@dataclass
class LoadCase:
    """Loads solved together with optional linear scale factors; supports apply to every case.

    *weight* scales the case in a weighted-sum topology objective.
    """

    name: str
    loads: list[str] = field(default_factory=list)
    factors: dict[str, float] = field(default_factory=dict)
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        """Without the factors and the weight that are 1."""
        data: dict[str, Any] = {"name": self.name, "loads": list(self.loads)}
        factors = {name: float(self.factors[name]) for name in self.loads if float(self.factors.get(name, 1.0)) != 1.0}
        if factors:
            data["factors"] = factors
        if float(self.weight) != 1.0:
            data["weight"] = float(self.weight)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any], number: int) -> LoadCase:
        return cls(
            str(data.get("name") or f"Load case {number}"),
            [str(name) for name in data.get("loads") or []],
            {str(name): _saved_number(factor) for name, factor in (data.get("factors") or {}).items()},
            _saved_number(data.get("weight", 1.0)),
        )

    def factor_for(self, load_name: str) -> float:
        """Scale factor of a load; a load without an entry is not scaled."""
        if load_name not in self.factors:
            return 1.0
        return require_number(self.factors[load_name], f"Load case {self.name}: factor of {load_name}")

    def applies(self, load_name: str) -> bool:
        """Whether the load acts in this case; an unreadable factor counts until it is fixed."""
        factor = self.factors.get(load_name, 1.0)
        return factor != factor or abs(factor) > 1e-15

    def load_text(self, load_name: str) -> str:
        """The load's name with its scale factor, for lists and reports."""
        factor = self.factors.get(load_name, 1.0)
        if factor != factor:
            return f"{load_name} (factor unreadable)"
        return load_name if abs(factor - 1.0) <= 1e-9 else f"{load_name} ×{factor:g}"


def condition_from_dict(cls, data: dict[str, Any]):
    name = str(data.get("name") or cls.TITLE)
    settings = data.get("settings") or {}
    return cls(
        name,
        cls.complete_saved(settings) if cls is LoadSettings else settings,
        SelectionSettings(name, data.get("selection") or {}),
    )
