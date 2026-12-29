# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""All lattice cells and what the other modules have to know about them."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from pylcss.cae.studies.value_labels import value_label

from .tpms_functions import SURFACES


@dataclass(frozen=True)
class LatticeFamily:
    """One type of cell."""

    key: str
    #: Name in study files; ``label`` is the name on screen
    display_name: str
    #: ``tpms``, ``strut``, ``prismatic``, ``spinodoid``, ``voronoi`` or ``mesh``
    kind: str
    #: Surface or strut pattern, which several cells can share
    base: str
    #: ``sheet`` or ``skeletal`` for a TPMS
    wall_mode: str = ""
    #: The cell is a cube with cubic stiffness, so the lattice optimization can use it.
    homogenized: bool = False
    #: Samples along a cell edge below which the thinnest places of a 20 % cell break. The walls and
    #: the smooth surface of a TPMS set its sampling instead.
    samples: float = 0.0
    #: Neck of a TPMS network, in cell sizes: where two nodes meet first when the density grows
    neck: tuple[float, float, float] | None = None
    #: Parts of the cell that never touch
    networks: int = 1

    @property
    def label(self) -> str:
        return value_label(self.display_name)

    @property
    def is_tpms(self) -> bool:
        return self.kind == "tpms"

    @property
    def is_strut(self) -> bool:
        return self.kind == "strut"

    @property
    def is_prismatic(self) -> bool:
        return self.kind == "prismatic"

    @property
    def is_spinodoid(self) -> bool:
        return self.kind == "spinodoid"

    @property
    def is_voronoi(self) -> bool:
        return self.kind == "voronoi"

    @property
    def is_mesh_lattice(self) -> bool:
        return self.kind == "mesh"

    @property
    def has_struts(self) -> bool:
        """The cell consists of round struts, so its size is a strut diameter."""
        return self.kind in {"strut", "voronoi", "mesh"}

    @property
    def has_walls(self) -> bool:
        """The cell consists of thin walls."""
        return self.is_prismatic or (self.is_tpms and self.wall_mode == "sheet")

    @property
    def implicit(self) -> Callable[..., np.ndarray] | None:
        return SURFACES.get(self.base)


def _sheet(key: str, name: str, *, homogenized: bool = True, networks: int = 1) -> LatticeFamily:
    return LatticeFamily(key, name, "tpms", key, "sheet", homogenized, networks=networks)


def _network(key: str, name: str, base: str, *, neck: tuple[float, float, float],
             homogenized: bool = True) -> LatticeFamily:
    return LatticeFamily(key, name, "tpms", base, "skeletal", homogenized, neck=neck)


def _strut(key: str, name: str, samples: float, *, homogenized: bool = True) -> LatticeFamily:
    return LatticeFamily(key, name, "strut", key, homogenized=homogenized, samples=samples)


_FAMILY_LIST = (
    _sheet("gyroid", "Gyroid Lattice"),
    _sheet("diamond", "Diamond Lattice"),
    _sheet("primitive", "Schwarz Primitive Lattice"),
    _sheet("iwp", "Schoen I-WP Lattice"),
    _sheet("neovius", "Neovius Lattice"),
    _sheet("fischer_koch", "Fischer-Koch S Lattice", homogenized=False),
    _sheet("lidinoid", "Lidinoid Lattice"),
    _sheet("split_p", "Split-P Lattice", homogenized=False),
    _sheet("frd", "Schoen F-RD Lattice"),
    _sheet("double_gyroid", "Double Gyroid Lattice", homogenized=False, networks=2),
    _network("gyroid_skeletal", "Gyroid Network (Skeletal)", "gyroid", neck=(0.0, 0.25, 0.625)),
    _network("diamond_skeletal", "Diamond Network (Skeletal)", "diamond", neck=(0.0, 0.0, 0.75)),
    _network("iwp_skeletal", "I-WP Network (Skeletal)", "iwp", neck=(0.0, 0.25, 0.5)),
    _network("primitive_skeletal", "Primitive Network (Skeletal)", "primitive", neck=(0.0, 0.5, 0.5),
             homogenized=False),
    _network("fischer_koch_skeletal", "Fischer-Koch S Network (Skeletal)", "fischer_koch",
             neck=(0.0499, 0.4429, 0.5804), homogenized=False),
    _strut("cubic", "Cubic Lattice", 6),
    _strut("bcc", "BCC Lattice", 10),
    _strut("bccz", "BCC-Z Lattice", 12, homogenized=False),
    _strut("octet", "Octet Truss Lattice", 16),
    _strut("fccz", "FCC-Z Lattice", 20, homogenized=False),
    _strut("diamond_truss", "Diamond Truss Lattice", 10),
    _strut("fcc", "FCC Lattice", 12),
    _strut("kelvin", "Kelvin Foam Lattice", 14),
    _strut("auxetic", "Auxetic Re-Entrant Lattice", 16),
    _strut("fluorite", "Fluorite Lattice", 14),
    _strut("kagome", "3D Kagome Lattice", 16),
    _strut("star", "Star Truss Lattice", 16),
    LatticeFamily("honeycomb", "Honeycomb Lattice", "prismatic", "honeycomb", samples=8),
    LatticeFamily("auxetic_honeycomb", "Auxetic Honeycomb Lattice", "prismatic", "auxetic_honeycomb", samples=14),
    LatticeFamily("triangular_honeycomb", "Triangular Isogrid Lattice", "prismatic", "triangular_honeycomb", samples=10),
    LatticeFamily("square_grid", "Square Grid Lattice", "prismatic", "square_grid", samples=8),
    LatticeFamily("spinodoid", "Spinodoid Metamaterial", "spinodoid", "spinodoid", samples=10),
    LatticeFamily("voronoi", "3D Voronoi Foam Lattice", "voronoi", "voronoi", samples=12),
    LatticeFamily("mesh_lattice", "Conformal Mesh Lattice", "mesh", "mesh", samples=12),
)

FAMILIES: dict[str, LatticeFamily] = {family.key: family for family in _FAMILY_LIST}

ALL_INFILL_FAMILY_NAMES: tuple[str, ...] = tuple(family.display_name for family in _FAMILY_LIST)
TPMS_FAMILIES: tuple[str, ...] = tuple(key for key, family in FAMILIES.items() if family.is_tpms)
STRUT_FAMILIES: tuple[str, ...] = tuple(key for key, family in FAMILIES.items() if family.is_strut)
HOMOGENIZED_FAMILIES: tuple[str, ...] = tuple(key for key, family in FAMILIES.items() if family.homogenized)

#: Other names, also from older study files.
_ALIASES: dict[str, str] = {
    "": "solid",
    "none": "solid",
    "solid": "solid",
    "solid envelope": "solid",
    "schwarz p": "primitive",
    "schwarz primitive": "primitive",
    "primitive": "primitive",
    "p": "primitive",
    "schwarz d": "diamond",
    "schoen iwp": "iwp",
    "schoen i wp": "iwp",
    "i wp": "iwp",
    "iwp": "iwp",
    "schoen frd": "frd",
    "schoen f rd": "frd",
    "f rd": "frd",
    "frd": "frd",
    "double gyroid": "double_gyroid",
    "fischer koch": "fischer_koch",
    "fischer koch s": "fischer_koch",
    "split p": "split_p",
    "octet truss": "octet",
    "bcc z": "bccz",
    "fcc z": "fccz",
    "fcc": "fcc",
    "diamond truss": "diamond_truss",
    "kelvin": "kelvin",
    "kelvin foam": "kelvin",
    "tetrakaidecahedron": "kelvin",
    "auxetic": "auxetic",
    "re entrant": "auxetic",
    "reentrant": "auxetic",
    "fluorite": "fluorite",
    "kagome": "kagome",
    "3d kagome": "kagome",
    "pyrochlore": "kagome",
    "star": "star",
    "star truss": "star",
    "auxetic honeycomb": "auxetic_honeycomb",
    "triangular honeycomb": "triangular_honeycomb",
    "triangular isogrid": "triangular_honeycomb",
    "isogrid": "triangular_honeycomb",
    "square grid": "square_grid",
    "spinodoid": "spinodoid",
    "spinodal": "spinodoid",
    "voronoi": "voronoi",
    "3d voronoi": "voronoi",
    "voronoi foam": "voronoi",
    "mesh lattice": "mesh_lattice",
    "conformal mesh": "mesh_lattice",
    "conformal mesh lattice": "mesh_lattice",
    "gyroid network": "gyroid_skeletal",
    "diamond network": "diamond_skeletal",
    "i wp network": "iwp_skeletal",
    "iwp network": "iwp_skeletal",
    "primitive network": "primitive_skeletal",
    "fischer koch network": "fischer_koch_skeletal",
}


def _flatten(value: str) -> str:
    return str(value or "").strip().lower().replace("-", " ").replace("_", " ")


#: Saved projects contain the display name, so an exact match comes first: "Diamond Truss Lattice"
#: must not be whittled down to "diamond".
_DISPLAY_KEYS: dict[str, str] = {
    _flatten(family.display_name): family.key for family in FAMILIES.values()
}


def normalize_family_key(value: str) -> str:
    """Return the canonical family key for a display name or key.

    Accepts the inspector's display strings, the stored graph-property values
    from older projects, and the keys themselves. Returns ``"solid"`` for the
    solid envelope and ``""`` when nothing matches.
    """
    text = _flatten(value)
    if text in _DISPLAY_KEYS:
        return _DISPLAY_KEYS[text]
    compact = text.replace(" ", "_")
    if compact in FAMILIES:
        return compact
    if text in _ALIASES:
        return _ALIASES[text]
    # Then try without the last word.
    for suffix in (" lattice", " truss", " network", " (skeletal)", " skeletal"):
        if text.endswith(suffix):
            trimmed = text[: -len(suffix)].strip()
            if trimmed in _DISPLAY_KEYS:
                return _DISPLAY_KEYS[trimmed]
            if trimmed.replace(" ", "_") in FAMILIES:
                return trimmed.replace(" ", "_")
            if trimmed in _ALIASES:
                return _ALIASES[trimmed]
            break
    return ""


def family_for(value: str) -> LatticeFamily | None:
    """Return the registry entry for a display name or key, or ``None``."""
    return FAMILIES.get(normalize_family_key(value))


__all__ = [
    "ALL_INFILL_FAMILY_NAMES",
    "FAMILIES",
    "HOMOGENIZED_FAMILIES",
    "STRUT_FAMILIES",
    "TPMS_FAMILIES",
    "LatticeFamily",
    "family_for",
    "normalize_family_key",
]
