# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Read and write triangle meshes as 3MF (3MF Core Specification 1.3).

A 3MF file is a zip archive with an XML model. Unlike STL it has a unit and shared vertices.
"""

from __future__ import annotations

import posixpath
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

_CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
_MODEL_TYPE = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
_PRODUCTION_PATH = "{http://schemas.microsoft.com/3dmanufacturing/production/2015/06}path"
_UNITS_MM = {"micron": 1e-3, "millimeter": 1.0, "centimeter": 10.0, "inch": 25.4, "foot": 304.8, "meter": 1000.0}
_CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
_RELATIONSHIPS = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    f'<Relationship Id="rel0" Target="/3D/3dmodel.model" Type="{_MODEL_TYPE}"/></Relationships>')
_ROWS_AT_ONCE = 50_000


def _write_rows(stream, form: str, values: np.ndarray) -> None:
    for start in range(0, len(values), _ROWS_AT_ONCE):
        part = values[start:start + _ROWS_AT_ONCE]
        stream.write((form * len(part) % tuple(part.ravel().tolist())).encode("ascii"))


def write_mesh_3mf(path: str | Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Write one mesh with coordinates in mm."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as package:
        package.writestr("[Content_Types].xml", _CONTENT_TYPES)
        package.writestr("_rels/.rels", _RELATIONSHIPS)
        with package.open("3D/3dmodel.model", "w", force_zip64=True) as stream:
            stream.write(f'<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xmlns="{_CORE}"><resources>'
                         '<object id="1" type="model"><mesh><vertices>'.encode("ascii"))
            _write_rows(stream, '<vertex x="%.8g" y="%.8g" z="%.8g"/>', np.asarray(vertices, dtype=float))
            stream.write(b"</vertices><triangles>")
            _write_rows(stream, '<triangle v1="%d" v2="%d" v3="%d"/>', np.asarray(faces))
            stream.write(b'</triangles></mesh></object></resources><build><item objectid="1"/></build></model>')


def _placement(element) -> np.ndarray:
    """Transform of a component or build item: four rows of three, for row vectors."""
    text = element.get("transform")
    if not text:
        return np.vstack((np.eye(3), np.zeros(3)))
    return np.array(text.split(), dtype=float).reshape((4, 3))


class _Model:
    """One model part of a package."""

    def __init__(self, stream):
        self.meshes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        #: Parts of an object: path or None, object id, placement
        self.components: dict[str, list[tuple[str | None, str, np.ndarray]]] = {}
        self.items: list[tuple[str | None, str, np.ndarray]] = []
        self.scale = 1.0
        points, corners, parts = [], [], []
        for event, element in ElementTree.iterparse(stream, events=("start", "end")):
            name = element.tag.rpartition("}")[2]
            if event == "start":
                if name == "model":
                    self.scale = _UNITS_MM[element.get("unit", "millimeter")]
                continue
            if name == "vertex":
                points.append((element.get("x"), element.get("y"), element.get("z")))
            elif name == "triangle":
                corners.append((element.get("v1"), element.get("v2"), element.get("v3")))
            elif name in {"component", "item"}:
                entry = element.get(_PRODUCTION_PATH), element.get("objectid"), _placement(element)
                (parts if name == "component" else self.items).append(entry)
            elif name == "object":
                key = element.get("id")
                if corners:
                    self.meshes[key] = np.array(points, dtype=float), np.array(corners, dtype=np.int64)
                self.components[key] = parts
                points, corners, parts = [], [], []
            if name in {"vertex", "triangle", "vertices", "triangles", "mesh", "object"}:
                element.clear()


def _main_model(package: zipfile.ZipFile) -> str:
    for relation in ElementTree.fromstring(package.read("_rels/.rels")):
        if relation.get("Type") == _MODEL_TYPE:
            return relation.get("Target", "").lstrip("/")
    raise ValueError("The 3MF file contains no model.")


def read_mesh_3mf(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the vertices in mm and the triangles of everything the file wants to build."""
    try:
        with zipfile.ZipFile(path) as package:
            main = _main_model(package)
            models: dict[str, _Model] = {}
            vertices, faces = [], []

            def add(part: str, key: str, placements: list[np.ndarray]) -> None:
                if len(placements) > 32:
                    raise ValueError("The objects of the 3MF file contain each other.")
                if part not in models:
                    with package.open(part) as stream:
                        models[part] = _Model(stream)
                model = models[part]
                if key in model.meshes:
                    points, corners = model.meshes[key]
                    for placement in reversed(placements):
                        points = points @ placement[:3] + placement[3]
                        if np.linalg.det(placement[:3]) < 0.0:
                            corners = corners[:, ::-1]
                    faces.append(corners + sum(map(len, vertices)))
                    vertices.append(points * models[main].scale)
                for other, child, placement in model.components.get(key, ()):
                    add(posixpath.normpath(other).lstrip("/") if other else part, child, [*placements, placement])

            with package.open(main) as stream:
                models[main] = _Model(stream)
            for other, key, placement in models[main].items:
                add(posixpath.normpath(other).lstrip("/") if other else main, key, [placement])
    except (KeyError, TypeError, zipfile.BadZipFile, ElementTree.ParseError) as error:
        raise ValueError(f"{Path(path).name} is not a valid 3MF file.") from error
    if not faces:
        raise ValueError(f"{Path(path).name} does not contain a triangle mesh.")
    return np.vstack(vertices), np.vstack(faces)


__all__ = ["read_mesh_3mf", "write_mesh_3mf"]
