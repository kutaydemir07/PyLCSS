# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Write closed triangle surfaces as STEP solids (ISO 10303-214), one flat face per triangle.

OpenCascade needs a minute and a half and 150 MB for 60,000 triangles. The text written here takes
two seconds and a third of the size, because the faces share their edges, points and nothing else.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

#: Decimals of a coordinate in mm
_DECIMALS = 7
_ROWS_AT_ONCE = 20_000

_HEADER = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Solid of flat triangles'),'2;1');
FILE_NAME('{file}','{time}',(''),(''),'PyLCSS','PyLCSS','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN {{ 1 0 10303 214 1 1 1 1 }}'));
ENDSEC;
DATA;
#1=APPLICATION_CONTEXT('automotive design');
#2=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#1);
#3=PRODUCT_CONTEXT('',#1,'mechanical');
#4=PRODUCT('{name}','{name}','',(#3));
#5=PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,(#4));
#6=PRODUCT_DEFINITION_FORMATION('','',#4);
#7=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');
#8=PRODUCT_DEFINITION('design','',#6,#7);
#9=PRODUCT_DEFINITION_SHAPE('','',#8);
#10=SHAPE_DEFINITION_REPRESENTATION(#9,#11);
#12=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));
#13=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));
#14=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());
#15=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-06),#12,'distance_accuracy_value','');
#16=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#15))GLOBAL_UNIT_ASSIGNED_CONTEXT((#12,#13,#14))REPRESENTATION_CONTEXT('',''));
#17=CARTESIAN_POINT('',(0.,0.,0.));
#18=DIRECTION('',(0.,0.,1.));
#19=DIRECTION('',(1.,0.,0.));
#20=AXIS2_PLACEMENT_3D('',#17,#18,#19);
"""
_FIRST = 21

_VERTEX = "#%d=CARTESIAN_POINT('',(%.7f,%.7f,%.7f));\n#%d=VERTEX_POINT('',#%d);\n"
_EDGE = ("#%d=DIRECTION('',(%.9f,%.9f,%.9f));\n#%d=VECTOR('',#%d,1.);\n#%d=LINE('',#%d,#%d);\n"
         "#%d=EDGE_CURVE('',#%d,#%d,#%d,.T.);\n")
_FACE = ("#%d=DIRECTION('',(%.9f,%.9f,%.9f));\n#%d=AXIS2_PLACEMENT_3D('',#%d,#%d,#%d);\n#%d=PLANE('',#%d);\n"
         "#%d=ORIENTED_EDGE('',*,*,#%d,.%s.);\n#%d=ORIENTED_EDGE('',*,*,#%d,.%s.);\n"
         "#%d=ORIENTED_EDGE('',*,*,#%d,.%s.);\n#%d=EDGE_LOOP('',(#%d,#%d,#%d));\n#%d=FACE_OUTER_BOUND('',#%d,.T.);\n"
         "#%d=ADVANCED_FACE('',(#%d),#%d,.T.);\n")
_EDGE_LINES, _FACE_LINES = 4, 9


def _rows(form: str, *columns) -> Iterator[str]:
    """Fill the columns into the form, one row after the other."""
    columns = [column.tolist() for column in columns]
    for start in range(0, len(columns[0]), _ROWS_AT_ONCE):
        yield "".join([form % row for row in zip(*(column[start:start + _ROWS_AT_ONCE] for column in columns))])


def _references(numbers) -> str:
    text = [f"#{number}" for number in numbers]
    return ",\n".join(",".join(text[i:i + 12]) for i in range(0, len(text), 12))


def _shells(mesh: trimesh.Trimesh) -> list[np.ndarray]:
    """Return the faces of each shell, every face next to one that comes before it.

    A CAD program puts a shell together face by face. In this order OpenCascade opens 20,000
    triangles in 13 s instead of 136 s.
    """
    count = len(mesh.faces)
    pairs = mesh.face_adjacency
    neighbors = coo_matrix((np.ones(len(pairs), dtype=np.int8), tuple(pairs.T)), shape=(count, count)).tocsr()
    shell = connected_components(neighbors, directed=False)[1]
    first = np.unique(shell, return_index=True)[1]
    return [breadth_first_order(neighbors, start, directed=False, return_predecessors=False) for start in first]


def group_shells(vertices: np.ndarray, faces: np.ndarray) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """Return the faces of the outer shell and of the cavities of each body."""
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    if not mesh.is_volume:
        raise ValueError("The surface of the lattice is not closed.")
    groups = _shells(mesh)
    pieces = [trimesh.Trimesh(vertices, faces[group], process=False) for group in groups]
    volumes = np.array([piece.volume for piece in pieces])
    outer = [i for i in np.argsort(volumes) if volumes[i] > 0.0]
    bodies = {i: (groups[i], []) for i in outer}
    for i in np.flatnonzero(volumes < 0.0):
        # A cavity belongs to the smallest body around it.
        corner = vertices[faces[groups[i][0], 0]][None]
        around = next((j for j in outer if pieces[j].contains(corner)[0]), None)
        if around is None:
            raise ValueError("The surface of the lattice crosses itself.")
        bodies[around][1].append(groups[i])
    return list(bodies.values())


def write_triangle_step(path: str | Path, vertices: np.ndarray, faces: np.ndarray, name: str) -> None:
    """Write triangles with outward normals and coordinates in mm."""
    path = Path(path)
    # The planes and lines have to fit the coordinates as they stand in the file.
    points = np.round(np.asarray(vertices, dtype=float), _DECIMALS) + 0.0
    faces = np.asarray(faces, dtype=np.int64)
    bodies = group_shells(points, faces)
    corners = points[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    if not np.all(lengths > 0.0):
        raise ValueError("The surface of the lattice has triangles without an area.")
    normals /= lengths[:, None]

    sides = faces[:, [0, 1, 1, 2, 2, 0]].reshape((-1, 2))
    edges, edge_of_side = np.unique(np.sort(sides, axis=1), axis=0, return_inverse=True)
    edge_of_side = edge_of_side.reshape((-1, 3))
    ahead = np.where((sides[:, 0] < sides[:, 1]).reshape((-1, 3)), "T", "F")
    ways = points[edges[:, 1]] - points[edges[:, 0]]
    ways /= np.linalg.norm(ways, axis=1, keepdims=True)

    point = _FIRST + 2 * np.arange(len(points))
    edge = _FIRST + 2 * len(points) + _EDGE_LINES * np.arange(len(edges))
    face = _FIRST + 2 * len(points) + _EDGE_LINES * len(edges) + _FACE_LINES * np.arange(len(faces))
    number = _FIRST + 2 * len(points) + _EDGE_LINES * len(edges) + _FACE_LINES * len(faces)
    curve = edge + 3
    first = edge_of_side[:, 0]

    text = name.replace("'", "''")
    with path.open("w", encoding="ascii", errors="replace", newline="\n") as file:
        file.write(_HEADER.format(file=path.name.replace("'", "''"), name=text,
                                  time=datetime.now().isoformat(timespec="seconds")))
        file.writelines(_rows(_VERTEX, point, *points.T, point + 1, point))
        file.writelines(_rows(_EDGE, edge, *ways.T, edge + 1, edge, edge + 2, point[edges[:, 0]], edge + 1,
                              edge + 3, point[edges[:, 0]] + 1, point[edges[:, 1]] + 1, edge + 2))
        file.writelines(_rows(_FACE, face, *normals.T, face + 1, point[faces[:, 0]], face, edge[first],
                              face + 2, face + 1,
                              face + 3, curve[edge_of_side[:, 0]], ahead[:, 0],
                              face + 4, curve[edge_of_side[:, 1]], ahead[:, 1],
                              face + 5, curve[edge_of_side[:, 2]], ahead[:, 2],
                              face + 6, face + 3, face + 4, face + 5, face + 7, face + 6, face + 8, face + 7, face + 2))
        solids = []
        for outer, cavities in bodies:
            file.write(f"#{number}=CLOSED_SHELL('',({_references(face[outer] + 8)}));\n")
            shell, voids = number, []
            for cavity in cavities:
                file.write(f"#{number + 1}=CLOSED_SHELL('',({_references(face[cavity] + 8)}));\n"
                           f"#{number + 2}=ORIENTED_CLOSED_SHELL('',*,#{number + 1},.T.);\n")
                number += 2
                voids.append(number)
            number += 1
            solids.append(number)
            file.write(f"#{number}=BREP_WITH_VOIDS('{text}',#{shell},({_references(voids)}));\n" if voids
                       else f"#{number}=MANIFOLD_SOLID_BREP('{text}',#{shell});\n")
            number += 1
        file.write(f"#11=ADVANCED_BREP_SHAPE_REPRESENTATION('{text}',({_references([20, *solids])}),#16);\n"
                   "ENDSEC;\nEND-ISO-10303-21;\n")


__all__ = ["group_shells", "write_triangle_step"]
