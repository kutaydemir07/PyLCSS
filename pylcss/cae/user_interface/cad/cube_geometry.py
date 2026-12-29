# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Corners, edges and faces of the orientation cube, and where they are on the screen."""

from __future__ import annotations

import numpy as np

SIZE = 140  # of the picture in logical pixels
# Seen along a body diagonal the outline reaches sqrt(3) from the center.
SCALE = (SIZE / 2.0 - 10.0) / np.sqrt(3.0)

# X points to the right, Y to the back and Z to the top.
CORNERS = np.array([
    (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
    (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], dtype=float)
EDGES = ((4, 5), (5, 6), (6, 7), (7, 4), (0, 1), (1, 2), (2, 3), (3, 0), (4, 0), (5, 1), (6, 2), (7, 3))
FACES = ((4, 5, 6, 7), (3, 2, 1, 0), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7))
FACE_LABELS = ("TOP", "BOTTOM", "FRONT", "BACK", "RIGHT", "LEFT")
# Directions to the right and up in which a label reads upright in the view its face selects.
LABEL_AXES = (
    ((1, 0, 0), (0, 1, 0)), ((1, 0, 0), (0, -1, 0)), ((1, 0, 0), (0, 0, 1)),
    ((-1, 0, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1)), ((0, -1, 0), (0, 0, 1)))

_NORMALS = np.array([CORNERS[list(face)].mean(axis=0) for face in FACES])
_ITEMS = {"corner": tuple((index,) for index in range(8)), "edge": EDGES, "face": FACES}
_FACES_OF = {
    kind: [[index for index, face in enumerate(FACES) if set(corners) <= set(face)] for corners in items]
    for kind, items in _ITEMS.items()}
# A corner is hit within 7 pixels, an edge within 5.
_CORNER_REACH, _EDGE_REACH = 7.0, 5.0


def view_direction(kind: str, index: int) -> tuple[float, float, float]:
    """Where the camera stands for a click on a corner, edge or face."""
    return tuple(CORNERS[list(_ITEMS[kind][index])].mean(axis=0).tolist())


def view_up_for(direction) -> tuple[float, float, float]:
    """Upward direction of a standard view: Z, or X to the right in the views from above and below."""
    direction = _unit(direction)
    upward = np.array((0.0, 0.0, 1.0))
    if abs(direction[2]) > 0.95:
        upward = np.array((0.0, 1.0 if direction[2] > 0.0 else -1.0, 0.0))
    return tuple(_unit(upward - direction * (upward @ direction)).tolist())


def camera_rotation(position, focal_point, view_up) -> np.ndarray | None:
    """Right, up and backward direction of a camera as rows, or None if they are not defined."""
    forward = _unit(np.subtract(focal_point, position))
    right = _unit(np.cross(forward, view_up))
    if not forward.any() or not right.any():
        return None
    return np.array([right, _unit(np.cross(right, forward)), -forward])


class CubePose:
    """The cube as a camera sees it, in pixels from the top left corner of its picture."""

    def __init__(self, rotation: np.ndarray) -> None:
        self.rotation = rotation
        turned = CORNERS @ rotation.T
        self.corners = SIZE / 2.0 + turned[:, :2] * (SCALE, -SCALE)
        self.depth = turned[:, 2]
        self.facing = _NORMALS @ rotation[2]

    def on_screen(self, direction) -> tuple[float, float]:
        """A direction of length one on the screen."""
        x, y, _depth = self.rotation @ np.asarray(direction, dtype=float)
        return float(x), float(-y)

    def is_visible(self, kind: str, index: int) -> bool:
        """An item at the outline is visible, one at the back is not."""
        return self.facing[_FACES_OF[kind][index]].max() > 1e-6

    def item_at(self, x: float, y: float) -> tuple[str, int] | None:
        """Kind and index of the corner, edge or face at a point. Corners come first, then edges."""
        point = np.array((x, y))
        for kind, reach in (("corner", _CORNER_REACH), ("edge", _EDGE_REACH)):
            near = []
            for index, corners in enumerate(_ITEMS[kind]):
                distance = _distance(point, self.corners[corners[0]], self.corners[corners[-1]])
                if distance <= reach and self.is_visible(kind, index):
                    near.append((distance, -self.depth[list(corners)].mean(), index))
            if near:
                return kind, min(near)[-1]
        for index in np.argsort(-self.facing):
            if self.facing[index] > 1e-6 and _is_inside(point, self.corners[list(FACES[index])]):
                return "face", int(index)
        return None


def _unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    length = float(np.linalg.norm(vector))
    return vector / length if length > 1e-12 else np.zeros(3)


def _distance(point, start, end) -> float:
    """Distance of a point from the line between two others."""
    along = end - start
    share = np.clip((point - start) @ along / max(along @ along, 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(point - start - share * along))


def _is_inside(point, polygon) -> bool:
    """Whether a point is in a convex polygon."""
    side = np.roll(polygon, -1, axis=0) - polygon
    to_point = point - polygon
    turn = side[:, 0] * to_point[:, 1] - side[:, 1] * to_point[:, 0]
    return bool((turn >= -1e-9).all() or (turn <= 1e-9).all())
