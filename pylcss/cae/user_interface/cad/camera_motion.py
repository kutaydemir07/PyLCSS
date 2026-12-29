# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""How a VTK camera turns, moves and zooms about a point that keeps its place on the screen."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

__all__ = ["CameraPose", "camera_look", "orbit_camera", "pan_camera", "roll_camera", "zoom_camera"]


def _unit(vector):
    length = float(np.linalg.norm(vector))
    return vector / length if length > 1e-12 else vector


def camera_look(camera: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Position, focal point and the unit view direction and view-up of a camera."""
    position = np.asarray(camera.GetPosition(), dtype=float)
    focal = np.asarray(camera.GetFocalPoint(), dtype=float)
    forward = _unit(focal - position)
    up = np.asarray(camera.GetViewUp(), dtype=float)
    return position, focal, forward, _unit(up - forward * float(up @ forward))


def _turn(axis, degrees):
    return Rotation.from_rotvec(np.radians(degrees) * axis)


def _turn_camera(camera, turn, pivot):
    position, focal, _forward, up = camera_look(camera)
    pivot = np.asarray(pivot, dtype=float)
    camera.SetPosition(*(pivot + turn.apply(position - pivot)))
    camera.SetFocalPoint(*(pivot + turn.apply(focal - pivot)))
    camera.SetViewUp(*turn.apply(up))


def orbit_camera(camera: Any, azimuth: float, elevation: float, pivot: Any) -> None:
    """Turn the camera by degrees about *pivot*."""
    _position, _focal, forward, up = camera_look(camera)
    around = _turn(up, azimuth)
    over = _turn(around.apply(np.cross(forward, up)), -elevation)
    _turn_camera(camera, over * around, pivot)


def roll_camera(camera: Any, degrees: float, pivot: Any) -> None:
    """Turn the picture clockwise about *pivot*."""
    _position, _focal, forward, _up = camera_look(camera)
    # The picture turns against the camera.
    _turn_camera(camera, _turn(forward, -degrees), pivot)


def pan_camera(camera: Any, right: float, up: float) -> None:
    """Move the picture by lengths of the model to the right and up."""
    position, focal, forward, view_up = camera_look(camera)
    shift = right * np.cross(forward, view_up) + up * view_up
    camera.SetPosition(*(position - shift))
    camera.SetFocalPoint(*(focal - shift))


def zoom_camera(camera: Any, factor: float, anchor: Any, nearest: float, farthest: float) -> None:
    """Enlarge the picture by *factor* about *anchor*, between two distances of the camera."""
    position, focal, forward, _up = camera_look(camera)
    anchor = np.asarray(anchor, dtype=float)
    if camera.GetParallelProjection():
        scale = camera.GetParallelScale()
        target = float(np.clip(scale / factor, nearest, farthest))
        shift = (anchor - focal) - forward * float((anchor - focal) @ forward)
        shift = shift * (1.0 - target / scale)
        camera.SetParallelScale(target)
        camera.SetPosition(*(position + shift))
        camera.SetFocalPoint(*(focal + shift))
        return
    depth = float((anchor - position) @ forward)
    if depth <= 0.0:
        return
    share = float(np.clip(depth / factor, nearest, farthest)) / depth
    camera.SetPosition(*(anchor + share * (position - anchor)))
    camera.SetFocalPoint(*(anchor + share * (focal - anchor)))


@dataclass(frozen=True)
class CameraPose:
    """Where a camera stands and how it is turned."""

    focal: np.ndarray
    turn: Rotation
    distance: float
    parallel_scale: float

    @classmethod
    def of(cls, camera: Any) -> CameraPose:
        position, focal, forward, up = camera_look(camera)
        frame = np.column_stack([np.cross(forward, up), up, -forward])
        return cls(focal, Rotation.from_matrix(frame), float(np.linalg.norm(focal - position)),
                   camera.GetParallelScale())

    def toward(self, other: CameraPose, share: float) -> CameraPose:
        """The pose at a *share* of the way to another one."""
        way = Slerp([0.0, 1.0], Rotation.concatenate([self.turn, other.turn]))
        return CameraPose(
            self.focal + share * (other.focal - self.focal), way(share),
            self.distance + share * (other.distance - self.distance),
            self.parallel_scale + share * (other.parallel_scale - self.parallel_scale))

    def apply(self, camera: Any) -> None:
        _right, up, back = self.turn.as_matrix().T
        camera.SetFocalPoint(*self.focal)
        camera.SetPosition(*(self.focal + self.distance * back))
        camera.SetViewUp(*up)
        camera.SetParallelScale(self.parallel_scale)
