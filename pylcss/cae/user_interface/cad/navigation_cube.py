# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.

"""Clickable camera-orientation cube for the CAD viewer.

The cube is painted with QPainter into an image that VTK draws as a 2D
overlay in its own top layer, so it blends with the scene at the display's
own resolution. A Qt widget stacked over the native VTK window can only be
cut out with a one-bit mask in logical pixels, which leaves stepped, clipped
edges on scaled displays. Mouse events reach the cube through an event
filter on the VTK widget; a click on the cube never turns the camera.
"""

from __future__ import annotations

import numpy as np
import vtk
from PySide6 import QtCore, QtGui, QtWidgets
from vtkmodules.util.numpy_support import numpy_to_vtk

__all__ = ["NavCubeWidget"]

_ROLL_TIPS = {-90.0: "Roll the view 90° counterclockwise", 90.0: "Roll the view 90° clockwise"}
_AXIS_COLORS = {
    "X": QtGui.QColor(229, 96, 84),
    "Y": QtGui.QColor(104, 186, 108),
    "Z": QtGui.QColor(92, 154, 240),
}


class NavCubeWidget(QtCore.QObject):
    """Clickable orientation cube drawn in the corner of a VTK view.

    Mirrors the scene camera orientation; click any face, edge or corner
    to jump to that standard view, or a roll button to turn the view by 90°.
    """

    view_requested = QtCore.Signal(object, object)  # (pos_tuple, up_tuple)
    roll_requested = QtCore.Signal(float)  # (angle_in_degrees)

    SIZE = 140  # overlay size in logical pixels
    MARGIN = 8  # distance from the view's bottom-left corner
    LAYER = 2  # above the scene (0) and the condition symbols (1)

    # Unit cube vertices  (+X=Right, -Y=Front, +Z=Top, matching viewer axes)
    _V = np.array(
        [
            [-1, -1, -1],  # 0  FLB
            [1, -1, -1],  # 1  FRB
            [1, 1, -1],  # 2  BRB
            [-1, 1, -1],  # 3  BLB
            [-1, -1, 1],  # 4  FLT
            [1, -1, 1],  # 5  FRT
            [1, 1, 1],  # 6  BRT
            [-1, 1, 1],  # 7  BLT
        ],
        dtype=float,
    )

    # faces  (vertex_indices, label, cam_pos_norm, cam_up)
    _FACES = [
        ((4, 5, 6, 7), "TOP", (0, 0, 1), (0, 1, 0)),
        ((3, 2, 1, 0), "BOTTOM", (0, 0, -1), (0, 1, 0)),
        ((0, 1, 5, 4), "FRONT", (0, -1, 0), (0, 0, 1)),
        ((2, 3, 7, 6), "BACK", (0, 1, 0), (0, 0, 1)),
        ((1, 2, 6, 5), "RIGHT", (1, 0, 0), (0, 0, 1)),
        ((3, 0, 4, 7), "LEFT", (-1, 0, 0), (0, 0, 1)),
    ]
    _FACE_N = np.array(
        [
            (0, 0, 1),
            (0, 0, -1),
            (0, -1, 0),
            (0, 1, 0),
            (1, 0, 0),
            (-1, 0, 0),
        ],
        dtype=float,
    )
    # Reading direction of each face label (right, up), as seen from outside
    # in the standard view the face selects, so the label reads upright there.
    _FACE_TEXT_AXES = np.array(
        [
            ((1, 0, 0), (0, 1, 0)),  # top
            ((-1, 0, 0), (0, 1, 0)),  # bottom
            ((1, 0, 0), (0, 0, 1)),  # front
            ((-1, 0, 0), (0, 0, 1)),  # back
            ((0, 1, 0), (0, 0, 1)),  # right
            ((0, -1, 0), (0, 0, 1)),  # left
        ],
        dtype=float,
    )

    # edges  (v0, v1, cam_pos_norm, cam_up)
    _EDGES = [
        (4, 5, (0, -1, 1), (0, 0, 1)),  # FT
        (5, 6, (1, 0, 1), (0, 0, 1)),  # RT
        (6, 7, (0, 1, 1), (0, 0, 1)),  # BT
        (7, 4, (-1, 0, 1), (0, 0, 1)),  # LT
        (0, 1, (0, -1, -1), (0, 0, 1)),  # FB
        (1, 2, (1, 0, -1), (0, 0, 1)),  # RB
        (2, 3, (0, 1, -1), (0, 0, 1)),  # BB
        (3, 0, (-1, 0, -1), (0, 0, 1)),  # LB
        (4, 0, (-1, -1, 0), (0, 0, 1)),  # FL
        (5, 1, (1, -1, 0), (0, 0, 1)),  # FR
        (6, 2, (1, 1, 0), (0, 0, 1)),  # BR
        (7, 3, (-1, 1, 0), (0, 0, 1)),  # BL
    ]

    # corners  (vertex_idx, cam_pos_norm, cam_up)
    _CORNERS = [
        (0, (-1, -1, -1), (0, 0, 1)),  # FLB
        (1, (1, -1, -1), (0, 0, 1)),  # FRB
        (2, (1, 1, -1), (0, 0, 1)),  # BRB
        (3, (-1, 1, -1), (0, 0, 1)),  # BLB
        (4, (-1, -1, 1), (0, 0, 1)),  # FLT
        (5, (1, -1, 1), (0, 0, 1)),  # FRT
        (6, (1, 1, 1), (0, 0, 1)),  # BRT
        (7, (-1, 1, 1), (0, 0, 1)),  # BLT
    ]

    # Roll buttons in overlay coordinates (logical pixels).
    _ROLL_RECTS = (
        (QtCore.QRectF(6, 4, 26, 26), -90.0),
        (QtCore.QRectF(SIZE - 32, 4, 26, 26), 90.0),
    )

    def __init__(self, parent, vtk_widget, scene_renderer):
        super().__init__(parent)
        self._widget = vtk_widget
        self._render_window = vtk_widget.GetRenderWindow()
        self._rot = np.eye(3)
        self._hovered = None
        self._pressed = None
        self._light_mode = False
        self._visible = True
        self._offset = (self.MARGIN, self.MARGIN)
        self._saved_cursor = None
        self._dirty = True
        self._dpr = 0.0

        self._image = vtk.vtkImageData()
        mapper = vtk.vtkImageMapper()
        mapper.SetInputData(self._image)
        mapper.SetColorWindow(255.0)
        mapper.SetColorLevel(127.5)
        self._actor = vtk.vtkActor2D()
        self._actor.SetMapper(mapper)
        self._actor.PickableOff()
        self._renderer = vtk.vtkRenderer()
        self._renderer.SetLayer(self.LAYER)
        self._renderer.InteractiveOff()
        self._renderer.PreserveColorBufferOn()
        self._renderer.AddActor2D(self._actor)
        if self._render_window.GetNumberOfLayers() <= self.LAYER:
            self._render_window.SetNumberOfLayers(self.LAYER + 1)
        self._render_window.AddRenderer(self._renderer)
        # Refresh the image before the frame is drawn, so the cube never lags
        # the camera by a frame and no extra render is needed.
        scene_renderer.AddObserver("StartEvent", self._on_render_start)
        vtk_widget.installEventFilter(self)
        self._paint_image()

    # ── public ────────────────────────────────────────────────────────────

    def set_light_mode(self, enabled):
        if self._light_mode != bool(enabled):
            self._light_mode = bool(enabled)
            self._changed()

    def set_offset(self, x, y):
        """Place the cube *x*, *y* logical pixels from the bottom-left corner."""
        offset = (int(x), int(y))
        if offset != self._offset:
            self._offset = offset
            self._changed()

    def setVisible(self, visible):
        if self._visible != bool(visible):
            self._visible = bool(visible)
            if not self._visible:
                self._set_hover(None)
            self._changed()

    def isVisible(self):
        return self._visible

    def update_rotation(self, camera):
        """Synchronize the cube with a rigid, orthonormal camera frame."""
        position = np.asarray(camera.GetPosition(), dtype=float)
        focal = np.asarray(camera.GetFocalPoint(), dtype=float)
        forward = self._normalized(focal - position)
        if not np.any(forward):
            return

        view_up = np.asarray(camera.GetViewUp(), dtype=float)
        view_up -= forward * float(np.dot(view_up, forward))
        view_up = self._normalized(view_up)
        right = self._normalized(np.cross(forward, view_up))
        if not np.any(right):
            return
        view_up = self._normalized(np.cross(right, forward))
        rotation = np.asarray([right, view_up, -forward])
        if not np.allclose(rotation, self._rot, atol=1e-9):
            self._rot = rotation
            self._dirty = True

    def render_image(self):
        """The cube as a QImage, the way the viewer draws it (for tests and docs)."""
        image = QtGui.QImage(self.SIZE, self.SIZE, QtGui.QImage.Format_RGBA8888)
        image.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(image)
        self._paint(painter)
        painter.end()
        return image

    @staticmethod
    def _normalized(vector):
        vector = np.asarray(vector, dtype=float)
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm > 1e-12 else np.zeros(3, dtype=float)

    @classmethod
    def _view_up_for(cls, direction):
        """Return an upright, orthogonal view-up for a standard view."""
        direction = cls._normalized(direction)
        preferred = np.array((0.0, 0.0, 1.0))
        if abs(float(np.dot(direction, preferred))) > 0.95:
            preferred = np.array((0.0, 1.0, 0.0))
        view_up = preferred - direction * float(np.dot(preferred, direction))
        return tuple(float(value) for value in cls._normalized(view_up))

    # ── VTK overlay ───────────────────────────────────────────────────────

    def _changed(self):
        self._dirty = True
        request = getattr(self._widget, "request_render", None)
        if request is not None:
            request()

    def _device_ratio(self):
        try:
            return max(1.0, float(self._widget.devicePixelRatioF()))
        except Exception:
            return 1.0

    def _origin(self):
        """Top-left of the cube in widget (logical, y-down) coordinates."""
        height = self._widget.height()
        x = self._offset[0]
        top = height - self._offset[1] - self.SIZE
        return x, max(self.MARGIN, top)

    def _on_render_start(self, renderer, _event):
        self._actor.SetVisibility(self._visible)
        if not self._visible:
            return
        self.update_rotation(renderer.GetActiveCamera())
        ratio = self._device_ratio()
        if self._dirty or ratio != self._dpr:
            self._paint_image()
        x, top = self._origin()
        bottom = self._widget.height() - top - self.SIZE
        self._actor.SetPosition(round(x * ratio), round(bottom * ratio))

    def _paint_image(self):
        ratio = self._device_ratio()
        side = max(1, round(self.SIZE * ratio))
        image = QtGui.QImage(side, side, QtGui.QImage.Format_RGBA8888)
        image.fill(QtCore.Qt.transparent)
        image.setDevicePixelRatio(side / self.SIZE)
        painter = QtGui.QPainter(image)
        self._paint(painter)
        painter.end()
        pixels = np.frombuffer(image.constBits(), dtype=np.uint8, count=image.sizeInBytes())
        pixels = pixels.reshape(side, image.bytesPerLine())[:, : side * 4].reshape(side, side, 4)
        # VTK images start at the bottom row.
        data = numpy_to_vtk(np.ascontiguousarray(pixels[::-1]).reshape(-1, 4), deep=True,
                            array_type=vtk.VTK_UNSIGNED_CHAR)
        self._image.SetDimensions(side, side, 1)
        self._image.GetPointData().SetScalars(data)
        self._image.Modified()
        self._dpr = ratio
        self._dirty = False

    # ── mouse ─────────────────────────────────────────────────────────────

    def _local(self, position):
        x, top = self._origin()
        local = QtCore.QPointF(position.x() - x, position.y() - top)
        if 0 <= local.x() < self.SIZE and 0 <= local.y() < self.SIZE:
            return local
        return None

    def _hit_at(self, position):
        local = self._local(position)
        return None if local is None else self._hit_test(local.x(), local.y())

    def eventFilter(self, watched, event):
        if watched is not self._widget or not self._visible:
            return False
        kind = event.type()
        if kind == QtCore.QEvent.MouseMove:
            if event.buttons() != QtCore.Qt.NoButton:
                # A camera drag that crosses the cube keeps turning the view.
                return self._pressed is not None
            hit = self._hit_at(event.position())
            self._set_hover(hit, event.position())
            return hit is not None
        if kind in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseButtonDblClick):
            if event.button() != QtCore.Qt.LeftButton:
                return False
            hit = self._hit_at(event.position())
            if hit is None:
                return False
            self._pressed = hit
            return True
        if kind == QtCore.QEvent.MouseButtonRelease:
            if event.button() != QtCore.Qt.LeftButton or self._pressed is None:
                return False
            pressed, self._pressed = self._pressed, None
            if self._hit_at(event.position()) == pressed:
                self._activate(pressed)
            return True
        if kind == QtCore.QEvent.Leave:
            self._set_hover(None)
        return False

    def _set_hover(self, hit, position=None):
        if hit == self._hovered:
            return
        self._hovered = hit
        widget = self._widget
        if hit is not None and self._saved_cursor is None:
            self._saved_cursor = widget.cursor() if widget.testAttribute(QtCore.Qt.WA_SetCursor) else False
            widget.setCursor(QtCore.Qt.PointingHandCursor)
        elif hit is None and self._saved_cursor is not None:
            if self._saved_cursor is False:
                widget.unsetCursor()
            else:
                widget.setCursor(self._saved_cursor)
            self._saved_cursor = None
        if hit is not None and hit[0] == "roll" and position is not None:
            QtWidgets.QToolTip.showText(widget.mapToGlobal(position.toPoint()), _ROLL_TIPS[hit[1]], widget)
        else:
            QtWidgets.QToolTip.hideText()
        self._changed()

    def _activate(self, hit):
        kind, index = hit
        if kind == "roll":
            self.roll_requested.emit(index)
            return
        if kind == "face":
            direction = self._FACES[index][2]
        elif kind == "edge":
            direction = self._EDGES[index][2]
        else:
            direction = self._CORNERS[index][1]
        self.view_requested.emit(direction, self._view_up_for(direction))

    # ── geometry helpers ──────────────────────────────────────────────────

    def _scale(self):
        # Worst case: camera axis along a body diagonal, where the silhouette
        # reaches sqrt(3) unit lengths from the centre.
        return (self.SIZE / 2.0 - 10.0) / np.sqrt(3.0)

    def _project(self):
        """Project 8 vertices. Returns (8,3): cols = screen_x, screen_y, depth."""
        cx = cy = self.SIZE / 2.0
        scale = self._scale()
        v = self._V @ self._rot.T
        p = np.empty((8, 3))
        p[:, 0] = cx + v[:, 0] * scale
        p[:, 1] = cy - v[:, 1] * scale
        p[:, 2] = v[:, 2]
        return p

    def _screen_vector(self, axis):
        """Screen-space image of a world direction, one unit long."""
        v = self._rot @ np.asarray(axis, dtype=float)
        return QtCore.QPointF(v[0], -v[1])

    def _face_visibility(self):
        """Signed visibility of each face in the current camera frame."""
        return self._FACE_N @ self._rot[2]

    @classmethod
    def _adjacent_faces(cls, vertices):
        wanted = set(vertices)
        return [
            index
            for index, face in enumerate(cls._FACES)
            if wanted.issubset(set(face[0]))
        ]

    @staticmethod
    def _pt_in_poly(poly_xy, mx, my):
        """Point-in-polygon (works for convex polys with any winding)."""
        n = len(poly_xy)
        sign = None
        for i in range(n):
            ax, ay = poly_xy[i]
            bx, by = poly_xy[(i + 1) % n]
            cross = (bx - ax) * (my - ay) - (by - ay) * (mx - ax)
            if abs(cross) < 1e-9:
                continue
            s = cross > 0
            if sign is None:
                sign = s
            elif s != sign:
                return False
        return True

    @staticmethod
    def _seg_dist2(ax, ay, bx, by, px, py):
        """Squared distance from (px,py) to segment (ax,ay)-(bx,by)."""
        dx, dy = bx - ax, by - ay
        denom = dx * dx + dy * dy
        if denom < 1e-12:
            return (px - ax) ** 2 + (py - ay) ** 2
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
        return (px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2

    def _hit_test(self, mx, my):
        # Fixed screen-space roll controls take priority.
        for rectangle, angle in self._ROLL_RECTS:
            if rectangle.adjusted(-2, -2, 2, 2).contains(QtCore.QPointF(mx, my)):
                return "roll", angle

        projected = self._project()
        visibility = self._face_visibility()

        # A corner or edge is eligible when at least one adjacent face is
        # visible. This preserves silhouette targets without exposing handles
        # from the hidden side of the cube.
        candidates = []
        for index, (vertex, _direction, _up) in enumerate(self._CORNERS):
            adjacent = self._adjacent_faces((vertex,))
            if max(visibility[adjacent]) <= 1e-6:
                continue
            distance = (mx - projected[vertex, 0]) ** 2 + (
                my - projected[vertex, 1]
            ) ** 2
            if distance <= 49.0:
                candidates.append(
                    (distance, -projected[vertex, 2], "corner", index)
                )
        if candidates:
            _, _, kind, index = min(candidates)
            return kind, index

        candidates = []
        for index, (v0, v1, _direction, _up) in enumerate(self._EDGES):
            adjacent = self._adjacent_faces((v0, v1))
            if not adjacent or max(visibility[adjacent]) <= 1e-6:
                continue
            distance = self._seg_dist2(
                projected[v0, 0],
                projected[v0, 1],
                projected[v1, 0],
                projected[v1, 1],
                mx,
                my,
            )
            if distance <= 25.0:
                depth = 0.5 * (projected[v0, 2] + projected[v1, 2])
                candidates.append((distance, -depth, "edge", index))
        if candidates:
            _, _, kind, index = min(candidates)
            return kind, index

        # The most front-facing face wins on shared boundaries.
        for face_index in np.argsort(-visibility):
            if visibility[face_index] <= 1e-6:
                continue
            vertices = self._FACES[face_index][0]
            polygon = [
                (projected[vertex, 0], projected[vertex, 1])
                for vertex in vertices
            ]
            if self._pt_in_poly(polygon, mx, my):
                return "face", int(face_index)
        return None

    # ── paint ─────────────────────────────────────────────────────────────

    def _paint(self, painter):
        projected = self._project()
        visibility = self._face_visibility()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setRenderHint(QtGui.QPainter.TextAntialiasing)
        accent = QtGui.QColor(48, 145, 225)

        if self._light_mode:
            control = QtGui.QColor(246, 248, 251, 235)
            control_outline = QtGui.QColor(105, 119, 138, 150)
            control_text = QtGui.QColor(63, 76, 94)
            outline = QtGui.QColor(52, 63, 79, 230)
        else:
            control = QtGui.QColor(43, 51, 64, 225)
            control_outline = QtGui.QColor(170, 190, 217, 120)
            control_text = QtGui.QColor(205, 219, 238)
            outline = QtGui.QColor(225, 234, 247, 215)

        # Muted axis hues retain the X/Y/Z colour convention (red, green,
        # blue) without looking like saturated primary-colour plastic.
        face_colors = (
            np.array((98, 123, 154), dtype=float),  # top (+Z)
            np.array((72, 91, 116), dtype=float),  # bottom (-Z)
            np.array((91, 130, 111), dtype=float),  # front (-Y)
            np.array((68, 102, 87), dtype=float),  # back (+Y)
            np.array((151, 112, 95), dtype=float),  # right (+X)
            np.array((119, 87, 76), dtype=float),  # left (-X)
        )

        scale = self._scale()
        label_font = QtGui.QFont("Segoe UI")
        label_font.setPixelSize(11)
        label_font.setWeight(QtGui.QFont.DemiBold)
        label_font.setLetterSpacing(QtGui.QFont.PercentageSpacing, 104)
        face_depths = [
            float(np.mean(projected[list(face[0]), 2])) for face in self._FACES
        ]
        for face_index in sorted(range(6), key=lambda item: face_depths[item]):
            facing = float(visibility[face_index])
            if facing <= 1e-6:
                continue
            vertices, label, _direction, _up = self._FACES[face_index]
            polygon = QtGui.QPolygonF(
                [
                    QtCore.QPointF(projected[vertex, 0], projected[vertex, 1])
                    for vertex in vertices
                ]
            )
            if self._hovered == ("face", face_index):
                color = accent
            else:
                brightness = 0.78 + 0.22 * facing
                rgb = np.clip(face_colors[face_index] * brightness, 0, 255).astype(int)
                color = QtGui.QColor(int(rgb[0]), int(rgb[1]), int(rgb[2]))
            painter.setPen(QtGui.QPen(outline, 1.15, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap,
                                      QtCore.Qt.RoundJoin))
            painter.setBrush(color)
            painter.drawPolygon(polygon)

            # The label lies on the face, foreshortened with it, and fades
            # out as the face turns edge-on.
            opacity = min(1.0, max(0.0, (facing - 0.18) / 0.32))
            if opacity <= 0.0:
                continue
            right, up = self._FACE_TEXT_AXES[face_index]
            r = self._screen_vector(right)
            u = self._screen_vector(up)
            center = polygon.boundingRect().center()
            painter.save()
            # One local pixel maps to the projected unit vectors, so the
            # face square spans -scale..scale in both directions.
            painter.setTransform(
                QtGui.QTransform(r.x(), r.y(), -u.x(), -u.y(), center.x(), center.y()), True
            )
            painter.setOpacity(opacity)
            painter.setFont(label_font)
            painter.setPen(QtGui.QColor(255, 255, 255))
            painter.drawText(QtCore.QRectF(-scale, -scale, 2 * scale, 2 * scale),
                             QtCore.Qt.AlignCenter, label)
            painter.restore()

        # Paint every silhouette/shared edge bordering a visible face. Hidden
        # geometry stays absent, so the cube reads as a solid object.
        for edge_index, (v0, v1, _direction, _up) in enumerate(self._EDGES):
            adjacent = self._adjacent_faces((v0, v1))
            if not adjacent or max(visibility[adjacent]) <= 1e-6:
                continue
            hovered = self._hovered == ("edge", edge_index)
            painter.setPen(
                QtGui.QPen(
                    accent if hovered else outline,
                    4.0 if hovered else 1.15,
                    QtCore.Qt.SolidLine,
                    QtCore.Qt.RoundCap,
                )
            )
            painter.drawLine(
                QtCore.QPointF(projected[v0, 0], projected[v0, 1]),
                QtCore.QPointF(projected[v1, 0], projected[v1, 1]),
            )

        if self._hovered is not None and self._hovered[0] == "corner":
            vertex = self._CORNERS[self._hovered[1]][0]
            painter.setPen(QtGui.QPen(QtGui.QColor(230, 246, 255), 1.0))
            painter.setBrush(accent)
            painter.drawEllipse(
                QtCore.QPointF(projected[vertex, 0], projected[vertex, 1]), 5.5, 5.5
            )

        self._paint_triad(painter)

        # Fixed roll controls stay readable while the cube follows the camera.
        for rectangle, angle in self._ROLL_RECTS:
            hovered = self._hovered == ("roll", angle)
            painter.setPen(QtGui.QPen(accent if hovered else control_outline, 1.0))
            painter.setBrush(QtGui.QColor(42, 132, 207) if hovered else control)
            painter.drawRoundedRect(rectangle, 6, 6)
            self._paint_roll_icon(
                painter, rectangle.center(), angle < 0,
                QtGui.QColor(255, 255, 255) if hovered else control_text,
            )

    def _paint_triad(self, painter):
        """Global X/Y/Z directions, in the free bottom-left corner."""
        origin = QtCore.QPointF(17.0, self.SIZE - 18.0)
        length = 14.0
        font = QtGui.QFont("Segoe UI")
        font.setPixelSize(9)
        font.setWeight(QtGui.QFont.Bold)
        painter.setFont(font)
        axes = []
        for name, axis in (("X", (1, 0, 0)), ("Y", (0, 1, 0)), ("Z", (0, 0, 1))):
            depth = float((self._rot @ np.asarray(axis, dtype=float))[2])
            axes.append((depth, name, self._screen_vector(axis)))
        for _depth, name, direction in sorted(axes):
            color = _AXIS_COLORS[name]
            tip = origin + direction * length
            painter.setPen(QtGui.QPen(color, 1.8, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
            painter.drawLine(origin, tip)
            projected = float(np.hypot(direction.x(), direction.y()))
            if projected < 0.25:
                # An axis along the line of sight keeps its letter below the
                # origin, clear of the other two.
                text_center = origin + QtCore.QPointF(8.0, 11.0)
            else:
                text_center = origin + direction / projected * (projected * length + 6.0)
            painter.drawText(QtCore.QRectF(text_center.x() - 6, text_center.y() - 6, 12, 12),
                             QtCore.Qt.AlignCenter, name)

    @staticmethod
    def _paint_roll_icon(painter, center, counterclockwise, color):
        """A curved arrow; counterclockwise points left over the top."""
        painter.save()
        painter.translate(center)
        if not counterclockwise:
            painter.scale(-1.0, 1.0)
        radius = 6.0
        start, sweep = -35.0, 245.0
        path = QtGui.QPainterPath()
        bounds = QtCore.QRectF(-radius, -radius + 1.0, 2 * radius, 2 * radius)
        path.arcMoveTo(bounds, start)
        path.arcTo(bounds, start, sweep)
        painter.setPen(QtGui.QPen(color, 1.7, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawPath(path)
        end = path.currentPosition()
        theta = np.radians(start + sweep)
        tangent = QtCore.QPointF(-np.sin(theta), -np.cos(theta))
        normal = QtCore.QPointF(-tangent.y(), tangent.x())
        head = QtGui.QPolygonF([
            end + tangent * 3.6,
            end - tangent * 1.2 + normal * 3.2,
            end - tangent * 1.2 - normal * 3.2,
        ])
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(color)
        painter.drawPolygon(head)
        painter.restore()
