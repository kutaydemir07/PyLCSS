"""Size, position, text and color of the symbols for supports and loads. Nothing here needs VTK, so
it can be tested without OpenGL.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import numpy as np

from pylcss.translation import tr


BC_PALETTE = {
    "selection": (0.72, 0.76, 0.84),
    "support": (0.00, 0.84, 1.00),
    "prescribed": (1.00, 0.55, 0.00),
    "force": (1.00, 0.78, 0.20),
    "pressure": (1.00, 0.24, 0.73),
    "gravity": (0.72, 0.46, 1.00),
    "body_force": (0.72, 0.46, 1.00),
    "moment": (0.55, 0.88, 0.25),
    "rotation": (0.96, 0.62, 0.04),
    "heat": (1.00, 0.36, 0.12),
    "velocity": (0.00, 0.90, 1.00),
    "impact": (1.00, 0.46, 0.12),
    "joint": (1.00, 0.62, 0.11),
    "inlet": (0.25, 0.62, 1.00),
    "outlet": (1.00, 0.50, 0.25),
    "opening": (0.35, 0.80, 0.55),
    "wall": (0.72, 0.76, 0.84),
    "symmetry": (0.72, 0.46, 1.00),
    "keep_material": (0.41, 0.94, 0.68),
    "keep_void": (1.00, 0.32, 0.32),
}


def bounds_diagonal(bounds: Sequence[float] | None, fallback: float = 1.0) -> float:
    """Return a finite positive diagonal for a VTK-style six-value bounds tuple."""
    try:
        values = np.asarray(bounds, dtype=float).reshape(-1)
        if values.size != 6 or not np.all(np.isfinite(values)):
            raise ValueError
        diagonal = float(
            np.linalg.norm(
                [
                    values[1] - values[0],
                    values[3] - values[2],
                    values[5] - values[4],
                ]
            )
        )
        if diagonal <= 1e-12:
            raise ValueError
        return diagonal
    except (TypeError, ValueError):
        return max(float(fallback), 1e-6)


def dof_caption(fixed_dofs: Iterable[int] | None) -> str:
    """Return the text for the fixed translations."""
    names = ("UX", "UY", "UZ")
    indices = sorted(
        {
            int(index)
            for index in (fixed_dofs or ())
            if isinstance(index, (int, np.integer)) and 0 <= int(index) < 3
        }
    )
    return " ".join(names[index] for index in indices) or tr("FREE")


def format_number(value: float) -> str:
    """Three significant digits, and whole numbers from a thousand up to a million."""
    value = float(value)
    return f"{value:.0f}" if 1000.0 <= abs(value) < 1e6 else f"{value:.3g}"


def _scaled(value: float, units: Sequence[tuple[float, str]]) -> str:
    """The value in the largest unit that keeps it at one or more."""
    value = float(f"{abs(float(value)):.3g}")
    scale, unit = next((item for item in units if value >= item[0]), units[-1])
    return f"{value / scale:.3g} {unit}"


def format_force(newton: float) -> str:
    """A force with the unit that keeps the number short: 9.8 mN, 850 N, 12.3 kN."""
    return _scaled(newton, ((1e6, "MN"), (1e3, "kN"), (1.0, "N"), (1e-3, "mN"))) if newton else "0 N"


def format_moment(newton_millimetre: float) -> str:
    """A moment given in N·mm, with the unit that keeps the number short."""
    return _scaled(newton_millimetre, ((1e6, "kN·m"), (1e3, "N·m"), (1.0, "N·mm")))


def merge_magnitude_range(minimum: str, maximum: str) -> str:
    """Join two values; a common unit is written once."""
    low, high = str(minimum).strip(), str(maximum).strip()
    if not low or not high:
        return low or high
    low_parts, high_parts = low.rsplit(" ", 1), high.rsplit(" ", 1)
    if len(low_parts) == 2 and len(high_parts) == 2 and low_parts[1] == high_parts[1]:
        return tr("{low} to {high} {unit}", low=low_parts[0], high=high_parts[0], unit=high_parts[1])
    return f"{low}–{high}"


def value_range(low: float, high: float, write: Callable[[float], str]) -> str:
    """One value, or two as "-500 N to 1.25 kN". *write* gives a positive value with or without its unit."""
    def signed(value: float) -> str:
        return ("-" if value < 0.0 else "") + write(abs(value))

    if low == high:
        return signed(low)
    texts = [signed(value) if value else "0" for value in (low, high)]
    (first, *first_unit), (second, *second_unit) = (text.split(" ", 1) for text in texts)
    if first_unit and first_unit == second_unit:
        return tr("{low} to {high} {unit}", low=first, high=second, unit=second_unit[0])
    return tr("{low} to {high}", low=texts[0], high=texts[1])


def direction_from_label(label: str | None) -> np.ndarray:
    """Return the vector of a direction such as "-Z"."""
    mapping = {
        "+X": (1.0, 0.0, 0.0),
        "-X": (-1.0, 0.0, 0.0),
        "+Y": (0.0, 1.0, 0.0),
        "-Y": (0.0, -1.0, 0.0),
        "+Z": (0.0, 0.0, 1.0),
        "-Z": (0.0, 0.0, -1.0),
    }
    return np.asarray(mapping.get(str(label or "").strip().upper(), (0.0, -1.0, 0.0)))


def pole_surface(
    center: Sequence[float],
    axis: Sequence[float],
    radius: float,
    half_length: float,
    segments: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Points and quads of an open cylinder: the rigid pole drawn in the viewer."""
    axis_vector = np.asarray(axis, dtype=float).reshape(3)
    axis_vector = axis_vector / float(np.linalg.norm(axis_vector))
    seed = np.array([1.0, 0.0, 0.0]) if abs(axis_vector[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    first = np.cross(axis_vector, seed)
    first /= float(np.linalg.norm(first))
    second = np.cross(axis_vector, first)
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    ring = float(radius) * (np.cos(angles)[:, None] * first + np.sin(angles)[:, None] * second)
    middle = np.asarray(center, dtype=float).reshape(3)
    points = np.vstack([middle - axis_vector * half_length + ring, middle + axis_vector * half_length + ring])
    index = np.arange(segments)
    following = (index + 1) % segments
    quads = np.column_stack([index, following, following + segments, index + segments])
    return points, quads
