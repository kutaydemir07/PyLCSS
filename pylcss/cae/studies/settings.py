# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Declared settings for one item of a study (material, mesh, load, solver...).

A :class:`SettingsBlock` stores named values with declared defaults, choice
lists and editor types. The study runner hands it the inputs it needs (the
design domain, the material payload, the resolved supports and loads), so the
solver code reads settings and inputs from one object. No Qt is involved.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, Iterable

logger = logging.getLogger(__name__)


class StudyError(ValueError):
    """A study cannot run as defined; the message tells the user what to fix."""


@dataclass(frozen=True)
class PropertySpec:
    """Declared default and editor metadata of one setting."""

    name: str
    default: Any
    widget_type: str = ""
    items: tuple[str, ...] = ()
    attrs: dict[str, Any] = field(default_factory=dict)


# Documentation fields never change a computed result.
NON_EXECUTION_PROPERTIES = frozenset(
    {
        "visualization",
        "deformation_scale",
        "disp_scale",
        "advanced_settings_visible",
        "advanced_overrides",
        "cad_export_filename",
        "cad_export_format",
        "description",
        "notes",
    }
)


class SettingsBlock:
    """Named, typed settings with error state and injected solver inputs."""

    KIND = "settings"
    TITLE = "Settings"

    def __init__(self, name: str = "", values: dict[str, Any] | None = None) -> None:
        self._specs: dict[str, PropertySpec] = {}
        self._values: dict[str, Any] = {}
        self._name = str(name or self.TITLE)
        self._error_message: str | None = None
        self._pending_message: str | None = None
        # Inputs resolved by the study runner, e.g. ``design_domain``.
        self.inputs: dict[str, Any] = {}
        self._last_result: Any = None
        self._project_dir: str | None = None
        self.create_property("description", "", widget_type="text")
        self.create_property("notes", "", widget_type="text")
        self.declare()
        if values:
            self.update(values)

    # -- declaration ---------------------------------------------------
    def declare(self) -> None:
        """Subclasses declare their settings here with create_property."""

    def create_property(
        self,
        name: str,
        value: Any,
        widget_type: str | None = None,
        items: Iterable[str] | None = None,
        **attrs: Any,
    ) -> None:
        """Declare a setting with its default and editor metadata."""
        spec = PropertySpec(
            name=str(name),
            default=copy.deepcopy(value),
            widget_type=str(widget_type or ""),
            items=tuple(str(item) for item in (items or ())),
            attrs=dict(attrs),
        )
        self._specs[spec.name] = spec
        self._values[spec.name] = copy.deepcopy(value)

    # -- values --------------------------------------------------------
    def has_property(self, name: str) -> bool:
        return name in self._specs

    def get_property(self, name: str) -> Any:
        return self._values.get(name)

    def set_property(self, name: str, value: Any, push_undo: bool = True) -> None:
        if name not in self._specs:
            raise KeyError(f"{self.TITLE} has no setting {name!r}.")
        self._values[name] = value

    def update(self, values: dict[str, Any]) -> list[str]:
        """Set known values in declaration order; return unknown names."""
        unknown = []
        for name, value in values.items():
            if name in self._specs:
                self.set_property(name, value)
            else:
                unknown.append(str(name))
        if unknown:
            logger.debug("%s ignored unknown settings: %s", self.TITLE, unknown)
        return unknown

    def values(self) -> dict[str, Any]:
        return dict(self._values)

    def properties(self) -> dict[str, Any]:
        """Return ``{"name": ..., "custom": {...}}`` for generic editors."""
        return {"name": self._name, "custom": dict(self._values)}

    def specs(self) -> dict[str, PropertySpec]:
        return dict(self._specs)

    def spec(self, name: str) -> PropertySpec | None:
        return self._specs.get(name)

    def is_execution_property(self, name: str) -> bool:
        return name not in NON_EXECUTION_PROPERTIES

    def execution_properties(self) -> dict[str, Any]:
        return {
            name: value
            for name, value in self._values.items()
            if self.is_execution_property(name)
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize the values that differ from their declared defaults."""
        changed = {
            name: value
            for name, value in self._values.items()
            if value != self._specs[name].default
        }
        return {"name": self._name, "settings": changed}

    def copy(self) -> "SettingsBlock":
        clone = type(self)(self._name, self.values())
        return clone

    # -- identity ------------------------------------------------------
    def name(self) -> str:
        return self._name

    def set_name(self, name: str) -> None:
        self._name = str(name)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._name!r})"

    # -- state ---------------------------------------------------------
    def set_error(self, message: object) -> None:
        self._pending_message = None
        self._error_message = str(message)

    def clear_error(self) -> None:
        self._error_message = None

    def get_error(self) -> str | None:
        return self._error_message

    def has_error(self) -> bool:
        return self._error_message is not None

    def set_pending(self, message: object) -> None:
        self._error_message = None
        self._pending_message = str(message)

    def clear_pending(self) -> None:
        self._pending_message = None

    def get_pending(self) -> str | None:
        return self._pending_message

    def has_pending(self) -> bool:
        return bool(self._pending_message)

    def raise_if_error(self) -> None:
        if self._error_message:
            raise StudyError(self._error_message)

    # -- inputs injected by the runner -----------------------------------
    def get_input_value(self, name: str, prop_name: str | None = None) -> Any:
        value = self.inputs.get(name)
        if value is None and prop_name:
            return self.get_property(prop_name)
        return value

    def get_input_list(self, name: str) -> list[Any]:
        value = self.inputs.get(name)
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            return [item for item in value if item is not None]
        return [value]

    get_cached_input_value = get_input_value
    get_cached_input_list = get_input_list


def require_number(
    value: Any,
    label: str,
    *,
    minimum: float | None = None,
    positive: bool = False,
) -> float:
    """Return a finite float or raise a :class:`StudyError` naming the field."""
    import math

    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise StudyError(f"{label} must be numeric.") from exc
    if not math.isfinite(number):
        raise StudyError(f"{label} must be finite.")
    if positive and number <= 0.0:
        raise StudyError(f"{label} must be greater than zero.")
    if minimum is not None and number < minimum:
        raise StudyError(f"{label} must be at least {minimum:g}.")
    return number
