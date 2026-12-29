# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""When a setting is shown."""

from __future__ import annotations

from typing import Callable

from pylcss.cae.studies.settings import SettingsBlock

Rule = Callable[[SettingsBlock], bool]

def one_of(name: str, *values: str) -> Rule:
    return lambda block: block.get_property(name) in values


def none_of(name: str, *values: str) -> Rule:
    return lambda block: block.get_property(name) not in values


def is_on(name: str) -> Rule:
    return lambda block: bool(block.get_property(name))


def both(first: Rule, second: Rule) -> Rule:
    return lambda block: first(block) and second(block)
