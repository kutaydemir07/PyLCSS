# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The frame around every workspace: rail, top bar, step list and settings panel."""

from .command_palette import Command, CommandPalette, menu_commands, panel_commands
from .frame import WorkspaceFrame
from .icons import refresh_icons, set_icon, shell_icon
from .project_chip import ProjectChip
from .rail import Rail
from .step_list import StepList
from .top_bar import TopBar

__all__ = [
    "Command",
    "CommandPalette",
    "ProjectChip",
    "Rail",
    "StepList",
    "TopBar",
    "WorkspaceFrame",
    "menu_commands",
    "panel_commands",
    "refresh_icons",
    "set_icon",
    "shell_icon",
]
