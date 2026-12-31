# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""The bodies and the designs of a generative study in the middle of the window."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pylcss.cae.design_studio.topology_optimization.geometry.cad_tessellation import display_mesh_of
from pylcss.cae.studies.generative_design.bodies import design_part
from pylcss.cae.studies.generative_design.comparison import MEETS, compare, judge
from pylcss.cae.studies.geometry import is_cad_shape
from pylcss.cae.studies.model import Part
from pylcss.cae.studies.study_items import DESIGN_SPACE, OBSTACLE, PRESERVED
from pylcss.cae.user_interface.cad.viewer_scene import OBSTACLE_COLOR, REGION_COLOR, SPACE_COLOR
from pylcss.cae.user_interface.generative.designs import (
    ShownDesign, design_of_state, designs_of_result, follow_state,
)
from pylcss.cae.user_interface.generative.values import design_name
from pylcss.translation import tr, tr_n

_BODY_LOOKS = {DESIGN_SPACE: (SPACE_COLOR, 0.28), PRESERVED: (REGION_COLOR, 1.0), OBSTACLE: (OBSTACLE_COLOR, 0.4)}


class GenerativeMixin:
    """Shows the roles of the bodies, and the designs as cards or one of them in the 3D view."""

    # All designs; created with the first result
    explorer = None
    # One design is shown in the 3D view, and not all of them
    design_in_view = False
    # Whether a design is shown with the obstacles around it
    obstacles_shown = False
    # The designs of a run, by name
    _running_designs: dict[str, ShownDesign] | None = None

    @property
    def _is_generative(self) -> bool:
        return self.study is not None and self.study.kind == "generative"

    # -- bodies -----------------------------------------------------------------------------------
    def _has_body_roles(self) -> bool:
        return self._is_generative and len(self.study.parts) > 1

    def _pickable_parts(self, parts: list[Part]) -> list[Part]:
        """The bodies that a support or load can be on: the preserved ones, or the design space without them.

        The design space around the preserved bodies would hide their faces.
        """
        preserved = [part for part in parts if part.role == PRESERVED]
        return preserved or [part for part in parts if part.role == DESIGN_SPACE] or parts

    def _show_body_roles(self, drawn: list[Part]) -> None:
        """Color the *drawn* bodies by their role and add the others, which cannot be picked."""
        roles = {part.role for part in drawn}
        if len(roles) == 1:
            role = roles.pop()
            self.viewer.tint_model(None if role == DESIGN_SPACE else _BODY_LOOKS[role][0])
        companions = []
        for part in self._visible_geometry_parts():
            shape = self._cached_shape(part)
            if part not in drawn and is_cad_shape(shape):
                mesh = display_mesh_of(shape)
                companions.append((mesh["vertices"], mesh["faces"], *_BODY_LOOKS[part.role]))
        self.viewer.render_companions(companions)

    def _show_design_space(self, then: Callable[[], None]) -> None:
        """Show the design space without the other bodies, which would be in front of its faces."""
        part = design_part(self.study)

        def show() -> None:
            self._render_object(self._cached_shape(part), part_name=part.name)
            self.viewer.render_companions([])
            then()

        self.build_geometry(then=show, parts=[part])

    def _show_all_bodies(self) -> None:
        if self._has_body_roles():
            self._render_geometry_parts(self._visible_geometry_parts())

    def show_obstacles(self, shown: bool) -> None:
        """Draw the obstacles beside the design in the 3D view."""
        self.obstacles_shown = shown
        self._draw_obstacles()

    def _draw_obstacles(self) -> None:
        obstacles = [part for part in self.study.parts if part.role == OBSTACLE] if self.obstacles_shown else []
        if any(self._cached_shape(part) is None for part in obstacles):
            self.build_geometry(then=self._draw_obstacles, parts=obstacles)
            return
        companions = []
        for part in obstacles:
            mesh = display_mesh_of(self._cached_shape(part))
            companions.append((mesh["vertices"], mesh["faces"], *_BODY_LOOKS[OBSTACLE]))
        self.viewer.render_companions(companions)

    # -- designs ------------------------------------------------------------------------------------
    def _show_center(self) -> None:
        """Show the designs on the Results step of a generative study, else the 3D view."""
        shows_designs = (self._is_generative and self.shows_page("results") and not self.design_in_view
                         and (self.result is not None or self._running_designs is not None))
        self.center_stack.setCurrentWidget(self._design_explorer() if shows_designs else self.view_splitter)
        if self._is_generative and self.shows_page("results"):
            self.results.setVisible(self.result is not None and self.design_in_view)

    def _design_explorer(self):
        if self.explorer is None:
            from pylcss.cae.user_interface.generative.explorer import DesignExplorer

            self.explorer = DesignExplorer()
            self.explorer.current_changed.connect(self._choose_design)
            self.explorer.opened.connect(self.open_design)
            self.explorer.favorite_changed.connect(self._favorite_changed)
            self.center_stack.addWidget(self.explorer)
        return self.explorer

    def _show_designs(self) -> None:
        """Fill the explorer and the page beside it from the result or from the running study."""
        if self.result is None and self._running_designs is None:
            self._show_center()
            self.show_all_parts()
            return
        explorer = self._design_explorer()
        if self.result is None:
            designs = list(self._running_designs.values())
        else:
            designs = designs_of_result(self.result)
        # The same designs keep their pictures and the filter.
        if [(design.name, id(design.output)) for design in designs] != [
                (design.name, id(design.output)) for design in explorer.model.designs]:
            explorer.show_designs(designs, self.active_case)
        elif self.active_case:
            explorer.select(self.active_case)
        self._show_center()
        self._results_header.show_design(explorer.current)
        if self.design_in_view and self.result is not None:
            self.show_case(self.active_case)

    def _choose_design(self, design: ShownDesign | None) -> None:
        if self.result is not None and design is not None and design.name in self.result.results:
            self.active_case = self._session.last_case = design.name
        if self.shows_page("results") and self._results_header is not None:
            self._results_header.show_design(design)

    def _favorite_changed(self, design: ShownDesign) -> None:
        if self._results_header is not None and design is self.explorer.current:
            self._results_header.panel.show_favorite(design)
        self._set_modified()

    def open_design(self, design: ShownDesign) -> None:
        """Show a design in the 3D view with its result fields."""
        if design is None or design.output is None:
            return
        if not self.topology_jobs.building_cad_for(design.output):
            self.topology_jobs.cancel_background()
        self.explorer.select(design.name)
        self._choose_design(design)
        self.design_in_view = True
        self._show_center()
        if self.result is not None:
            self.show_case(design.name)
        else:
            self._render_object(design.output)
        self._results_header.show_design(design)

    def switch_design_view(self) -> None:
        """Change between all designs and the current one in the 3D view."""
        if self.design_in_view:
            self.topology_jobs.cancel_background()
            self.design_in_view = False
            self._show_center()
            self._results_header.show_design(self.explorer.current)
        else:
            self.open_design(self.explorer.current)

    def _design_verified(self, output: dict[str, Any]) -> None:
        """Compare the designs again after the FEA of a CAD body."""
        judge(output["design"], output)
        compare(self.result.results)
        if self.explorer is not None:
            self.explorer.refresh_verification()
            if self.shows_page("results") and self._results_header is not None:
                self._results_header.show_design(self.explorer.current)
        self._set_modified()

    def _designs_note(self) -> tuple[str, bool]:
        """What the Results step says besides the best design, and whether to look at it."""
        missing = self.result.primary.get("missing_designs") or ()
        if any(row["state"] == "Failed" for row in missing):
            return tr("Some designs failed"), True
        if missing:
            return tr("Stopped early"), True
        if not any(output["design"]["state"] == MEETS for output in self.result.results.values()):
            return tr("No design meets the requirements"), True
        return "", False

    # -- run ------------------------------------------------------------------------------------------
    def _follow_designs(self, info: dict[str, Any], done: int, total: int) -> None:
        """Show how far the designs of the run are."""
        state = info["changed"]
        self._set_progress(tr("{done} of {total} designs calculated", done=done, total=total), done, total)
        if self._running_designs is None or len(self._running_designs) != total:
            self._running_designs = {one.name: design_of_state(one, info["bounds"]) for one in info["designs"]}
            self.design_in_view = False
        design = self._running_designs[state.name]
        follow_state(design, state)
        self._follow_run(info)
        if self.explorer is not None:
            self.explorer.update_design(design)
            if design is self.explorer.current and self.shows_page("results") and self._results_header is not None:
                self._results_header.show_design(design)

    def _designs_message(self, elapsed_s: float) -> str:
        """What a finished run found, for the status bar and the event log."""
        rows = [output["design"] for output in self.result.results.values()]
        good = sum(row["state"] == MEETS for row in rows)
        finished = sum(not row["stopped"] for row in rows)
        text = tr_n("{count} design calculated in {elapsed_s:.0f} s, {good} meets the requirements.",
                    "{count} designs calculated in {elapsed_s:.0f} s, {good} meet the requirements.",
                    finished, elapsed_s=elapsed_s, good=good)
        missing = self.result.primary.get("missing_designs") or ()
        failed = [design_name(row["name"]) for row in missing if row["state"] == "Failed"]
        if failed:
            text += " " + tr("Failed: {names}.", names=", ".join(failed))
        if finished < len(rows) or len(missing) > len(failed):
            text += " " + tr("The run was stopped before the others were finished.")
        return text


__all__ = ["GenerativeMixin"]
