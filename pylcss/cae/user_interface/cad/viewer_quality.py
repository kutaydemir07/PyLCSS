# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Ambient occlusion, anti-aliasing and transparency of the 3D view.

Nothing here changes geometry or field values.

VTK 9.3 gives no warning when one of these settings disables another. Measured:

* A render pass set with ``vtkRenderer::SetPass`` bypasses both MSAA and ``UseFXAA``.
  With an SSAO pass both have no effect, so ``vtkSSAAPass`` does the anti-aliasing.
* ``vtkSSAAPass`` must be outside ``vtkSSAOPass``. The other order gives a nearly blank
  frame.
* Depth peeling does not work while a pass chain is installed
  (``GetLastRenderingUsedDepthPeeling()`` stays 0). So a picture has either correct
  transparency or ambient occlusion. :meth:`_refresh_render_quality` chooses by whether
  something in the scene is transparent.
* FXAA must not run on a multisampled window: software OpenGL (Mesa llvmpipe,
  as on a remote desktop or a VM) then returns a black picture. Depth peeling
  also loses a translucent face that lies on an opaque one when the window is
  multisampled, so the transparency path uses FXAA alone.
"""

from __future__ import annotations

import logging

import numpy as np
import vtk
from PySide6 import QtCore, QtGui

from pylcss.translation import tr
from pylcss.user_interface.common.theme_manager import THEMES

__all__ = ["RenderQualityMixin"]

_LOG = logging.getLogger(__name__)

# Above this number of cells, supersampling (four times the pixels) makes the view slow.
_SSAA_MAX_CELLS = 1_500_000
# Ambient occlusion samples a hemisphere of this fraction of the model
# diagonal. Too small and the effect vanishes; too large and flat faces bleed.
_SSAO_RADIUS_FRACTION = 0.025
_SSAO_BIAS_FRACTION = 0.001
# Base color for CAD geometry that does not ask for one of its own.
_CAD_COLOR = (0.40, 0.51, 0.58)


class RenderQualityMixin:
    """Lighting, anti-aliasing, ambient occlusion, materials and backgrounds."""

    # ------------------------------------------------------------------
    # setup
    # ------------------------------------------------------------------
    def _init_render_quality(self):
        """Install lighting and the pass chain. Safe to call once from __init__."""
        self._quality_enabled = True
        # Physically based shading needs working shaders. Phong shading is used until
        # _probe_gl_capability has tested them.
        self._shading_mode = "standard"
        self._ssao_pass = None
        self._ssaa_pass = None
        self._pass_chain_installed = False
        self._interacting = False
        self._env_texture = None
        # Nothing that needs a shader may be switched on before this test.
        self._gl_checked = False
        self._gl_capable = False

        self._build_light_kit()
        self._apply_viewport_background(self._light_mode)
        self._build_pass_chain()

        self._refresh_render_quality()

    def _build_light_kit(self):
        """Use three lights, not only the one of VTK at the camera, which makes curved faces look
        flat. The main light is slightly warm and the fill light cool.
        """
        try:
            kit = vtk.vtkLightKit()
            kit.SetKeyLightIntensity(0.90)
            kit.SetKeyLightWarmth(0.58)
            kit.SetFillLightWarmth(0.42)
            kit.SetHeadLightWarmth(0.50)
            kit.SetBackLightWarmth(0.52)
            kit.SetKeyToFillRatio(2.6)
            kit.SetKeyToHeadRatio(3.5)
            kit.SetKeyToBackRatio(3.0)
            kit.SetKeyLightElevation(50)
            kit.SetKeyLightAzimuth(20)
            kit.SetMaintainLuminance(True)
            kit.AddLightsToRenderer(self.renderer)
            # Supports and load arrows get the same light as the part.
            kit.AddLightsToRenderer(self.bc_renderer)
        except Exception:
            _LOG.debug("Could not install the light kit.", exc_info=True)

    def _build_pass_chain(self):
        """Create the SSAA(SSAO(steps)) chain. Installed by _refresh_render_quality."""
        try:
            steps = vtk.vtkRenderStepsPass()
            ssao = vtk.vtkSSAOPass()
            ssao.SetKernelSize(64)
            ssao.SetBlur(True)
            ssao.SetDelegatePass(steps)
            ssaa = vtk.vtkSSAAPass()
            ssaa.SetDelegatePass(ssao)
            self._ssao_pass = ssao
            self._ssaa_pass = ssaa
        except Exception:
            _LOG.debug("Ambient-occlusion passes unavailable.", exc_info=True)
            self._ssao_pass = None
            self._ssaa_pass = None

    # ------------------------------------------------------------------
    # graphics-context capability
    # ------------------------------------------------------------------
    def _probe_gl_capability(self):
        """Decide once whether this context can run the shader-based features.

        VTK 9.3 draws a gradient background through a shader quad and crashes when the shader cannot
        be compiled.  This happens in remote desktop sessions, in virtual machines without 3D
        acceleration, and with old drivers.  ``ReportCapabilities`` names the GL version on a
        working context and returns "no device context" on a broken one, so its text tells the two
        apart.

        Call it only after the first drawing; before that the report says nothing.
        """
        if self._gl_checked:
            return self._gl_capable
        try:
            render_window = self.vtkWidget.GetRenderWindow()
            if not render_window.SupportsOpenGL():
                capable = False
            else:
                report = (render_window.ReportCapabilities() or "").lower()
                capable = "opengl version string" in report
        except Exception:
            _LOG.debug("Could not query graphics capabilities.", exc_info=True)
            capable = False

        self._gl_checked = True
        self._gl_capable = capable
        if not capable:
            _LOG.warning(
                tr("No usable OpenGL found. The 3D view has a flat background and no ambient occlusion.")
            )
        return capable

    def _on_first_render(self):
        """Switch on the shader features if they work.

        This is called from the EndEvent of the window, where drawing again is not allowed, so it
        runs a little later.
        """
        if self._gl_checked:
            return
        if not self._probe_gl_capability():
            return
        QtCore.QTimer.singleShot(0, self, self._apply_deferred_quality)

    def _apply_deferred_quality(self):
        if self._viewer_closed:
            return
        try:
            self._apply_viewport_background(self._light_mode)
            self._enable_realistic_shading()
            self._refresh_render_quality()
            self._request_render()
        except Exception:
            _LOG.debug("Could not upgrade render quality.", exc_info=True)

    # ------------------------------------------------------------------
    # quality path selection
    # ------------------------------------------------------------------
    def _scene_has_translucency(self):
        """True when a visible part of the model is drawn with alpha < 1.

        The tint of supports and loads does not count: it is one layer that lies on
        the model, so it needs no sorting, and the model keeps its look with it.
        """
        try:
            actors = self.renderer.GetActors()
        except Exception:
            return False
        actors.InitTraversal()
        for _ in range(actors.GetNumberOfItems()):
            actor = actors.GetNextActor()
            if actor is None or not actor.GetVisibility() or getattr(actor, "_bc_overlay", False):
                continue
            if actor.GetProperty().GetOpacity() < 0.999:
                return True
        return False

    def _visible_cell_count(self):
        total = 0
        try:
            actors = self.renderer.GetActors()
        except Exception:
            return 0
        actors.InitTraversal()
        for _ in range(actors.GetNumberOfItems()):
            actor = actors.GetNextActor()
            if actor is None or not actor.GetVisibility():
                continue
            get_mapper = getattr(actor, "GetMapper", None)
            if not callable(get_mapper):
                continue
            mapper = get_mapper()
            if mapper is None:
                continue
            try:
                dataset = mapper.GetInput()
                if dataset is not None:
                    total += int(dataset.GetNumberOfCells())
            except Exception:
                continue
        return total

    def _refresh_render_quality(self):
        """Choose the ambient-occlusion path or the transparency path.

        VTK 9.3 cannot combine them (see the module docstring). A scene without
        transparent parts gets occlusion and supersampling. Otherwise depth peeling
        with FXAA is used, because surfaces drawn in the wrong order look worse than
        missing contact shadows.
        """
        render_window = self.vtkWidget.GetRenderWindow()
        want_ssao = (
            self._quality_enabled
            and self._gl_capable
            and not self._interacting
            and self._ssaa_pass is not None
            and not self._scene_has_translucency()
        )

        if want_ssao:
            self._update_scene_scale()
            cells = self._visible_cell_count()
            # No supersampling for large meshes; ambient occlusion stays, because it shows the shape.
            head = self._ssaa_pass if cells <= _SSAA_MAX_CELLS else self._ssao_pass
            try:
                self.renderer.SetUseDepthPeeling(False)
                # The pass chain smooths the model; MSAA is for the overlay layer.
                self.bc_renderer.UseFXAAOff()
                render_window.SetMultiSamples(8)
                self.renderer.SetPass(head)
                self._pass_chain_installed = True
            except Exception:
                _LOG.debug("Could not install the quality pass chain.", exc_info=True)
                self._install_transparency_path(render_window)
        else:
            self._install_transparency_path(render_window)

    def _install_transparency_path(self, render_window):
        """FXAA + depth peeling, with no custom pass installed."""
        try:
            self.renderer.SetPass(None)
            self._pass_chain_installed = False
        except Exception:
            _LOG.debug("Could not clear the render pass.", exc_info=True)
        try:
            render_window.SetAlphaBitPlanes(1)
            render_window.SetMultiSamples(0)
            # The overlay is the last layer: its filter smooths the whole picture once.
            self.bc_renderer.UseFXAAOn()
            self.renderer.SetUseDepthPeeling(True)
            self.renderer.SetMaximumNumberOfPeels(8)
            self.renderer.SetOcclusionRatio(0.0)
        except Exception:
            _LOG.debug("Could not configure the transparency path.", exc_info=True)

    def _on_interaction_start(self, *_args):
        """Lower the quality while the camera moves."""
        if not self._interacting:
            self._interacting = True
            self._refresh_render_quality()

    def _on_interaction_end(self, *_args):
        """Restore the quality when the camera stops."""
        if self._interacting:
            self._interacting = False
            self._refresh_render_quality()
            try:
                self._request_render()
            except Exception:
                _LOG.debug("A display update failed.", exc_info=True)

    def _update_scene_scale(self):
        """Re-scale ambient occlusion to the model.

        ``vtkSSAOPass`` takes its radius in world units, so a value tuned on a
        500 mm bracket does nothing on a 5 mm one and swamps a 5 m assembly.
        """
        try:
            bounds = self.renderer.ComputeVisiblePropBounds()
        except Exception:
            return
        if not bounds or len(bounds) != 6 or bounds[0] > bounds[1]:
            return
        diagonal = float(
            np.linalg.norm(
                [
                    bounds[1] - bounds[0],
                    bounds[3] - bounds[2],
                    bounds[5] - bounds[4],
                ]
            )
        )
        if not np.isfinite(diagonal) or diagonal <= 0.0:
            return
        if self._ssao_pass is not None:
            try:
                self._ssao_pass.SetRadius(_SSAO_RADIUS_FRACTION * diagonal)
                self._ssao_pass.SetBias(_SSAO_BIAS_FRACTION * diagonal)
            except Exception:
                _LOG.debug("Could not rescale ambient occlusion.", exc_info=True)

    # ------------------------------------------------------------------
    # background
    # ------------------------------------------------------------------
    def _apply_viewport_background(self, light):
        """The canvas color of the theme, the same as around the view tools."""
        color = QtGui.QColor(THEMES["light" if light else "dark"]["canvas"])
        try:
            self.renderer.GradientBackgroundOff()
            self.renderer.SetBackground(color.redF(), color.greenF(), color.blueF())
        except Exception:
            _LOG.debug("Could not set the background color.", exc_info=True)

    # ------------------------------------------------------------------
    # materials
    # ------------------------------------------------------------------
    def _environment_texture(self):
        """Create the picture of the surroundings that metal reflects.

        Physically based metal reflects its surroundings and is nearly black without them. A simple
        picture of sky, horizon and ground is enough.
        """
        if self._env_texture is not None:
            return self._env_texture
        try:
            width, height = 128, 64
            sky = np.array([0.42, 0.52, 0.68])
            horizon = np.array([0.86, 0.88, 0.92])
            ground = np.array([0.24, 0.23, 0.21])
            t = np.linspace(0.0, 1.0, height)[:, None]
            upper = sky + (horizon - sky) * np.clip(t / 0.5, 0, 1)
            lower = horizon + (ground - horizon) * np.clip((t - 0.5) / 0.5, 0, 1)
            ramp = np.where(t < 0.5, upper, lower)
            rgb = np.repeat(ramp[:, None, :], width, axis=1)
            # A bright spot gives curved metal a highlight.
            yy, xx = np.mgrid[0:height, 0:width]
            glow = np.exp(-(((xx - width * 0.3) / 14.0) ** 2
                            + ((yy - height * 0.28) / 9.0) ** 2))
            rgb = np.clip(rgb + glow[..., None] * 0.55, 0.0, 1.0)

            image = vtk.vtkImageData()
            image.SetDimensions(width, height, 1)
            image.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 3)
            flat = (rgb[::-1] * 255.0).astype(np.uint8).reshape(-1, 3)
            scalars = image.GetPointData().GetScalars()
            for i, (r, g, b) in enumerate(flat):
                scalars.SetTuple3(i, int(r), int(g), int(b))

            texture = vtk.vtkTexture()
            texture.SetInputData(image)
            texture.MipmapOn()
            texture.InterpolateOn()
            try:
                texture.UseSRGBColorSpaceOn()
            except Exception:
                _LOG.debug("sRGB environment sampling unavailable.", exc_info=True)
            self._env_texture = texture
        except Exception:
            _LOG.debug("Could not build the environment texture.", exc_info=True)
            self._env_texture = None
        return self._env_texture

    def _enable_realistic_shading(self):
        """Draw CAD parts as metal with physically based shading. It is switched on once
        :meth:`_probe_gl_capability` has found working shaders; otherwise :meth:`apply_cad_material`
        keeps Phong shading. Parts that are already shown are changed too.
        """
        if self._shading_mode == "realistic" or not self._gl_capable:
            return
        texture = self._environment_texture()
        if texture is None:
            # Without surroundings metal would be nearly black, so keep Phong shading.
            return
        try:
            self.renderer.UseImageBasedLightingOn()
            self.renderer.SetEnvironmentTexture(texture)
        except Exception:
            _LOG.debug("Image-based lighting unavailable.", exc_info=True)
            return

        self._shading_mode = "realistic"
        for actor in [self.current_actor, *getattr(self, "actors", [])]:
            if actor is None or getattr(actor, "_bc_overlay", False):
                continue
            if getattr(actor, "_pylcss_material", None) == "cad":
                self.apply_cad_material(
                    actor, color=getattr(actor, "_pylcss_material_color", _CAD_COLOR)
                )
        try:
            self._request_render()
        except Exception:
            _LOG.debug("A display update failed.", exc_info=True)

    def apply_cad_material(self, actor, color=_CAD_COLOR):
        """Draw an actor as metal: physically based if the shaders work, otherwise with Phong shading.
        """
        if actor is None:
            return
        try:
            prop = actor.GetProperty()
        except Exception:
            return
        actor._pylcss_material = "cad"
        # Remember a color of its own for the change of the shading.
        actor._pylcss_material_color = tuple(color)
        try:
            if self._shading_mode == "realistic":
                prop.SetInterpolationToPBR()
                prop.SetColor(*color)
                prop.SetMetallic(0.32)
                prop.SetRoughness(0.38)
                # An actor restyled from the fallback still carries Phong
                # coefficients; reset them to VTK's defaults so it matches an
                # actor created once PBR is already active.
                prop.SetAmbient(0.0)
                prop.SetDiffuse(1.0)
                prop.SetSpecular(0.0)
                try:
                    prop.SetCoatStrength(0.0)
                    prop.SetEdgeTint(0.92, 0.93, 0.95)
                except Exception:
                    _LOG.debug("Extended PBR settings unavailable.", exc_info=True)
            else:
                prop.SetInterpolationToPhong()
                prop.SetColor(*color)
                prop.SetAmbient(0.18)
                prop.SetDiffuse(0.72)
                prop.SetSpecular(0.32)
                prop.SetSpecularPower(48)
        except Exception:
            _LOG.debug("Could not apply the CAD material.", exc_info=True)

    def apply_result_material(self, actor):
        """Draw an actor with a result field. Highlights and reflections would change the colors,
        which must match the legend, so they are weak here and physically based shading is not used.
        """
        if actor is None:
            return
        try:
            prop = actor.GetProperty()
            actor._pylcss_material = "result"
            prop.SetInterpolationToGouraud()
            prop.SetAmbient(0.28)
            prop.SetDiffuse(0.70)
            prop.SetSpecular(0.10)
            prop.SetSpecularPower(20)
        except Exception:
            _LOG.debug("Could not apply the result material.", exc_info=True)

    # ------------------------------------------------------------------
    # render hook
    # ------------------------------------------------------------------
    def render_simulation(self, data):
        """Draw the result, then adjust the quality to it. This class comes before
        ``SimulationRenderingMixin`` in the MRO, so the call reaches the method there.
        """
        super().render_simulation(data)
        try:
            self._apply_result_materials()
            self._update_scene_scale()
            self._refresh_render_quality()
        except Exception:
            _LOG.debug("Could not refresh render quality.", exc_info=True)

    def _apply_result_materials(self):
        """Weaken the highlights on actors with a result field, so that the colors match the legend.
        Actors without
        scalar coloring keep whatever material their renderer chose.
        """
        for actor in [self.current_actor, *getattr(self, "actors", [])]:
            if actor is None or getattr(actor, "_bc_overlay", False):
                continue
            if getattr(actor, "_pylcss_material", None) is not None:
                continue
            get_mapper = getattr(actor, "GetMapper", None)
            if not callable(get_mapper):
                continue
            mapper = get_mapper()
            if mapper is None:
                continue
            try:
                if not mapper.GetScalarVisibility():
                    continue
                if mapper.GetInput() is None:
                    continue
                if mapper.GetInput().GetPointData().GetScalars() is None:
                    continue
            except Exception:
                continue
            self.apply_result_material(actor)
