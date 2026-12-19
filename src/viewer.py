"""Explore a rock volume with Matplotlib's interactive controls."""

from collections.abc import Callable
from functools import partial
from time import perf_counter
from typing import get_args

import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider
import numpy as np
from numpy.typing import NDArray

if __package__:
    from .renderer import Camera, Material, RenderMethod, RenderResult, render_view
else:
    from renderer import Camera, Material, RenderMethod, RenderResult, render_view


def show_viewer(
    volume: NDArray[np.uint8],
    *,
    camera: Camera,
    method: RenderMethod,
    material: Material,
    draw_view: Callable[..., RenderResult] | None = None,
    backend: str = "CPU",
) -> None:
    """Open an orbit viewer with method, material, and opacity controls."""
    if draw_view is None:
        draw_view = partial(render_view, volume)
    initial = draw_view(camera=camera, method=method, material=material)
    figure = plt.figure(figsize=(8, 5))
    grid = figure.add_gridspec(
        1, 2, width_ratios=(2.4, 1), left=0.10, right=0.92,
        bottom=0.12, top=0.90, wspace=0.44,
    )
    axes = figure.add_subplot(grid[0, 0])
    controls = grid[0, 1].subgridspec(
        7, 1, height_ratios=(3, 2, 1, 1, 1, 1, 1), hspace=0.65,
    )
    axes.set_title("Bentheimer sandstone")
    image = axes.imshow(initial.image, interpolation="nearest")
    axes.set_xlabel("Image column (px)")
    axes.set_ylabel("Image row (px)")

    yaw = Slider(
        figure.add_subplot(controls[2]),
        "Orbit", -180, 180, valinit=camera.yaw, valfmt="%0.0f°", dragging=False,
    )
    pitch = Slider(
        figure.add_subplot(controls[3]),
        "Tilt", -89, 89, valinit=camera.pitch, valfmt="%0.0f°", dragging=False,
    )
    zoom = Slider(
        figure.add_subplot(controls[4]),
        "Zoom", 0.5, 3, valinit=camera.zoom, valfmt="%0.1f×", dragging=False,
    )
    opacity = Slider(
        figure.add_subplot(controls[5]),
        "Opacity", 0, 1, valinit=0.1, valfmt="%0.2f", dragging=False,
    )
    methods = get_args(RenderMethod)
    materials = get_args(Material)
    method_labels = {
        "fixed_step": "Fixed step", "skipping": "Empty-space skipping",
        "adaptive": "Adaptive", "hierarchical": "Hierarchical",
    }
    method_axes = figure.add_subplot(controls[0])
    method_axes.set_title("Method", loc="left")
    method_axes.set_frame_on(False)
    method_buttons = RadioButtons(
        method_axes, [method_labels[value] for value in methods], active=methods.index(method)
    )
    material_axes = figure.add_subplot(controls[1])
    material_axes.set_title("Material", loc="left")
    material_axes.set_frame_on(False)
    material_buttons = RadioButtons(
        material_axes, [label.capitalize() for label in materials], active=materials.index(material)
    )
    status_axes = figure.add_subplot(controls[6])
    status_axes.set_axis_off()
    status = status_axes.text(0, 0.5, f"{initial.samples:,} samples", va="center")

    def redraw(_value: float | str) -> None:
        start = perf_counter()
        result = draw_view(
            camera=Camera(yaw=yaw.val, pitch=pitch.val, zoom=zoom.val, size=camera.size),
            method=methods[method_buttons.index_selected],
            material=materials[material_buttons.index_selected],
            opacity=opacity.val,
        )
        elapsed = perf_counter() - start
        image.set_data(result.image)
        status.set_text(f"{result.samples:,} samples\n{elapsed:.2f} s {backend}")
        figure.canvas.draw_idle()

    for slider in (yaw, pitch, zoom, opacity):
        slider.on_changed(redraw)
    method_buttons.on_clicked(redraw)
    material_buttons.on_clicked(redraw)
    plt.show()
