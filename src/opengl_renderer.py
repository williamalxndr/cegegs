"""GPU ray marching through a 3D texture using an offscreen OpenGL context."""

from contextlib import contextmanager
from pathlib import Path
from typing import get_args

import numpy as np
from numpy.typing import NDArray

if __package__:
    from .renderer import (
        BRICK_SIZE, SUBBRICK_SIZE, PORE_COLOR, ROCK_COLOR, Camera, Material, RenderMethod,
        RenderResult, _brick_bounds, _camera_basis, _validate_volume,
    )
else:
    from renderer import (
        BRICK_SIZE, SUBBRICK_SIZE, PORE_COLOR, ROCK_COLOR, Camera, Material, RenderMethod,
        RenderResult, _brick_bounds, _camera_basis, _validate_volume,
    )

VERTEX_SHADER = """#version 330 core
void main() {
    vec2 vertices[3] = vec2[3](vec2(-1, -1), vec2(3, -1), vec2(-1, 3));
    gl_Position = vec4(vertices[gl_VertexID], 0.0, 1.0);
}
"""


@contextmanager
def opengl_renderer(volume: NDArray[np.uint8]):
    """Upload the volume once and yield a render function and the driver name."""
    try:
        import moderngl
    except ImportError as exc:
        raise RuntimeError("OpenGL requires ModernGL. Install it with python -m pip install moderngl.") from exc

    _validate_volume(volume)
    try:
        context = moderngl.create_standalone_context(require=330)
    except Exception as exc:
        raise RuntimeError(f"Could not create an OpenGL 3.3 context: {exc}") from exc

    target = framebuffer = None
    resources = []
    try:
        shader = Path(__file__).with_name("ray_march.frag").read_text(encoding="utf-8")
        program = context.program(vertex_shader=VERTEX_SHADER, fragment_shader=shader)
        resources.append(program)
        triangle = context.vertex_array(program, [])
        resources.append(triangle)
        texture = context.texture3d(volume.shape[::-1], 1, volume.tobytes(), dtype="u1")
        resources.append(texture)
        bounds = np.stack(_brick_bounds(volume), axis=-1)
        bricks = context.texture3d(bounds.shape[:3][::-1], 2, bounds.tobytes(), dtype="u1")
        resources.append(bricks)
        sub_bounds = np.stack(_brick_bounds(volume, SUBBRICK_SIZE), axis=-1)
        subbricks = context.texture3d(sub_bounds.shape[:3][::-1], 2, sub_bounds.tobytes(), dtype="u1")
        resources.append(subbricks)
        program["volume_texture"].value = 0
        program["brick_texture"].value = 1
        program["subbrick_texture"].value = 2
        program["volume_shape"].value = volume.shape
        program["brick_size"].value = BRICK_SIZE

        def render(
            *,
            camera: Camera = Camera(),
            method: RenderMethod = "fixed_step",
            material: Material = "rock",
            opacity: float = 0.10,
        ) -> RenderResult:
            nonlocal target, framebuffer
            material_index = get_args(Material).index(material)
            method_index = get_args(RenderMethod).index(method)
            direction, right, down = _camera_basis(camera)
            size = (camera.size, camera.size)
            with context:
                if framebuffer is None or framebuffer.size != size:
                    if framebuffer is not None:
                        framebuffer.release()
                        target.release()
                    target = context.texture(size, 4, dtype="f4")
                    framebuffer = context.framebuffer(color_attachments=[target])

                framebuffer.use()
                context.viewport = (0, 0, *size)
                texture.use(0)
                bricks.use(1)
                if method == "hierarchical":
                    subbricks.use(2)
                program["ray_direction"].value = tuple(direction)
                program["camera_right"].value = tuple(right)
                program["camera_down"].value = tuple(down)
                program["pixel_count"].value = camera.size
                program["view_width"].value = np.linalg.norm(volume.shape) / camera.zoom
                program["opacity"].value = opacity
                program["transparent_value"].value = material_index * 255
                program["material_color"].value = tuple(PORE_COLOR if material_index else ROCK_COLOR)
                program["method"].value = method_index
                triangle.render(mode=moderngl.TRIANGLES, vertices=3)
                data = framebuffer.read(components=4, dtype="f4")

            pixels = np.frombuffer(data, dtype=np.float32).reshape(camera.size, camera.size, 4)
            # Shader rows follow NumPy's top-down convention. Alpha stores sample counts.
            return RenderResult(pixels[..., :3].copy(), int(pixels[..., 3].sum(dtype=np.int64)))

        yield render, context.info["GL_RENDERER"]
    finally:
        with context:
            if framebuffer is not None:
                framebuffer.release()
            if target is not None:
                target.release()
            for resource in reversed(resources):
                resource.release()
        context.release()
