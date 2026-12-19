"""Render the rock volume using the selected ray marching method."""

from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
from numpy.typing import NDArray

RenderMethod = Literal["fixed_step", "skipping", "adaptive", "hierarchical"]

BRICK_SIZE = 8
SUBBRICK_SIZE = BRICK_SIZE // 2
PORE_OPACITY = np.float32(0.08)
PORE_COLOR = np.array([0.2, 0.55, 1.0], dtype=np.float32)
Material = Literal["rock", "pores"]
ROCK_COLOR = np.array([0.9, 0.75, 0.55], dtype=np.float32)


@dataclass(frozen=True)
class Camera:
    """Orthographic orbit camera with angles in degrees."""

    yaw: float = 35
    pitch: float = 25
    zoom: float = 1
    size: int = 256


@dataclass(frozen=True)
class RenderResult:
    image: NDArray[np.float32]
    samples: int


def render_view(
    volume: NDArray[np.uint8],
    *,
    camera: Camera = Camera(),
    method: RenderMethod = "fixed_step",
    material: Material = "rock",
    opacity: float = 0.10,
) -> RenderResult:
    """March orthographic rays through the volume in (z, y, x) coordinates."""
    _validate_volume(volume)
    if method not in get_args(RenderMethod):
        raise ValueError(f"Unknown render method: {method}")
    if material not in ("rock", "pores") or not 0 <= opacity <= 1:
        raise ValueError("Expected rock or pores and opacity in [0, 1]")
    if camera.size <= 0 or camera.zoom <= 0 or not np.all(
        np.isfinite([camera.zoom, camera.yaw, camera.pitch])
    ):
        raise ValueError("Expected finite camera angles and positive size and zoom")

    shape = np.array(volume.shape)
    origins, direction = _camera_rays(shape, camera)
    moving = np.abs(direction) > 1e-12
    walls = (np.array([np.zeros(3), shape])[:, moving] - origins[:, None, moving])
    distances = walls / direction[moving]
    near = distances.min(axis=1)
    entry = near.max(axis=1)
    exit = distances.max(axis=1).min(axis=1)
    inside_parallel = np.all(
        (origins[:, ~moving] >= 0) & (origins[:, ~moving] < shape[~moving]), axis=1
    )
    hits = np.flatnonzero((exit > entry) & inside_parallel)
    rgb = np.zeros((camera.size**2, 3), dtype=np.float32)
    if not hits.size or opacity == 0:
        return RenderResult(rgb.reshape(camera.size, camera.size, 3), 0)

    origins = origins[hits]
    entry = entry[hits]
    length = exit[hits] - entry
    # Divide each ray into equal segments of at most one voxel and sample the midpoints.
    limits = np.ceil(length).astype(np.intp)
    steps = length / limits
    indices = np.zeros(hits.size, dtype=np.intp)
    accumulated = np.zeros(hits.size, dtype=np.float64)
    first_visible = np.full(hits.size, np.inf)
    active = np.arange(hits.size)
    samples = 0

    transparent = 0 if material == "rock" else 255
    if method != "fixed_step":
        minima, maxima = _brick_bounds(volume)
        empty = (maxima == 0) if material == "rock" else (minima == 255)
        uniform = minima == maxima
    if method == "hierarchical":
        sub_minima, sub_maxima = _brick_bounds(volume, SUBBRICK_SIZE)
        sub_empty = (sub_maxima == 0) if material == "rock" else (sub_minima == 255)
        sub_uniform = sub_minima == sub_maxima

    while active.size:
        t = entry[active] + (indices[active] + 0.5) * steps[active]
        points = origins[active] + t[:, None] * direction
        voxels = np.clip(points.astype(np.intp), 0, shape - 1)
        advance = np.ones(active.size, dtype=np.intp)
        visible = np.ones(active.size, dtype=bool)
        if method != "fixed_step":
            bricks = voxels // BRICK_SIZE
            brick_indices = tuple(bricks.T)
            visible = ~empty[brick_indices]
            jump = ~visible
            if method == "hierarchical":
                # Only mixed parent bricks need a subbrick lookup.
                refine = ~uniform[brick_indices]
                sub_indices = tuple((voxels[refine] // SUBBRICK_SIZE).T)
                visible[refine] = ~sub_empty[sub_indices]
                jump = ~refine
                jump[refine] = sub_uniform[sub_indices]
            elif method == "adaptive":
                jump |= uniform[brick_indices]
            if jump.any():
                lower = bricks[jump] * BRICK_SIZE
                size = BRICK_SIZE
                if method == "hierarchical":
                    size = np.where(refine[jump, None], SUBBRICK_SIZE, BRICK_SIZE)
                    lower = (voxels[jump] // size) * size
                upper = np.minimum(lower + size, shape)
                face = np.where(direction > 0, upper, lower)
                distance = ((face[:, moving] - points[jump][:, moving]) / direction[moving]).min(axis=1)
                remaining = limits[active[jump]] - indices[active[jump]]
                # Keep the same sample positions as fixed step, including after a jump.
                advance[jump] = np.clip(
                    np.ceil(distance / steps[active[jump]] - 1e-9), 1, remaining
                ).astype(np.intp)

        sample_rays = active[visible]
        values = volume[tuple(voxels[visible].T)]
        samples += values.size
        strength = np.abs(values.astype(np.float64) - transparent) / 255
        alpha = 1 - (1 - opacity * strength) ** (steps[sample_rays] * advance[visible])
        accumulated[sample_rays] += (1 - accumulated[sample_rays]) * alpha
        first = (strength > 0) & np.isinf(first_visible[sample_rays])
        first_visible[sample_rays[first]] = t[visible][first]
        indices[active] += advance
        active = active[indices[active] < limits[active]]

    # Use a depth cue and distinct lighting on the cube's entry faces.
    face_light = np.array([0.90, 1.0, 0.72])[np.flatnonzero(moving)[near[hits].argmax(axis=1)]]
    depth_cue = 0.45 + 0.55 * np.exp(-np.maximum(first_visible - entry, 0) / (shape.max() * 0.20))
    color = ROCK_COLOR if material == "rock" else PORE_COLOR
    rgb[hits] = (accumulated * face_light * depth_cue)[:, None] * color
    return RenderResult(rgb.reshape(camera.size, camera.size, 3), samples)


def _camera_rays(shape: NDArray[np.intp], camera: Camera) -> tuple[NDArray, NDArray]:
    direction, right, down = _camera_basis(camera)
    width = np.linalg.norm(shape) / camera.zoom
    offsets = ((np.arange(camera.size) + 0.5) / camera.size - 0.5) * width
    x, y = np.meshgrid(offsets, offsets)
    origins = shape / 2 + x.ravel()[:, None] * right + y.ravel()[:, None] * down
    return origins, direction


def _camera_basis(camera: Camera) -> tuple[NDArray, NDArray, NDArray]:
    yaw, pitch = np.deg2rad([camera.yaw, camera.pitch])
    direction = np.array([np.cos(pitch) * np.cos(yaw), np.sin(pitch), np.cos(pitch) * np.sin(yaw)])
    # Keep coordinates constant on axes that slab intersection treats as parallel.
    direction[np.abs(direction) <= 1e-12] = 0
    right = np.array([-np.sin(yaw), 0, np.cos(yaw)])
    down = np.array([-np.sin(pitch) * np.cos(yaw), np.cos(pitch), -np.sin(pitch) * np.sin(yaw)])
    return direction, right, down


def _brick_bounds(volume: NDArray[np.uint8], size: int = BRICK_SIZE) -> tuple[NDArray, NDArray]:
    minima = maxima = volume
    for axis, length in enumerate(volume.shape):
        starts = np.arange(0, length, size)
        minima = np.minimum.reduceat(minima, starts, axis=axis)
        maxima = np.maximum.reduceat(maxima, starts, axis=axis)
    return minima, maxima


def render(
    volume: NDArray[np.uint8], *, method: RenderMethod = "fixed_step"
) -> NDArray[np.float32]:
    """Render a (z, y, x) volume along +z to a (y, x, 3) RGB image in [0, 1]."""
    if method == "fixed_step":
        return fixed_step_ray_marching(volume)
    elif method == "skipping":
        return skipping_ray_marching(volume)
    elif method == "adaptive":
        return adaptive_ray_marching(volume)
    elif method == "hierarchical":
        return _march_bricks(volume, adaptive=True, hierarchical=True)
    raise ValueError(f"Unknown render method: {method}")


def _validate_volume(volume: NDArray[np.uint8]) -> None:
    if volume.ndim != 3 or volume.dtype != np.uint8 or volume.size == 0:
        raise ValueError("Expected a nonempty 3D uint8 volume in (z, y, x) order")


def _empty_opacity(volume: NDArray[np.uint8]) -> NDArray[np.float32]:
    _validate_volume(volume)
    return np.zeros(volume.shape[1:], dtype=np.float32)


def _composite(
    accumulated: NDArray[np.float32],
    samples: NDArray[np.uint8],
    step: int = 1,
) -> None:
    # Zero-valued pores are blue and label 255 is fully transparent.
    alpha = (1.0 - samples.astype(np.float32) / 255.0) * PORE_OPACITY
    if step > 1:
        # A longer step has the same opacity as repeated unit steps at this value.
        alpha = 1.0 - (1.0 - alpha) ** step
    accumulated += (1.0 - accumulated) * alpha


def fixed_step_ray_marching(volume: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Composite one nearest-neighbor sample per voxel along every ray."""
    opacity = _empty_opacity(volume)
    for layer in volume:
        _composite(opacity, layer)
    return opacity[..., None] * PORE_COLOR


def skipping_ray_marching(volume: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Skip transparent bricks and use one-voxel steps in visible bricks."""
    return _march_bricks(volume, adaptive=False)


def adaptive_ray_marching(volume: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Take one longer step in uniform visible bricks and fine steps in mixed ones."""
    return _march_bricks(volume, adaptive=True)


def _march_bricks(
    volume: NDArray[np.uint8], *, adaptive: bool, hierarchical: bool = False,
) -> NDArray[np.float32]:
    opacity = _empty_opacity(volume)
    for z in range(0, volume.shape[0], BRICK_SIZE):
        _march_slab(
            opacity, volume[z:z + BRICK_SIZE], BRICK_SIZE,
            adaptive=adaptive, refine=hierarchical,
        )
    return opacity[..., None] * PORE_COLOR


def _march_slab(
    opacity: NDArray[np.float32], slab: NDArray[np.uint8], size: int, *,
    adaptive: bool, refine: bool = False, active: NDArray[np.bool_] | None = None,
) -> None:
    height, width = opacity.shape
    rows = np.arange(0, height, size)
    columns = np.arange(0, width, size)
    minima = np.minimum.reduceat(
        np.minimum.reduceat(slab.min(axis=0), rows, axis=0), columns, axis=1
    )
    fine = minima < 255
    if active is not None:
        fine &= active
    if not fine.any():
        return

    if adaptive:
        maxima = np.maximum.reduceat(
            np.maximum.reduceat(slab.max(axis=0), rows, axis=0), columns, axis=1
        )
        uniform = fine & (minima == maxima)
        fine &= ~uniform
        if uniform.any():
            pixels = _expand_brick_mask(uniform, size, opacity.shape)
            accumulated = opacity[pixels]
            _composite(accumulated, slab[0, pixels], step=slab.shape[0])
            opacity[pixels] = accumulated

    if not fine.any():
        return
    if refine:
        sub_shape = (
            (height + SUBBRICK_SIZE - 1) // SUBBRICK_SIZE,
            (width + SUBBRICK_SIZE - 1) // SUBBRICK_SIZE,
        )
        sub_active = _expand_brick_mask(fine, size // SUBBRICK_SIZE, sub_shape)
        for z in range(0, slab.shape[0], SUBBRICK_SIZE):
            _march_slab(
                opacity, slab[z:z + SUBBRICK_SIZE], SUBBRICK_SIZE,
                adaptive=True, active=sub_active,
            )
    elif fine.all():
        for layer in slab:
            _composite(opacity, layer)
    else:
        pixels = _expand_brick_mask(fine, size, opacity.shape)
        accumulated = opacity[pixels]
        for layer in slab:
            _composite(accumulated, layer[pixels])
        opacity[pixels] = accumulated


def _expand_brick_mask(
    bricks: NDArray[np.bool_], scale: int, shape: tuple[int, int],
) -> NDArray[np.bool_]:
    """Expand brick flags to pixels or subbricks and trim partial edges."""
    return bricks.repeat(scale, axis=0).repeat(scale, axis=1)[:shape[0], :shape[1]]
