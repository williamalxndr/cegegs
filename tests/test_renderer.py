"""Correctness checks for the CPU renderer on small synthetic volumes."""

import sys
from pathlib import Path
from typing import get_args

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from renderer import ROCK_COLOR, Camera, RenderMethod, render_view  # noqa: E402

METHODS = get_args(RenderMethod)
# Axis-aligned views make some ray directions exactly zero.
CAMERAS = [
    Camera(yaw=0, pitch=0, size=48),
    Camera(yaw=90, pitch=0, size=48),
    Camera(yaw=0, pitch=90, size=48),
    Camera(yaw=35, pitch=25, size=48),
    Camera(yaw=-120, pitch=-40, zoom=1.5, size=48),
    Camera(yaw=45, pitch=0, size=48),
]


def _synthetic_rock() -> np.ndarray:
    """Return a volume with empty, uniform solid and mixed bricks."""
    rng = np.random.default_rng(7)
    z, y, x = np.indices((37, 29, 33))
    volume = np.zeros((37, 29, 33), dtype=np.uint8)
    volume[(z - 18) ** 2 + (y - 14) ** 2 + (x - 16) ** 2 < 11**2] = 255
    volume[:, :8, :8] = 255
    volume[rng.random(volume.shape) < 0.02] = 255
    return volume


@pytest.mark.parametrize("method", METHODS)
def test_uniform_slab_matches_beer_lambert(method):
    length, opacity = 13, 0.1
    volume = np.full((length, 16, 16), 255, dtype=np.uint8)
    result = render_view(volume, camera=Camera(yaw=0, pitch=0, size=32), method=method, opacity=opacity)

    # Undo the entry-face light and the depth cue of the first sample at half a voxel.
    shade = 0.90 * (0.45 + 0.55 * np.exp(-0.5 / (max(volume.shape) * 0.20)))
    hit = result.image.any(axis=-1)
    assert hit.any()
    expected = (1 - (1 - opacity) ** length) * shade * ROCK_COLOR
    np.testing.assert_allclose(result.image[hit], np.broadcast_to(expected, result.image[hit].shape), rtol=1e-5)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("material", ["rock", "pores"])
def test_empty_volume_is_black(method, material):
    value = 0 if material == "rock" else 255
    volume = np.full((20, 20, 20), value, dtype=np.uint8)
    result = render_view(volume, camera=Camera(size=32), method=method, material=material)
    assert not result.image.any()
    if method != "fixed_step":
        assert result.samples == 0


@pytest.mark.parametrize("camera", CAMERAS, ids=lambda c: f"yaw{c.yaw}_pitch{c.pitch}")
@pytest.mark.parametrize("material", ["rock", "pores"])
def test_methods_match_fixed_step(camera, material):
    volume = _synthetic_rock()
    reference = render_view(volume, camera=camera, method="fixed_step", material=material)
    assert reference.image.any()
    for method in METHODS[1:]:
        result = render_view(volume, camera=camera, method=method, material=material)
        np.testing.assert_allclose(result.image, reference.image, atol=1e-6, err_msg=method)
        assert (result.sample_map <= reference.sample_map).all()
