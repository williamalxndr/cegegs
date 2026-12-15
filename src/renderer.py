"""Render the rock volume using the selected ray marching method."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray

RenderMethod = Literal["fixed_step", "skipping", "adaptive"]


def render(
    volume: NDArray[np.uint8], *, method: RenderMethod = "fixed_step"
) -> NDArray:
    raise NotImplementedError
