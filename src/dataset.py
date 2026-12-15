"""Prepare and load a center crop of the Bentheimer sandstone volume."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def prepare_crop(metadata_path: Path) -> Path:
    """Save the center crop of the .raw volume as a .npy file and return its path."""
    raise NotImplementedError


def load_crop(path: Path) -> NDArray[np.uint8]:
    """Load the saved .npy crop as a NumPy array for rendering."""
    raise NotImplementedError
