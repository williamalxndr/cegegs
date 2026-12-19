"""Prepare and load a center crop of the Bentheimer sandstone volume."""

import json
from math import prod
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def prepare_crop(metadata_path: Path) -> Path:
    """Save the center crop of the .raw volume as a .npy file and return its path."""
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    raw_path = metadata_path.parent / metadata["file"]
    shape = tuple(metadata["shape"])
    dtype = np.dtype(metadata["dtype"])
    crop = metadata["crop"]
    origin = crop["origin"]
    crop_shape = crop["shape"]

    if dtype != np.uint8:
        raise ValueError("Expected a uint8 rock volume")
    if not len(shape) == len(origin) == len(crop_shape) == 3:
        raise ValueError("Volume shape, crop origin and crop shape must have three axes")

    # The metadata lists axes in storage order (z, y, x), with x varying fastest.
    slices = []
    for start, size, limit in zip(origin, crop_shape, shape):
        if start < 0 or size <= 0 or start + size > limit:
            raise ValueError("Crop must fit inside the raw volume")
        slices.append(slice(start, start + size))

    expected_bytes = prod(shape) * dtype.itemsize
    if raw_path.stat().st_size != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} bytes in {raw_path}")

    volume = np.memmap(raw_path, dtype=dtype, mode="r", shape=shape)
    data = np.array(volume[tuple(slices)])
    if "labels" in metadata:
        labels = {int(value) for value in metadata["labels"]}
        if not set(np.unique(data)).issubset(labels):
            raise ValueError("Crop contains voxel labels missing from the metadata")

    crop_path = metadata_path.parent / crop["file"]
    np.save(crop_path, data)
    return crop_path


def load_crop(path: Path) -> NDArray[np.uint8]:
    """Load the saved .npy crop as a NumPy array for rendering."""
    data = np.load(path, allow_pickle=False)
    if data.ndim != 3 or data.dtype != np.uint8:
        raise ValueError("Expected a 3D uint8 crop")
    return data


def bentheimer_crop_path() -> Path:
    """Find the local Bentheimer crop or prepare it from the raw data."""
    data_dir = Path(__file__).resolve().parents[1] / "data"
    metadata_path = data_dir / "bentheimer.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Create {metadata_path} as described in data/README.md.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    crop_path = data_dir / metadata["crop"]["file"]
    if crop_path.is_file():
        return crop_path

    raw_path = data_dir / metadata["file"]
    if not raw_path.is_file():
        raise FileNotFoundError(f"Place {raw_path.name} in {data_dir} to create the crop.")
    return prepare_crop(metadata_path)


def load_segmented_volume(path: Path) -> NDArray[np.uint8]:
    """Load a nonempty NumPy volume with the pore and rock labels."""
    if path.suffix.lower() != ".npy":
        raise ValueError("Expected a .npy file")
    volume = load_crop(path)
    if not volume.size or np.any((volume != 0) & (volume != 255)):
        raise ValueError("Expected a nonempty volume with labels 0 (pore) and 255 (rock)")
    return volume


if __name__ == "__main__":
    metadata_path = Path(__file__).parent.parent / "data" / "bentheimer.json"
    crop_path = prepare_crop(metadata_path)
    data = load_crop(crop_path)
    print(f"Loaded crop with shape {data.shape} and dtype {data.dtype}")
