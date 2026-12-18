"""Prepare or load the Bentheimer crop and print its volume details."""

import json
from pathlib import Path

if __package__:
    from .dataset import load_crop, prepare_crop
else:
    from dataset import load_crop, prepare_crop


def main() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    metadata_path = data_dir / "bentheimer.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    crop_path = data_dir / metadata["crop"]["file"]

    if not crop_path.is_file():
        raw_path = data_dir / metadata["file"]
        if not raw_path.is_file():
            raise SystemExit(f"Place {raw_path.name} in {data_dir} to create the crop.")
        crop_path = prepare_crop(metadata_path)

    volume = load_crop(crop_path)
    print(f"Volume shape (z, y, x): {volume.shape}")
    print(f"Data type: {volume.dtype}")


if __name__ == "__main__":
    main()
