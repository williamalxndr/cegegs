# Bentheimer sandstone dataset

## Download the volume

1. Open [Bentheimer Sandstone (DRP-11)](https://digitalporousmedia.org/published-datasets/drp.project.published.DRP-11) on the Digital Porous Media Portal. Sign in if prompted.
2. Find `bentheimer.raw` under the digital dataset and select **Download File**. You can skip the image previews and the velocity files (`Ux.raw`, `Uy.raw`, and `Uz.raw`).
3. Extract the download if it comes as an archive. Save the volume as `data/bentheimer.raw` in this repository. The uncompressed file should be exactly **1,000,000,000 bytes** (1,000 × 1,000 × 1,000 unsigned 8-bit voxels).

## Set up the metadata

Git ignores `data/bentheimer.json`. If it is missing, create it with the following contents. The crop settings are specific to this project.

```json
{
  "doi": "10.17612/P77P49",
  "file": "bentheimer.raw",
  "shape": [1000, 1000, 1000],
  "dtype": "uint8",
  "assumed_axis_order": ["z", "y", "x"],
  "voxel_spacing_um": [3.0035, 3.0035, 3.0035],
  "labels": {
    "0": "pore space",
    "255": "solid rock"
  },
  "crop": {
    "file": "bentheimer_256.npy",
    "origin": [372, 372, 372],
    "shape": [256, 256, 256]
  }
}
```

## Verify the download

Complete the [Python setup](../README.md#python-setup), then run this command from the repository root.

```bash
python src/main.py
```

On the first run, the loader checks the file size and voxel labels in the center crop, then saves the crop as `data/bentheimer_256.npy`. You should see the following output.

```text
Volume shape (z, y, x): (256, 256, 256)
Data type: uint8
```

Later runs reuse the saved crop. If you replace the raw file, remove `data/bentheimer_256.npy` before running the command again.

## Source

Bagus Putra Muljadi (2015). [Bentheimer Sandstone](https://doi.org/10.17612/P77P49). Digital Porous Media Portal. Licensed under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/).
