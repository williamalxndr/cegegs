# Computer Graphics Final Project

## Members
- William Alexander (2306226914)
- Ahmad Anggara Bayuadji Prawirosoenoto (2406495514)
- Adam (...)
- Fairuz Akhtar Randrasyah (2406403955)

## Project Description

Digital Rock Explorer will compare fixed-step ray marching, empty-space skipping, and adaptive stepping on the same Bentheimer sandstone volume.



## Python setup

Run from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Render the Bentheimer volume

Set up the [dataset](data/README.md), then run these commands from the repository root.

```bash
python src/main.py --view --output bentheimer_angled.png
python src/main.py --interactive
python src/main.py --compare
```

The viewer provides orbit, tilt, zoom, and opacity sliders. Use the radio buttons to switch between rock and pores and compare the three ray marching methods from the same angle. The viewer renders at 128 × 128 for quicker updates. PNG exports and comparisons use 256 × 256.

For an angled PNG, use `--method fixed_step`, `--method skipping`, or `--method adaptive`. Add `--material pores` to display pore space. The comparison reports CPU render time, the number of volume samples, and the largest RGB difference from fixed-step rendering. CPU timings include camera setup and any brick preprocessing.

Add `--heatmap samples.png` to save the number of volume samples per pixel for the three methods side by side, on a shared color scale. It shows where empty-space skipping and adaptive stepping save samples. The rendered images do not change.

## OpenGL rendering

Install ModernGL in the project environment, then select the OpenGL backend. The renderer requires an OpenGL 3.3 or newer context.

```bash
python -m pip install moderngl
python src/main.py --backend opengl --interactive
python src/main.py --backend opengl --compare
python src/main.py --backend opengl --method adaptive --output bentheimer_opengl.png
```

The OpenGL fragment shader implements all three marching methods. The viewer displays the rendered image with Matplotlib. OpenGL comparison times include drawing and reading the result back to Python. The volume and brick textures are uploaded once before timing.

## Render another rock

Pass a segmented NumPy volume with `--volume`. The array must be a nonempty 3D `uint8` array in `(z, y, x)` order with `0` for pores and `255` for solid rock. A cube is convenient, but all three dimensions can differ.

```bash
python src/main.py --volume data/other_rock.npy --backend opengl --interactive
python src/main.py --volume data/other_rock.npy --backend opengl --method adaptive --output other_rock.png
```

If you already have a boolean mask with `True` for solid rock, save it as `np.save("data/other_rock.npy", rock_mask.astype(np.uint8) * 255)`. Grayscale scans need segmentation first. Use equal voxel spacing across the three axes to preserve physical proportions in the render.

## Tests

The tests use small synthetic volumes, so they run without the dataset.

```bash
python -m pytest tests
```

They check that a uniform slab follows 1 − (1 − α)^L, that an empty volume renders black, and that skipping and adaptive stepping match fixed-step rendering from several camera angles, including axis-aligned views.
