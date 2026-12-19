# Computer Graphics Final Project

## Members
- William Alexander (2306226914)
- Ahmad Anggara Bayuadji Prawirosoenoto (2406495514)
- Adam (...)
- Randra (...)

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

## OpenGL rendering

Install ModernGL in the project environment, then select the OpenGL backend. The renderer requires an OpenGL 3.3 or newer context.

```bash
python -m pip install moderngl
python src/main.py --backend opengl --interactive
python src/main.py --backend opengl --compare
python src/main.py --backend opengl --method adaptive --output bentheimer_opengl.png
```

The OpenGL fragment shader implements all three marching methods. The viewer displays the rendered image with Matplotlib. OpenGL comparison times include drawing and reading the result back to Python. The volume and brick textures are uploaded once before timing.

## Benchmark adaptive ray marching

After setting up the Bentheimer data and ModernGL, run from the repository root.

```bash
python src/benchmark.py --output results/benchmark.csv --images results/renders
```

The benchmark renders three fixed camera views in rock and pore modes using all three methods. Within each view, the methods share the same camera, opacity, and resolution. The defaults are 256 x 256 pixels, five warm-up renders, and 20 timed renders per configuration. Use `--backend cpu` for NumPy or `--volume data/other_rock.npy` for another segmented volume. Use separate output paths when comparing backends.

The CSV contains 18 rows with median render time, volume sample count, maximum RGB difference from the matching fixed-step image, and counts of rock, pore, and mixed bricks. A `speedup_vs_skipping` above 1 means the method was faster than empty-space skipping in that view and material. OpenGL times include camera setup, drawing, and image readback. Texture upload and file exports are outside the timed runs. CPU timings include the renderer's per-call brick preprocessing for the accelerated methods.

The optional image directory contains the matched PNGs and error maps for skipping and adaptive. Each error map shows the largest absolute RGB-channel difference per pixel and saturates at `1/255` on the normalized RGB scale. The CSV records the actual maximum without clipping.

## Render another rock

Pass a segmented NumPy volume with `--volume`. The array must be a nonempty 3D `uint8` array in `(z, y, x)` order with `0` for pores and `255` for solid rock. A cube is convenient, but all three dimensions can differ.

```bash
python src/main.py --volume data/other_rock.npy --backend opengl --interactive
python src/main.py --volume data/other_rock.npy --backend opengl --method adaptive --output other_rock.png
```

If you already have a boolean mask with `True` for solid rock, save it as `np.save("data/other_rock.npy", rock_mask.astype(np.uint8) * 255)`. Grayscale scans need segmentation first. Use equal voxel spacing across the three axes to preserve physical proportions in the render.
