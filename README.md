# Computer Graphics Final Project

## Members
- William Alexander (2306226914)
- Ahmad Anggara Bayuadji Prawirosoenoto (2406495514)
- Adam (...)
- Randra (...)

## Project Description

Digital Rock Explorer compares fixed-step ray marching, empty-space skipping, adaptive stepping, and two-level hierarchical stepping on the same Bentheimer sandstone volume.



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

The viewer provides orbit, tilt, zoom, and opacity sliders. Use the radio buttons to switch between rock and pores and compare the ray marching methods from the same angle. The viewer renders at 128 × 128 for quicker updates. PNG exports and comparisons use 256 × 256.

For an angled PNG, use `--method fixed_step`, `--method skipping`, `--method adaptive`, or `--method hierarchical`. Add `--material pores` to display pore space. The comparison reports CPU render time, the number of volume samples, and the largest RGB difference from fixed-step rendering. CPU timings include camera setup and any brick preprocessing.

## OpenGL rendering

Install ModernGL in the project environment, then select the OpenGL backend. The renderer requires an OpenGL 3.3 or newer context.

```bash
python -m pip install moderngl
python src/main.py --backend opengl --interactive
python src/main.py --backend opengl --compare
python src/main.py --backend opengl --method hierarchical --output bentheimer_opengl.png
```

The OpenGL fragment shader implements all four marching methods. The viewer displays the rendered image with Matplotlib. OpenGL comparison times include drawing and reading the result back to Python. The volume and brick textures are uploaded once before timing.

## Hierarchical stepping

The original adaptive mode uses one level of `8 x 8 x 8` bricks. A mixed brick uses the fixed-step sample positions throughout. Hierarchical mode also checks the `4 x 4 x 4` subbrick under the current sample when the parent brick is mixed. It skips a transparent subbrick, composites a uniform visible subbrick in one step with opacity correction, and uses the original fine steps in a mixed subbrick. All jumps return to the fixed-step sample grid. A second min/max texture and additional lookups in mixed bricks trade memory and per-step cost for fewer volume samples.

## Benchmark adaptive ray marching

After setting up the Bentheimer data and ModernGL, run from the repository root.

```bash
python src/benchmark.py --output results/benchmark.csv --images results/renders
```

The benchmark renders three fixed camera views in rock and pore modes using all four methods. Within each view, the methods share the same camera, opacity, and resolution. The defaults are 256 x 256 pixels, five warm-up renders, and 20 timed renders per configuration. Use `--backend cpu` for NumPy or `--volume data/other_rock.npy` for another segmented volume. Use separate output paths when comparing backends.

The CSV contains 24 rows with median render time, volume sample count, maximum RGB difference from the matching fixed-step image, and counts of rock, pore, and mixed parent bricks. A `speedup_vs_adaptive` above 1 for the hierarchical method means it was faster than the original adaptive method in that view and material. `speedup_vs_skipping` uses empty-space skipping as the reference. OpenGL times include camera setup, drawing, and image readback. Texture upload and file exports are outside the timed runs. CPU timings include the renderer's per-call brick preprocessing for the accelerated methods.

The optional image directory contains the matched PNGs and error maps against fixed-step. Each error map shows the largest absolute RGB-channel difference per pixel and saturates at `1/255` on the normalized RGB scale. The CSV records the actual maximum without clipping.

## Render another rock

Pass a segmented NumPy volume with `--volume`. The array must be a nonempty 3D `uint8` array in `(z, y, x)` order with `0` for pores and `255` for solid rock. A cube is convenient, but all three dimensions can differ.

```bash
python src/main.py --volume data/other_rock.npy --backend opengl --interactive
python src/main.py --volume data/other_rock.npy --backend opengl --method adaptive --output other_rock.png
```

If you already have a boolean mask with `True` for solid rock, save it as `np.save("data/other_rock.npy", rock_mask.astype(np.uint8) * 255)`. Grayscale scans need segmentation first. Use equal voxel spacing across the three axes to preserve physical proportions in the render.

## Reproduce the paper measurements

From the repository root, follow the dataset instructions in data/README.md.
Keep both the 1,000,000,000-byte raw file and its metadata in data/. The GPU study
checks the existing centre crop against the original file and reads four other crops.
Use Python 3.11 with NumPy, Matplotlib, pandas, ModernGL and an OpenGL 3.3 driver
supporting elapsed-time queries. Run the two timing stages sequentially.

    python -m pip install numpy matplotlib pandas moderngl
    python -m unittest discover -s tests -v
    python -m src.study gpu
    python -m src.study cpu
    python -m src.study_figures

The study overwrites matching results in results/study and study_*.png in
results/figures. Keep a separate output copy to compare machines. Fixed, skip8,
flat8, flat4 and hier denote fixed step, skipping, both flat adaptive controls
and the two-level method. Flat16 and flat32 extend the central brick sweep.

- gpu.csv contains wall time and an independent elapsed-time draw query per round.
- counts.csv contains one diagnostic observation per view, material and method.
  Its fetches field counts shader-level voxel, parent and child lookups.
- structure.csv records crop origins in all three coordinates and brick occupancy.
- cpu.csv and build.csv contain individual CPU timings and table builds.
- summary.csv merges matched GPU medians with diagnostic observations.
- machine.json records the GPU, library versions and random seed. NPZ captures
  hold RGB and per-pixel sample counts for the figures.
- adam_m1.csv is the historical Apple M1 comparison from experiment-adam, commit
  42b4083. The new run uses a different timing harness. Table 5 reports the two
  machines separately.

The paper is in paper/report.pdf. The ACM LaTeX version can be built from
paper/ with latexmk -pdf report.tex. The typeset PDF delivered with the study
uses a separate two-column layout. Pagination can differ with the ACM template.
