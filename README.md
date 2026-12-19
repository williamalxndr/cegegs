# Digital Rock Explorer

CSCE604029 Computer Graphics final project, Fakultas Ilmu Komputer, Universitas Indonesia, 2026/2027.

Digital Rock Explorer is an interactive direct volume renderer for a micro-CT scan of Bentheimer sandstone. It renders the solid rock or the pore network with ray marching. The same volume is rendered with three marching methods, each implemented on the CPU (NumPy) and on the GPU (OpenGL fragment shader):

| Method | What it does |
|---|---|
| `fixed_step` | One nearest-neighbour sample per segment of at most one voxel along every ray. |
| `skipping` | Fixed step, but rays jump over 8³-voxel bricks that are fully transparent. |
| `adaptive` | Skipping, plus a single opacity-corrected sample for a whole uniform visible brick. |

The technical report is [paper/report.pdf](paper/report.pdf).

## Members

| Name | NPM |
|---|---|
| Adam Caldipawell Sembiring | 2306227160 |
| Ahmad Anggara Bayuadji P. | 2406495514 |
| William Alexander | 2306226914 |
| Fairuz Akhtar Randrasyah | 2406403955 |

## Findings

All numbers are from an Apple M1 and the 256³ crop with 8³ bricks unless noted. The report has the details.

1. **Both accelerations are lossless.** `skipping` and `adaptive` keep the fixed-step sample positions and leave out only samples that are transparent or that repeat a uniform brick's value. The opacity of the one sample that replaces a uniform run is corrected exactly, as `1 - (1 - α)^(length)`.
   - Across 24 random views in both modes, the largest RGB difference from `fixed_step` is 0 on the CPU and 3.6e-7 on the GPU.
   - Synthetic tests with one-voxel pore channels and pores on brick corners show no lost pixel.
   - A solid cube matches the closed-form opacity to within 2e-8 on the CPU and 5e-7 on the GPU.
2. **Big cuts in sample count.**
   - In rock mode, `skipping` takes 5% fewer samples than `fixed_step` and `adaptive` takes 50% fewer.
   - In pore mode, `skipping` takes 54% fewer and `adaptive` 59% fewer.
   - Only 5.0% of bricks are pure pore, 53.8% are pure rock and 41.2% are mixed, at a porosity of 21.0%.
3. **The CPU gets faster only once the brick table is cached.**
   - As shipped, `render_view` recomputes the brick min/max every frame. That takes 295 ms at 256³ and 7.4 s at 512³, and it cancels the gain.
   - With the brick table computed once, `adaptive` is 1.13 to 1.21 times as fast as `fixed_step` on the CPU.
4. **The GPU gets slower despite fewer samples.**
   - Both accelerations run at 0.52 to 0.99 times the speed of `fixed_step` in every configuration and every brick size.
   - The likely reasons:
     - Every step reads the brick texture, so texture reads do not go down.
     - Rays in a SIMD group take different branches.
     - Fixed overheads, including read-back, dominate.
   - The GPU still renders a 512 × 512 view in 9.5 to 16.5 ms.
5. **Brick size and volume size.**
   - With 4³ bricks, `adaptive` needs only 24 to 45% of the samples, but GPU time does not improve.
   - With 32³ bricks almost every brick is mixed, so there is nothing to skip.
   - On the GPU, a 512³ crop renders in under 20 ms with every method.

## Repository layout

```text
src/
  dataset.py          Validate the raw scan and save the 256³ centre crop
  renderer.py         Camera, ray-box test and the three methods on the CPU (NumPy)
  opengl_renderer.py  OpenGL context, 3D textures and the render call for the GPU
  ray_march.frag      GLSL fragment shader with the three methods
  viewer.py           Interactive Matplotlib viewer
  main.py             Command line: render, compare, open the viewer
  benchmark.py        Repeated timing of the three methods (CSV output)
  experiments.py      Correctness tests, brick and crop sweeps, renders and plots for the report
data/                 Dataset instructions and metadata (the scan itself is not in Git)
results/              CSV files and figures produced by the commands below
paper/                LaTeX source of the report (ACM acmtog template) and report.pdf
```

## 1. Set up Python

Python 3.10 or newer is required. We used Python 3.15.2. Run all commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` installs NumPy, Matplotlib and ModernGL. The GPU backend needs a system OpenGL 3.3 driver. The CPU backend works without one.

## 2. Get the dataset

Follow [data/README.md](data/README.md) to download `bentheimer.raw` (1,000,000,000 bytes) from the Digital Porous Media Portal (DRP-11, DOI [10.17612/P77P49](https://doi.org/10.17612/P77P49)) into `data/`, and create `data/bentheimer.json`. Then create and check the 256³ crop:

```bash
python src/main.py
```

Expected output:

```text
Volume shape (z, y, x): (256, 256, 256)
Data type: uint8
```

The crop is saved as `data/bentheimer_256.npy`. The scaling experiment (step 5) also reads `data/bentheimer.raw` directly to cut 128³ and 512³ crops.

## 3. Try the viewer

```bash
python src/main.py --backend opengl --interactive
python src/main.py --interactive
```

Use the sliders to orbit, tilt, zoom and change the opacity. The radio buttons switch between the three methods and between rock and pores. The status line shows the number of volume samples and the render time. Without `--backend opengl` the viewer uses the slower CPU renderer.

## 4. Quick check of the main result

```bash
python src/main.py --compare
python src/main.py --backend opengl --compare
```

This renders the default view at 256 × 256 with each method and prints the time, the number of volume samples, and the largest RGB difference from `fixed_step`. Each method runs only once, so the first one also includes warm-up. Use the benchmark in step 5 for timing. Our output on an Apple M1:

```text
fixed_step 0.639 s CPU | 5,610,096 samples | max RGB error 0
skipping   1.015 s CPU | 5,328,068 samples | max RGB error 0
adaptive   0.822 s CPU | 2,902,839 samples | max RGB error 0

OpenGL renderer: Apple M1
fixed_step 0.013 s OpenGL | 5,610,096 samples | max RGB error 0
skipping   0.009 s OpenGL | 5,328,082 samples | max RGB error 0
adaptive   0.006 s OpenGL | 2,902,537 samples | max RGB error 3.9e-07
```

The sample counts and errors should match closely on any machine. The GPU counts can differ from the CPU counts by up to about 0.2% because the GPU computes brick exits in single precision. Times depend on the hardware.

## 5. Reproduce every result in the report

Close other heavy programs before timing. The commands write to `results/` and overwrite earlier output. Approximate run times on an Apple M1 are given in brackets.

```bash
# Correctness and work reduction
python src/experiments.py stats        # results/brick_stats.csv              [<1 s]
python src/experiments.py synthetic    # results/synthetic.csv                [5 s]
python src/experiments.py views        # results/views.csv                    [2 min]
python src/experiments.py renders      # results/figures/render_*.png, sample_maps.pdf [5 s]

# Timing
python src/benchmark.py --backend cpu --sizes 128 256 --views default steep --reps 15 --csv results/benchmark_cpu.csv
python src/benchmark.py --backend opengl --sizes 128 256 512 1024 --views default steep --reps 30 --csv results/benchmark_opengl.csv
python src/experiments.py bricks       # results/brick_sweep.csv              [1 min]
python src/experiments.py scaling      # results/scaling.csv (needs bentheimer.raw) [2 min]
python src/experiments.py cpu_cached   # results/cpu_cached.csv (needs bentheimer.raw) [3 min]

# Figures from the CSV files
python src/experiments.py plots        # results/figures/speedup.pdf, brick_sweep.pdf, scaling.pdf
```

`python src/experiments.py all` runs every `experiments.py` step in order, but not `benchmark.py`.

Where each result in the report comes from:

| Report item | Command | Output |
|---|---|---|
| Teaser figure (renders) | `experiments.py renders` | `results/figures/render_{rock,pores}_{default,steep}.png` |
| Opacity figure | `experiments.py renders` | `results/figures/render_pores_opacity_*.png` |
| Sample-map figure | `experiments.py renders` | `results/figures/sample_maps.pdf` |
| Correctness table | `experiments.py synthetic`, `views` | `results/synthetic.csv`, `results/views.csv` |
| Brick occupancy table | `experiments.py stats` | `results/brick_stats.csv` |
| Timing table and speed-up figure | `benchmark.py` (both commands), `experiments.py cpu_cached`, `plots` | `results/benchmark_{cpu,opengl}.csv`, `results/cpu_cached.csv`, `results/figures/speedup.pdf` |
| Brick-size figure | `experiments.py bricks`, `plots` | `results/brick_sweep.csv`, `results/figures/brick_sweep.pdf` |
| Crop-size figure | `experiments.py scaling`, `cpu_cached`, `plots` | `results/scaling.csv`, `results/cpu_cached.csv`, `results/figures/scaling.pdf` |

How the measurements are taken:

- Times are wall-clock medians from `time.perf_counter` after warm-up runs. `benchmark.py` runs the three methods in a random order in each repetition (seed 0).
- GPU times include the draw call and the read-back of the image into NumPy, not the one-time upload of the volume and brick textures. They are not GPU timer queries.
- CPU times from `benchmark.py` and `experiments.py scaling` include the camera setup and the brick min/max computation, which `render_view` repeats on every call for `skipping` and `adaptive`. `experiments.py cpu_cached` replaces `renderer._brick_bounds` with a cached result to time the marching alone.
- The GPU writes each pixel's sample count to the alpha channel of the framebuffer. `RenderResult.sample_map` returns it, and the sample maps are drawn from it.
- `experiments.py bricks` changes the brick size by setting the `BRICK_SIZE` constant of `renderer.py` and `opengl_renderer.py` before the textures are built.

Our results were measured on a MacBook with an Apple M1 (8-core CPU, 7-core GPU), macOS 14.2, Python 3.15.2, NumPy 2.5.5, Matplotlib 3.11.2 and ModernGL 5.13.0. The CSV files in `results/` are the ones used in the report.

## 6. Build the report

The report uses the ACM `acmart` class with the `acmtog` format. `acmart.cls` and `ACM-Reference-Format.bst` are copied into `paper/`, so a TeX Live installation with the `acmart` dependencies (`collection-publishers`, `collection-fontsrecommended` and `collection-latexextra`) is enough.

```bash
cd paper && latexmk -pdf report.tex
```

The figures are read from `results/figures/`.

## Render other output

```bash
python src/main.py --view --output bentheimer_angled.png
python src/main.py --backend opengl --method adaptive --material pores --output pores.png
```

`--method` selects `fixed_step`, `skipping` or `adaptive`, and `--material` selects `rock` or `pores`. PNG exports use 256 × 256 pixels.

To render another rock, pass a segmented NumPy volume with `--volume`. The array must be a nonempty 3D `uint8` array in `(z, y, x)` order with `0` for pores and `255` for solid rock.

```bash
python src/main.py --volume data/other_rock.npy --backend opengl --interactive
```

If you have a boolean mask with `True` for solid rock, save it with `np.save("data/other_rock.npy", rock_mask.astype(np.uint8) * 255)`. Grayscale scans need segmentation first. Use equal voxel spacing on all three axes to keep the physical proportions.

## Attribution

- Dataset: Bagus Putra Muljadi (2015), [Bentheimer Sandstone](https://doi.org/10.17612/P77P49), Digital Porous Media Portal, licensed under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/).
- Libraries: NumPy, Matplotlib and ModernGL. The rendering methods, the shader, the viewer and the evaluation code are our own.
- Report template: ACM `acmart` (acmtog format), from CTAN.
- An AI assistant (Claude) helped write the evaluation scripts and draft the report and this README.
