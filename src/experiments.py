"""Experiments and figures for the report.

Each subcommand writes CSV files and figures to ``results/``:

    python src/experiments.py stats       # porosity and brick classes per brick size
    python src/experiments.py synthetic   # correctness tests on synthetic volumes
    python src/experiments.py views       # equivalence of the methods over random camera poses
    python src/experiments.py bricks      # brick-size sweep (OpenGL timing, sample counts)
    python src/experiments.py scaling     # 128^3, 256^3 and 512^3 crops of the raw volume
    python src/experiments.py cpu_cached  # CPU timing with the brick min/max computed once
    python src/experiments.py renders     # renders and per-pixel sample maps (OpenGL)
    python src/experiments.py plots       # figures from the CSV files above and benchmark CSVs
    python src/experiments.py all         # everything above, in order

The OpenGL timings are wall-clock times of one draw plus the read-back of the image
(``perf_counter`` around the render call), after warm-up runs. They are not GPU timer
queries.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from time import perf_counter
from typing import get_args

import numpy as np

import opengl_renderer as gl_module
import renderer as cpu_module
from renderer import Camera, Material, RenderMethod, render_view

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
METHODS = get_args(RenderMethod)
MATERIALS = get_args(Material)
METHOD_LABELS = {"fixed_step": "Fixed step", "skipping": "Skipping", "adaptive": "Adaptive"}
# Categorical slots 1-3 of the reference palette (validated for all pairs in light mode).
METHOD_COLORS = {"fixed_step": "#257de0", "skipping": "#f47230", "adaptive": "#00b894"}
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
SEQUENTIAL = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
VIEWS = {"default": Camera(), "steep": Camera(yaw=-70, pitch=60, zoom=1.6)}


# ---------------------------------------------------------------------------
# Helpers


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path.relative_to(ROOT)}")


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _set_brick_size(size: int) -> None:
    """Change the brick size used by both backends (a module constant in the renderer)."""
    cpu_module.BRICK_SIZE = size
    gl_module.BRICK_SIZE = size


def _time(draw, reps: int, warmup: int = 5, **kwargs) -> tuple[list[float], object]:
    for _ in range(warmup):
        result = draw(**kwargs)
    times = []
    for _ in range(reps):
        start = perf_counter()
        result = draw(**kwargs)
        times.append(perf_counter() - start)
    return times, result


def _p95(values: list[float]) -> float:
    return float(np.percentile(values, 95))


def _center_crop(size: int) -> np.ndarray:
    """Return a centered size^3 crop of data/bentheimer.raw."""
    metadata = json.loads((DATA / "bentheimer.json").read_text(encoding="utf-8"))
    shape = tuple(metadata["shape"])
    raw = np.memmap(DATA / metadata["file"], dtype=np.uint8, mode="r", shape=shape)
    start = [(n - size) // 2 for n in shape]
    return np.array(raw[tuple(slice(s, s + size) for s in start)])


def _bentheimer() -> np.ndarray:
    return np.load(DATA / "bentheimer_256.npy")


def _brick_classes(volume: np.ndarray, brick: int) -> dict[str, float]:
    _set_brick_size(brick)
    minima, maxima = cpu_module._brick_bounds(volume)
    _set_brick_size(8)
    total = minima.size
    all_pore = float(np.mean(maxima == 0))
    all_rock = float(np.mean(minima == 255))
    return {"all_pore": all_pore, "all_rock": all_rock, "mixed": 1 - all_pore - all_rock, "bricks": total}


# ---------------------------------------------------------------------------
# Experiments


def run_stats() -> None:
    """Porosity and brick classification of the 256^3 crop."""
    volume = _bentheimer()
    porosity = float(np.mean(volume == 0))
    rows = []
    for brick in (4, 8, 16, 32):
        classes = _brick_classes(volume, brick)
        rows.append({"brick_size": brick, "porosity": porosity, **classes})
    _write_csv(RESULTS / "brick_stats.csv", rows)


def _synthetic_volumes() -> dict[str, np.ndarray]:
    n = 64
    volumes = {}
    volumes["empty_pores"] = np.zeros((n, n, n), np.uint8)
    volumes["solid_rock"] = np.full((n, n, n), 255, np.uint8)
    slab = np.full((n, n, n), 0, np.uint8)
    slab[24:40] = 255  # a 16-voxel rock slab perpendicular to z
    volumes["rock_slab"] = slab

    # Thin pore channels (1 voxel wide) in solid rock at brick boundaries and inside bricks.
    thin = np.full((n, n, n), 255, np.uint8)
    for offset in (7, 8, 21, 40):
        thin[offset, offset, :] = 0       # along x
        thin[:, offset + 3, offset] = 0   # along z
    idx = np.arange(n)
    thin[idx, idx, (idx + 5) % n] = 0     # diagonal channel
    rng = np.random.default_rng(0)
    points = rng.integers(0, n, size=(40, 3))
    thin[tuple(points.T)] = 0             # isolated single-voxel pores
    corners = np.array([[8, 8, 8], [15, 16, 23], [31, 32, 47], [63, 0, 63], [0, 63, 0]])
    thin[tuple(corners.T)] = 0            # pores on brick corners and volume edges
    volumes["thin_pores"] = thin
    return volumes


def run_synthetic() -> None:
    """Analytic and cross-method checks on small synthetic volumes."""
    rows = []
    # 1. Closed form for a homogeneous ray: along +z through 64 rock voxels.
    opacity = 0.02
    camera = Camera(yaw=0, pitch=0, zoom=1, size=65)
    volume = _synthetic_volumes()["solid_rock"]
    length = volume.shape[0]
    depth_cue = 0.45 + 0.55 * np.exp(-0.5 / (length * 0.20))
    expected = (1 - (1 - opacity) ** length) * 0.90 * depth_cue * cpu_module.ROCK_COLOR
    with gl_module.opengl_renderer(volume) as (gl_draw, _device):
        for backend, draw in (("cpu", lambda **k: render_view(volume, **k)), ("opengl", gl_draw)):
            for method in METHODS:
                result = draw(camera=camera, method=method, material="rock", opacity=opacity)
                centre = result.image[camera.size // 2, camera.size // 2]
                rows.append({
                    "test": "closed_form_solid_rock", "backend": backend, "method": method,
                    "material": "rock", "max_error": float(np.max(np.abs(centre - expected))),
                    "samples": result.samples, "nonzero_pixels": int(np.count_nonzero(result.image.max(-1))),
                    "mask_mismatch": 0,
                })

    # 2. Cross-method agreement on synthetic volumes, two views, both materials.
    for name, volume in _synthetic_volumes().items():
        with gl_module.opengl_renderer(volume) as (gl_draw, _device):
            for backend, draw in (("cpu", lambda **k: render_view(volume, **k)), ("opengl", gl_draw)):
                for material in MATERIALS:
                    for view in VIEWS.values():
                        camera = Camera(yaw=view.yaw, pitch=view.pitch, zoom=view.zoom, size=128)
                        reference = draw(camera=camera, method="fixed_step", material=material)
                        ref_mask = reference.image.max(-1) > 0
                        for method in METHODS:
                            result = draw(camera=camera, method=method, material=material)
                            mask = result.image.max(-1) > 0
                            rows.append({
                                "test": name, "backend": backend, "method": method, "material": material,
                                "max_error": float(np.max(np.abs(result.image - reference.image))),
                                "samples": result.samples,
                                "nonzero_pixels": int(mask.sum()),
                                "mask_mismatch": int(np.sum(mask != ref_mask)),
                            })
    _write_csv(RESULTS / "synthetic.csv", rows)


def run_views(poses: int = 24) -> None:
    """Compare the three methods over random camera poses on the Bentheimer crop."""
    volume = _bentheimer()
    rng = np.random.default_rng(1)
    cameras = [
        Camera(yaw=float(y), pitch=float(p), zoom=float(z), size=128)
        for y, p, z in zip(rng.uniform(-180, 180, poses), rng.uniform(-85, 85, poses), rng.uniform(0.7, 2.5, poses))
    ]
    rows = []
    with gl_module.opengl_renderer(volume) as (gl_draw, _device):
        for backend, draw in (("cpu", lambda **k: render_view(volume, **k)), ("opengl", gl_draw)):
            for material in MATERIALS:
                for pose, camera in enumerate(cameras):
                    reference = draw(camera=camera, method="fixed_step", material=material)
                    for method in METHODS:
                        result = draw(camera=camera, method=method, material=material)
                        rows.append({
                            "backend": backend, "material": material, "pose": pose,
                            "yaw": camera.yaw, "pitch": camera.pitch, "zoom": camera.zoom, "method": method,
                            "samples": result.samples,
                            "max_error": float(np.max(np.abs(result.image - reference.image))),
                        })
    _write_csv(RESULTS / "views.csv", rows)


def run_bricks(reps: int = 30, size: int = 512) -> None:
    """Brick-size sweep with the OpenGL backend at the default and steep views."""
    volume = _bentheimer()
    rows = []
    for brick in (4, 8, 16, 32):
        _set_brick_size(brick)
        with gl_module.opengl_renderer(volume) as (draw, device):
            for material in MATERIALS:
                for view_name, view in VIEWS.items():
                    camera = Camera(yaw=view.yaw, pitch=view.pitch, zoom=view.zoom, size=size)
                    for method in METHODS:
                        times, result = _time(draw, reps, camera=camera, method=method, material=material)
                        rows.append({
                            "brick_size": brick, "material": material, "view": view_name, "method": method,
                            "image_size": size, "device": device, "reps": reps,
                            "median_ms": statistics.median(times) * 1000, "p95_ms": _p95(times) * 1000,
                            "samples": result.samples,
                        })
    _set_brick_size(8)
    _write_csv(RESULTS / "brick_sweep.csv", rows)


def run_scaling(gl_reps: int = 30, cpu_reps: int = 5, size: int = 256) -> None:
    """Render nested centered crops of the raw volume."""
    rows = []
    for edge in (128, 256, 512):
        volume = _center_crop(edge)
        start = perf_counter()
        cpu_module._brick_bounds(volume)
        brick_ms = (perf_counter() - start) * 1000
        porosity = float(np.mean(volume == 0))
        with gl_module.opengl_renderer(volume) as (gl_draw, device):
            for backend, draw, reps in (
                ("opengl", gl_draw, gl_reps),
                ("cpu", lambda **k: render_view(volume, **k), cpu_reps),
            ):
                for method in METHODS:
                    times, result = _time(
                        draw, reps, warmup=1 if backend == "cpu" else 5,
                        camera=Camera(size=size), method=method, material="rock",
                    )
                    rows.append({
                        "crop": edge, "porosity": porosity, "brick_bounds_ms": brick_ms,
                        "backend": backend, "method": method, "image_size": size, "reps": reps,
                        "median_ms": statistics.median(times) * 1000, "p95_ms": _p95(times) * 1000,
                        "samples": result.samples,
                    })
                    print(f"crop {edge} {backend} {method} {rows[-1]['median_ms']:.1f} ms")
    _write_csv(RESULTS / "scaling.csv", rows)


def run_cpu_cached(reps: int = 10, size: int = 256) -> None:
    """CPU timing with the brick bounds computed once per volume, as the GPU backend does.

    ``render_view`` recomputes the brick min/max on every call. Here ``_brick_bounds`` is
    replaced by a cached result, so the times measure the marching alone.
    """
    original = cpu_module._brick_bounds
    rows = []
    configs = [(256, material, view) for material in MATERIALS for view in VIEWS]
    configs += [(128, "rock", "default"), (512, "rock", "default")]
    volumes = {256: _bentheimer()}
    try:
        for edge, material, view_name in configs:
            if edge not in volumes:
                volumes[edge] = _center_crop(edge)
            volume = volumes[edge]
            bounds = original(volume)
            cpu_module._brick_bounds = lambda _volume, bounds=bounds: bounds
            view = VIEWS[view_name]
            camera = Camera(yaw=view.yaw, pitch=view.pitch, zoom=view.zoom, size=size)
            for method in METHODS:
                times, result = _time(
                    lambda **k: render_view(volume, **k), reps, warmup=1,
                    camera=camera, method=method, material=material,
                )
                rows.append({
                    "crop": edge, "material": material, "view": view_name, "method": method,
                    "image_size": size, "reps": reps,
                    "median_ms": statistics.median(times) * 1000, "p95_ms": _p95(times) * 1000,
                    "samples": result.samples,
                })
                print(f"crop {edge} {material} {view_name} {method} {rows[-1]['median_ms']:.1f} ms")
    finally:
        cpu_module._brick_bounds = original
    _write_csv(RESULTS / "cpu_cached.csv", rows)


def run_renders(size: int = 512) -> None:
    """Save renders of both materials and per-pixel sample maps for the three methods."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.image import imsave

    FIGURES.mkdir(parents=True, exist_ok=True)
    volume = _bentheimer()
    maps: dict[tuple[str, str], np.ndarray] = {}
    with gl_module.opengl_renderer(volume) as (draw, _device):
        for view_name, view in VIEWS.items():
            camera = Camera(yaw=view.yaw, pitch=view.pitch, zoom=view.zoom, size=size)
            for material in MATERIALS:
                result = draw(camera=camera, method="adaptive", material=material)
                imsave(FIGURES / f"render_{material}_{view_name}.png", np.clip(result.image, 0, 1))
                for method in METHODS:
                    result = draw(camera=camera, method=method, material=material)
                    if view_name == "default":
                        maps[(material, method)] = result.sample_map
        # Opacity sweep for the pore view.
        for opacity in (0.05, 0.2, 0.6):
            result = draw(camera=Camera(size=size), method="adaptive", material="pores", opacity=opacity)
            imsave(FIGURES / f"render_pores_opacity_{opacity:.2f}.png", np.clip(result.image, 0, 1))

    cmap = LinearSegmentedColormap.from_list("blue_seq", SEQUENTIAL)
    vmax = max(float(m.max()) for m in maps.values())
    _style()
    figure, axes = plt.subplots(2, 3, figsize=(3.4, 2.75), constrained_layout=True)
    for row, material in enumerate(MATERIALS):
        for col, method in enumerate(METHODS):
            ax = axes[row, col]
            sample_map = maps[(material, method)]
            image = ax.imshow(sample_map, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
            mean = sample_map[sample_map > 0].mean() if np.any(sample_map > 0) else 0
            ax.set_title(f"{METHOD_LABELS[method]}\n{sample_map.sum() / 1e6:.1f} M, {mean:.0f}/ray",
                         fontsize=6, color=TEXT, pad=2)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(material.capitalize(), fontsize=7)
            for spine in ax.spines.values():
                spine.set_visible(False)
    bar = figure.colorbar(image, ax=axes, shrink=0.85, aspect=25)
    bar.set_label("Samples per pixel", fontsize=6)
    bar.ax.tick_params(labelsize=5.5)
    bar.outline.set_visible(False)
    figure.savefig(FIGURES / "sample_maps.pdf")
    figure.savefig(FIGURES / "sample_maps.png", dpi=200)
    plt.close(figure)
    print(f"Saved renders and sample maps to {FIGURES.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Plots


def _style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": TEXT_SECONDARY, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "pdf.fonttype": 42,
    })


def _bars(ax, groups: list[str], values: dict[str, list[float]], methods: list[str], ylabel: str) -> None:
    width = 0.8 / len(methods)
    x = np.arange(len(groups))
    for i, method in enumerate(methods):
        positions = x + (i - (len(methods) - 1) / 2) * width
        bars = ax.bar(positions, values[method], width * 0.92, color=METHOD_COLORS[method],
                      label=METHOD_LABELS[method], edgecolor="white", linewidth=0.8)
        for bar, value in zip(bars, values[method]):
            ax.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 1.5),
                        textcoords="offset points", ha="center", va="bottom", fontsize=5.5,
                        color=TEXT_SECONDARY)
    ax.set_xticks(x, groups)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)


def run_plots() -> None:
    import matplotlib.pyplot as plt

    _style()
    FIGURES.mkdir(parents=True, exist_ok=True)

    # Speed-up over fixed step: CPU with and without brick preprocessing, and GPU.
    groups = [(m, v) for m in MATERIALS for v in VIEWS]
    labels = [f"{m}\n{v}" for m, v in groups]
    panels = []
    for name, title, size in (
        ("benchmark_cpu.csv", "CPU, incl. brick min/max (256 px)", 256),
        ("cpu_cached.csv", "CPU, brick min/max cached (256 px)", 256),
        ("benchmark_opengl.csv", "GPU, OpenGL (512 px)", 512),
    ):
        path = RESULTS / name
        if not path.exists():
            continue
        rows = [r for r in _read_csv(path) if int(r.get("size") or r.get("image_size")) == size
                and int(r.get("crop", 256)) == 256]
        median = {(r["material"], r["view"], r["method"]): float(r["median_ms"]) for r in rows}
        values = {
            method: [median[(m, v, "fixed_step")] / median[(m, v, method)] for m, v in groups]
            for method in ("skipping", "adaptive")
        }
        panels.append((title, values))
    if panels:
        figure, axes = plt.subplots(1, len(panels), figsize=(7.0, 2.2), constrained_layout=True,
                                    sharey=True, squeeze=False)
        for ax, (title, values) in zip(axes[0], panels):
            _bars(ax, labels, values, ["skipping", "adaptive"], "Speed-up over fixed step (×)")
            ax.axhline(1.0, color=TEXT_SECONDARY, linewidth=0.8, linestyle="--")
            ax.set_title(title, loc="left")
            ax.set_ylim(0, 1.45)
        for ax in axes[0][1:]:
            ax.set_ylabel("")
        axes[0][0].legend(frameon=False, loc="upper left", ncols=2)
        figure.savefig(FIGURES / "speedup.pdf")
        figure.savefig(FIGURES / "speedup.png", dpi=200)
        plt.close(figure)

    # Brick-size sweep.
    path = RESULTS / "brick_sweep.csv"
    if path.exists():
        rows = [r for r in _read_csv(path) if r["view"] == "default"]
        figure, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), constrained_layout=True)
        sizes = sorted({int(r["brick_size"]) for r in rows})
        for ax, material in zip(axes[:2], MATERIALS):
            for method in METHODS:
                y = [float(next(r["median_ms"] for r in rows if int(r["brick_size"]) == b
                                and r["material"] == material and r["method"] == method)) for b in sizes]
                ax.plot(sizes, y, color=METHOD_COLORS[method], linewidth=2, marker="o", markersize=4,
                        label=METHOD_LABELS[method])
            ax.set_xscale("log", base=2)
            ax.set_xticks(sizes, [str(s) for s in sizes])
            ax.set_xlabel("Brick size (voxels)")
            ax.set_ylabel("Median frame time (ms)")
            ax.set_ylim(bottom=0)
            ax.set_title(f"GPU time, {material}", loc="left")
        for method in METHODS:
            for material, style in zip(MATERIALS, ("-", ":")):
                y = [int(next(r["samples"] for r in rows if int(r["brick_size"]) == b
                              and r["material"] == material and r["method"] == method)) / 1e6 for b in sizes]
                axes[2].plot(sizes, y, color=METHOD_COLORS[method], linewidth=2, linestyle=style, marker="o",
                             markersize=4)
        axes[2].set_xscale("log", base=2)
        axes[2].set_xticks(sizes, [str(s) for s in sizes])
        axes[2].set_xlabel("Brick size (voxels)")
        axes[2].set_ylabel("Samples (millions)")
        axes[2].set_ylim(bottom=0)
        axes[2].set_title("Samples (solid rock, dotted pores)", loc="left")
        axes[0].legend(frameon=False, loc="lower left")
        figure.savefig(FIGURES / "brick_sweep.pdf")
        figure.savefig(FIGURES / "brick_sweep.png", dpi=200)
        plt.close(figure)

    # Scaling with crop size (rock, default view, 256 px).
    path = RESULTS / "scaling.csv"
    if path.exists():
        rows = _read_csv(path)
        cached_path = RESULTS / "cpu_cached.csv"
        cached = [r for r in _read_csv(cached_path) if r["material"] == "rock" and r["view"] == "default"] \
            if cached_path.exists() else []
        crops = sorted({int(r["crop"]) for r in rows})
        figure, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), constrained_layout=True)
        for ax, backend in zip(axes, ("cpu", "opengl")):
            for method in METHODS:
                y = [float(next(r["median_ms"] for r in rows if int(r["crop"]) == c and r["backend"] == backend
                                and r["method"] == method)) for c in crops]
                style = ":" if backend == "cpu" and cached and method != "fixed_step" else "-"
                ax.plot(crops, y, color=METHOD_COLORS[method], linewidth=2, linestyle=style, marker="o",
                        markersize=4, label=METHOD_LABELS[method] if style == "-" else None)
                if backend == "cpu" and cached and method != "fixed_step":
                    yc = [float(next(r["median_ms"] for r in cached if int(r["crop"]) == c
                                     and r["method"] == method)) for c in crops]
                    ax.plot(crops, yc, color=METHOD_COLORS[method], linewidth=2, marker="o", markersize=4,
                            label=METHOD_LABELS[method])
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks(crops, [f"{c}³" for c in crops])
            ticks = [200, 500, 1000, 2000, 5000, 10000] if backend == "cpu" else [1, 2, 5, 10, 20, 50]
            ax.set_yticks(ticks, [f"{t:,}" for t in ticks])
            ax.minorticks_off()
            ax.set_xlabel("Crop size (voxels)")
            ax.set_ylabel("Median render time (ms, log)")
        axes[0].set_title("CPU (solid: bricks cached, dotted: incl. brick min/max)", loc="left")
        axes[1].set_title("GPU (OpenGL)", loc="left")
        axes[0].legend(frameon=False, loc="upper left")
        figure.savefig(FIGURES / "scaling.pdf")
        figure.savefig(FIGURES / "scaling.png", dpi=200)
        plt.close(figure)
    print(f"Saved plots to {FIGURES.relative_to(ROOT)}")


def main() -> None:
    commands = {
        "stats": run_stats, "synthetic": run_synthetic, "views": run_views, "bricks": run_bricks,
        "scaling": run_scaling, "cpu_cached": run_cpu_cached, "renders": run_renders, "plots": run_plots,
    }
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=[*commands, "all"])
    args = parser.parse_args()
    for name, command in commands.items():
        if args.command in (name, "all"):
            print(f"== {name}")
            command()


if __name__ == "__main__":
    main()
