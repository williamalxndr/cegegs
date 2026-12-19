"""Compare ray marching methods across fixed camera views and material modes."""

import argparse
from collections.abc import Callable
from contextlib import nullcontext
import csv
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import get_args

import numpy as np

if __package__:
    from .dataset import bentheimer_crop_path, load_segmented_volume
    from .opengl_renderer import opengl_renderer
    from .renderer import BRICK_SIZE, Camera, Material, RenderMethod, RenderResult, _brick_bounds, render_view
else:
    from dataset import bentheimer_crop_path, load_segmented_volume
    from opengl_renderer import opengl_renderer
    from renderer import BRICK_SIZE, Camera, Material, RenderMethod, RenderResult, _brick_bounds, render_view


VIEWS = ((0, 0), (35, 25), (70, -20))
METHODS = get_args(RenderMethod)
OPACITY = 0.10


def measure_view(
    draw: Callable[..., RenderResult],
    camera: Camera,
    material: Material,
    warmup: int,
    runs: int,
) -> tuple[dict[RenderMethod, float], dict[RenderMethod, RenderResult]]:
    """Warm up each method and rotate their order between timed rounds."""
    draw = partial(draw, camera=camera, material=material, opacity=OPACITY)
    for _ in range(warmup):
        for method in METHODS:
            draw(method=method)

    timings: dict[RenderMethod, list[float]] = {method: [] for method in METHODS}
    results: dict[RenderMethod, RenderResult] = {}
    for run in range(runs):
        offset = run % len(METHODS)
        for method in METHODS[offset:] + METHODS[:offset]:
            start = perf_counter_ns()
            results[method] = draw(method=method)
            timings[method].append((perf_counter_ns() - start) / 1_000_000)

    return {method: median(values) for method, values in timings.items()}, results


def save_images(directory: Path, name: str, method: RenderMethod, image, difference) -> None:
    from matplotlib.image import imsave

    imsave(directory / f"{name}_{method}.png", image)
    if method != "fixed_step":
        imsave(
            directory / f"{name}_{method}_error.png", difference.max(axis=-1),
            cmap="magma", vmin=0, vmax=1 / 255,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume", type=Path, help="Segmented .npy volume (default: Bentheimer crop)")
    parser.add_argument("--backend", choices=("cpu", "opengl"), default="opengl")
    parser.add_argument("--size", type=int, default=256, help="Image width and height in pixels (default: 256)")
    parser.add_argument("--warmup", type=int, default=5, help="Warm-up renders per configuration (default: 5)")
    parser.add_argument("--runs", type=int, default=20, help="Timed renders per configuration (default: 20)")
    parser.add_argument("--output", type=Path, help="Write summary results to this CSV file")
    parser.add_argument("--images", type=Path, help="Write matched renders and RGB error maps to this directory")
    args = parser.parse_args()
    if args.size < 1 or args.warmup < 0 or args.runs < 1:
        parser.error("--size and --runs must be positive and --warmup must be nonnegative")
    if args.output is not None and args.output.suffix.lower() != ".csv":
        parser.error("--output requires a .csv file")

    try:
        path = args.volume or bentheimer_crop_path()
        volume = load_segmented_volume(path)
        if args.images is not None:
            args.images.mkdir(parents=True, exist_ok=True)

        minima, maxima = _brick_bounds(volume)
        rock = int(np.count_nonzero(minima == 255))
        pores = int(np.count_nonzero(maxima == 0))
        mixed = minima.size - rock - pores
        print(f"Volume: {path} | (z, y, x) = {volume.shape}")
        print(f"{BRICK_SIZE}^3 bricks: {rock:,} rock, {pores:,} pore, {mixed:,} mixed")

        renderer = (
            opengl_renderer(volume) if args.backend == "opengl"
            else nullcontext((partial(render_view, volume), "NumPy CPU"))
        )
        rows = []
        with renderer as (draw, device):
            print(f"Renderer: {device}")
            print(f"{args.size}x{args.size}, {args.warmup} warm-ups and {args.runs} timed renders per configuration")
            for yaw, pitch in VIEWS:
                camera = Camera(yaw=yaw, pitch=pitch, size=args.size)
                for material in get_args(Material):
                    times, results = measure_view(draw, camera, material, args.warmup, args.runs)
                    reference = results["fixed_step"].image
                    print(f"\nyaw={yaw:>3}, pitch={pitch:>3}, material={material}")
                    for method in METHODS:
                        result = results[method]
                        difference = np.abs(result.image - reference)
                        error = float(difference.max())
                        speedup = times["skipping"] / times[method]
                        print(
                            f"  {method:12s} {times[method]:9.3f} ms | {result.samples:>12,} samples"
                            f" | max RGB error {error:.3g}"
                        )
                        rows.append({
                            "volume": str(path), "shape_zyx": "x".join(map(str, volume.shape)),
                            "backend": args.backend, "renderer": device, "image_size": args.size,
                            "yaw": yaw, "pitch": pitch, "zoom": camera.zoom, "opacity": OPACITY,
                            "material": material, "method": method, "warmup": args.warmup, "runs": args.runs,
                            "median_ms": times[method], "speedup_vs_skipping": speedup,
                            "speedup_vs_adaptive": times["adaptive"] / times[method],
                            "samples": result.samples, "max_rgb_error_vs_fixed_step": error,
                            "brick_size": BRICK_SIZE, "rock_bricks": rock, "pore_bricks": pores,
                            "mixed_bricks": mixed,
                        })
                        if args.images is not None:
                            save_images(
                                args.images, f"yaw{yaw}_pitch{pitch}_{material}",
                                method, result.image, difference,
                            )
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(f"\nSaved {len(rows)} rows to {args.output}")
        if args.images is not None:
            print(f"Saved images to {args.images}")
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"Benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
