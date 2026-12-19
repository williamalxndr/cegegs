"""Benchmark the three ray marching methods over repeated runs."""

import argparse
import csv
import statistics
import sys
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import get_args

import numpy as np

if __package__:
    from .renderer import Camera, Material, RenderMethod, render_view
else:
    from renderer import Camera, Material, RenderMethod, render_view

METHODS = get_args(RenderMethod)
MATERIALS = get_args(Material)


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = int(np.floor(index))
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def _stats(times: list[float]) -> dict[str, float]:
    return {
        "n": len(times),
        "min_ms": min(times) * 1000,
        "p05_ms": _percentile(times, 0.05) * 1000,
        "median_ms": statistics.median(times) * 1000,
        "mean_ms": statistics.fmean(times) * 1000,
        "std_ms": statistics.stdev(times) * 1000 if len(times) > 1 else 0.0,
        "p95_ms": _percentile(times, 0.95) * 1000,
        "max_ms": max(times) * 1000,
    }


def _benchmark_config(
    draw_view,
    methods: list[str],
    *,
    material: str,
    camera: Camera,
    reps: int,
    rng: np.random.Generator,
) -> dict[str, dict]:
    # Warm up every method once so shader compilation, framebuffer allocation,
    # and cache page-in are excluded from the measured samples.
    for method in methods:
        draw_view(camera=camera, method=method, material=material)

    samples_by_method: dict[str, int] = {}
    times: dict[str, list[float]] = {method: [] for method in methods}
    for _ in range(reps):
        for method in rng.permutation(methods):
            start = perf_counter()
            result = draw_view(camera=camera, method=method, material=material)
            times[method].append(perf_counter() - start)
            samples_by_method[method] = result.samples

    # Compute image error once outside the timed loop.
    reference = draw_view(camera=camera, method="fixed_step", material=material).image
    rows: dict[str, dict] = {}
    for method in methods:
        result = draw_view(camera=camera, method=method, material=material)
        row = _stats(times[method])
        row["samples"] = samples_by_method[method]
        row["max_error"] = float(np.max(np.abs(result.image - reference)))
        rows[method] = row
    reference_median = rows["fixed_step"]["median_ms"] if "fixed_step" in rows else None
    for method, row in rows.items():
        row["vs_fixed"] = (
            reference_median / row["median_ms"] if reference_median else float("nan")
        )
    return rows


def _print_table(records: list[dict], backend: str) -> None:
    print(f"\nBackend: {backend}")
    print(
        f"{'size':>5} {'material':<7} {'view':<7} {'method':<10} {'n':>3} "
        f"{'median':>9} {'mean':>9} {'std':>8} {'p05':>8} {'p95':>8} "
        f"{'min':>8} {'max':>8} {'samples':>11} {'err':>8} {'vs fixed':>8}"
    )
    for record in records:
        row = record["stats"]
        print(
            f"{record['size']:>5} {record['material']:<7} {record['view']:<7} {record['method']:<10} "
            f"{row['n']:>3} {row['median_ms']:>8.3f}ms {row['mean_ms']:>8.3f}ms "
            f"{row['std_ms']:>7.3f}ms {row['p05_ms']:>7.3f}ms {row['p95_ms']:>7.3f}ms "
            f"{row['min_ms']:>7.3f}ms {row['max_ms']:>7.3f}ms "
            f"{row['samples']:>11,} {row['max_error']:>8.2g} {row['vs_fixed']:>7.2f}x"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume", type=Path, default=Path("data/bentheimer_256.npy"))
    parser.add_argument("--backend", choices=("cpu", "opengl", "both"), default="both")
    parser.add_argument("--reps", type=int, default=15, help="Measured runs per config")
    parser.add_argument("--sizes", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--materials", nargs="+", choices=MATERIALS, default=list(MATERIALS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--views", nargs="+", choices=("default", "steep"), default=["default"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", type=Path, help="Write the summary table to a CSV file")
    args = parser.parse_args()

    if args.reps < 2:
        parser.error("--reps must be at least 2 to estimate variance")

    volume = np.load(args.volume)
    views = {
        "default": Camera(),
        "steep": Camera(yaw=-70, pitch=60, zoom=1.6),
    }
    rng = np.random.default_rng(args.seed)
    records: list[dict] = []

    def run(backend: str, draw_view_for) -> None:
        for size in args.sizes:
            for material in args.materials:
                for view_name in args.views:
                    camera = Camera(
                        yaw=views[view_name].yaw,
                        pitch=views[view_name].pitch,
                        zoom=views[view_name].zoom,
                        size=size,
                    )
                    draw_view = draw_view_for(camera.size)
                    rows = _benchmark_config(
                        draw_view, args.methods, material=material,
                        camera=camera, reps=args.reps, rng=rng,
                    )
                    for method in args.methods:
                        records.append({
                            "backend": backend, "size": size, "material": material,
                            "view": view_name, "method": method, "stats": rows[method],
                        })
        _print_table([r for r in records if r["backend"] == backend], backend)

    if args.backend in ("cpu", "both"):
        run("cpu", lambda size: partial(render_view, volume))

    if args.backend in ("opengl", "both"):
        if __package__:
            from .opengl_renderer import opengl_renderer
        else:
            from opengl_renderer import opengl_renderer

        try:
            with opengl_renderer(volume) as (draw_view, device):
                print(f"OpenGL device: {device}")
                run("opengl", lambda size: draw_view)
        except (RuntimeError, ValueError) as exc:
            print(f"OpenGL unavailable: {exc}", file=sys.stderr)
            if args.backend == "opengl":
                raise SystemExit(1) from exc

    if args.csv is not None:
        fields = [
            "backend", "size", "material", "view", "method", "n",
            "min_ms", "p05_ms", "median_ms", "mean_ms", "std_ms", "p95_ms", "max_ms",
            "samples", "max_error", "vs_fixed",
        ]
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for record in records:
                flat = {
                    "backend": record["backend"], "size": record["size"],
                    "material": record["material"], "view": record["view"],
                    "method": record["method"],
                }
                flat.update({key: record["stats"][key] for key in fields[5:]})
                writer.writerow(flat)
        print(f"\nWrote {len(records)} rows to {args.csv}")


if __name__ == "__main__":
    main()
