"""Inspect or render a rock volume."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import get_args

if __package__:
    from .dataset import bentheimer_crop_path, load_crop, load_segmented_volume
    from .renderer import Camera, Material, RenderMethod, render, render_view
else:
    from dataset import bentheimer_crop_path, load_crop, load_segmented_volume
    from renderer import Camera, Material, RenderMethod, render, render_view


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--volume", type=Path,
        help="Load a segmented .npy volume instead of the default Bentheimer crop",
    )
    parser.add_argument(
        "--method",
        choices=get_args(RenderMethod),
        default="fixed_step",
        help="Ray marching method (default: fixed_step)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Save the rendered image to this path, for example bentheimer.png",
    )
    parser.add_argument("--view", action="store_true", help="Save an angled view with --output")
    parser.add_argument("--interactive", action="store_true", help="Open the orbit viewer")
    parser.add_argument("--compare", action="store_true", help="Compare the three methods at the same angle")
    parser.add_argument("--material", choices=get_args(Material), default="rock")
    parser.add_argument(
        "--backend", choices=("cpu", "opengl"), default="cpu",
        help="Rendering backend (default: cpu)",
    )
    args = parser.parse_args()
    if args.view and args.output is None:
        parser.error("--view requires --output")

    try:
        if args.volume is None:
            volume = load_crop(bentheimer_crop_path())
        else:
            volume = load_segmented_volume(args.volume)
    except (OSError, ValueError, KeyError) as exc:
        source = args.volume or "Bentheimer crop"
        parser.error(f"Could not load {source}: {exc}")

    print(f"Volume shape (z, y, x): {volume.shape}")
    print(f"Data type: {volume.dtype}")

    if args.backend == "opengl" and (args.output or args.compare or args.interactive):
        if __package__:
            from .opengl_renderer import opengl_renderer
        else:
            from opengl_renderer import opengl_renderer

        try:
            with opengl_renderer(volume) as (draw_view, device):
                print(f"OpenGL renderer: {device}")
                _render_outputs(args, volume, draw_view, "OpenGL")
        except (RuntimeError, ValueError) as exc:
            parser.exit(1, f"{exc}\n")
    else:
        _render_outputs(args, volume, partial(render_view, volume), "CPU")


def _render_outputs(args, volume, draw_view, backend: str) -> None:
    if args.output is not None:
        from matplotlib.image import imsave

        if args.volume is not None or args.view or args.compare or args.interactive or args.backend == "opengl":
            image = draw_view(method=args.method, material=args.material).image
        else:
            image = render(volume, method=args.method)
        imsave(args.output, image)
        print(f"Saved {args.method} render to {args.output}")

    if args.compare:
        import numpy as np

        reference = None
        for method in get_args(RenderMethod):
            start = perf_counter()
            result = draw_view(method=method, material=args.material)
            elapsed = perf_counter() - start
            if reference is None:
                reference = result.image
            error = float(np.max(np.abs(result.image - reference)))
            print(
                f"{method:10s} {elapsed:.3f} s {backend} | "
                f"{result.samples:,} samples | max RGB error {error:.2g}"
            )

    if args.interactive:
        if __package__:
            from .viewer import show_viewer
        else:
            from viewer import show_viewer

        show_viewer(
            volume, camera=Camera(size=128), method=args.method, material=args.material,
            draw_view=draw_view, backend=backend,
        )


if __name__ == "__main__":
    main()
