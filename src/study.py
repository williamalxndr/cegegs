"""Reproduce the Digital Rock Explorer measurements from the repository root."""
import argparse
import csv
import json
import platform
from contextlib import contextmanager, ExitStack
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import moderngl
import numpy as np

from src import renderer
from src.dataset import bentheimer_crop_path, load_segmented_volume
from src.opengl_renderer import VERTEX_SHADER
from src.renderer import Camera, render_view, ROCK_COLOR, PORE_COLOR, _camera_basis, _brick_bounds

OUT = Path("results/study")
ANGLES = [(0, 0), (35, 25), (70, -20)]
MATERIALS = ["rock", "pores"]
METHODS = ["fixed_step", "skipping", "adaptive", "hierarchical"]
SEED = 20261220


@contextmanager
def table(name):
    """Publish complete CSV files only after a successful run."""
    path = OUT / (name + ".csv")
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = None

        def record(**row):
            nonlocal writer
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)

        yield record
    temp.replace(path)


def errors(image, reference):
    difference = np.abs(image - reference)
    visible = np.any(image > 0, axis=-1)
    expected = np.any(reference > 0, axis=-1)
    return dict(max_error=float(difference.max()), lost_pixels=int((expected & ~visible).sum()),
                added_pixels=int((visible & ~expected).sum()), reference_pixels=int(expected.sum()))


def cpu(volume):
    rng = np.random.default_rng(SEED)
    original = renderer._brick_bounds
    cached = {}
    with table("build") as write:
        for size in (8, 4):
            for rep in range(5):
                start = perf_counter_ns()
                bounds = original(volume, size)
                write(size=size, rep=rep, ms=(perf_counter_ns()-start)/1e6,
                      bytes=sum(a.nbytes for a in bounds))
                cached[size] = bounds

    def lookup(data, size=8):
        assert data is volume
        return cached[size]

    with table("cpu") as write:
        for yaw, pitch in ANGLES:
            for material in MATERIALS:
                print("CPU", yaw, pitch, material, flush=True)
                settings = dict(camera=Camera(yaw=yaw, pitch=pitch, size=128), material=material)
                reference = render_view(volume, **settings).image
                for rep in range(-1, 7):
                    trials = [(method, mode) for method in METHODS for mode in ("rebuild", "cached")
                              if method != "fixed_step" or mode == "rebuild"]
                    rng.shuffle(trials)
                    for method, mode in trials:
                        with patch.object(renderer, "_brick_bounds", lookup if mode == "cached" else original):
                            start = perf_counter_ns()
                            result = render_view(volume, method=method, **settings)
                            ms = (perf_counter_ns()-start)/1e6
                        if rep >= 0:
                            write(yaw=yaw, pitch=pitch, material=material, method=method,
                                  mode=mode, rep=rep, ms=ms, samples=result.samples,
                                  **errors(result.image, reference))


# Multiple adaptive configurations share the production shader and the same context.
CONFIG = {"fixed": (0, 8), "skip8": (1, 8), "flat8": (2, 8), "flat4": (2, 4),
          "hier": (3, 8), "flat16": (2, 16), "flat32": (2, 32)}
BASE = ["fixed", "skip8", "flat8", "flat4", "hier"]


def bind_uniforms(program, camera, volume, material, opacity, diagnostic):
    direction, right, down = _camera_basis(camera)
    uniforms = dict(volume_texture=0, brick_texture=1, subbrick_texture=2,
                    volume_shape=volume.shape, ray_direction=tuple(direction),
                    camera_right=tuple(right), camera_down=tuple(down), pixel_count=camera.size,
                    view_width=float(np.linalg.norm(volume.shape)/camera.zoom), opacity=opacity,
                    transparent_value=0 if material == "rock" else 255,
                    material_color=tuple(ROCK_COLOR if material == "rock" else PORE_COLOR))
    for key, value in uniforms.items():
        # A diagnostic shader can optimise colour-only uniforms away.
        if not diagnostic or key in program:
            program[key].value = value


@contextmanager
def prepare(context, volume, sizes):
    with ExitStack() as stack:
        def retain(texture):
            stack.callback(texture.release)
            return texture

        texture = retain(context.texture3d(volume.shape[::-1], 1, volume.tobytes(), dtype="u1"))
        grids = {}
        for size in sizes:
            values = np.stack(_brick_bounds(volume, size), axis=-1)
            grids[size] = retain(context.texture3d(values.shape[:3][::-1], 2, values.tobytes(), dtype="u1"))
        yield texture, grids


def draw_setup(program, resources, method):
    index, size = CONFIG[method]
    texture, grids = resources
    texture.use(0)
    grids[size].use(1)
    grids[4].use(2)
    program["method"].value = index
    program["brick_size"].value = size


def capture(target, size):
    frame = target.read(components=4, dtype="f4")
    return np.frombuffer(frame, dtype=np.float32).reshape(size, size, 4)


def case(context, programs, resources, volume, camera, material, name, methods,
         record, timing, rng, runs, opacity=.10, save=False):
    size = camera.size
    settings = dict(volume=name, size=size, material=material, yaw=camera.yaw,
                    pitch=camera.pitch, zoom=camera.zoom, opacity=opacity)
    target = context.simple_framebuffer((size, size), components=4, dtype="f4")
    try:
        target.use()
        context.viewport = (0, 0, size, size)
        for diagnostic, (program, _) in enumerate(programs):
            bind_uniforms(program, camera, volume, material, opacity, diagnostic)
        normal, diagnostic = programs
        maps = {}
        for method in methods:
            draw_setup(normal[0], resources, method)
            normal[1].render(vertices=3)
            image = capture(target, size)
            if method == "fixed":
                reference = image[:, :, :3]
            draw_setup(diagnostic[0], resources, method)
            diagnostic[1].render(vertices=3)
            counts = capture(target, size)
            assert np.array_equal(counts[..., 3], image[..., 3])
            parent, child, _, samples = counts.sum(axis=(0, 1), dtype=np.int64)
            record(**settings, method=method, samples=samples, brick=parent, subbrick=child,
                   fetches=parent+child+samples, **errors(image[..., :3], reference))
            if save:
                maps[method] = image.copy()
        if save:
            np.savez_compressed(OUT / f"{name}_{material}_{size}.npz", **maps)
        if not runs:
            return

        program, triangle = normal
        for method in methods:
            draw_setup(program, resources, method)
            for _ in range(8):
                triangle.render(vertices=3)
            target.read(components=4, dtype="f4")
        # Wall time includes method selection, draw, read-back and a host RGB copy.
        # A separate pass surrounds only the draw with GL_TIME_ELAPSED.
        query = context.query(time=True)
        for rep in range(runs):
            for method in rng.permutation(methods):
                start = perf_counter_ns()
                draw_setup(program, resources, method)
                triangle.render(vertices=3)
                capture(target, size)[..., :3].copy()
                wall_ms = (perf_counter_ns()-start)/1e6
                with query:
                    triangle.render(vertices=3)
                elapsed = query.elapsed
                if elapsed <= 0 or elapsed >= 4294967295:
                    raise RuntimeError(f"Invalid OpenGL timer result {elapsed}")
                timing(**settings, method=method, rep=rep, wall_ms=wall_ms, draw_ms=elapsed / 1e6)
    finally:
        target.release()


def datasets(center):
    raw = np.memmap("data/bentheimer.raw", mode="r", dtype=np.uint8, shape=(1000,)*3)
    for start, name in ((372, "center"), (64, "low"), (680, "high")):
        region = (slice(start, start+256),)*3
        volume = np.array(raw[region])
        if name == "center":
            np.testing.assert_array_equal(center, volume)
        yield name, volume, start
    for size in (128, 512):
        start = (1000-size)//2
        yield f"crop{size}", np.array(raw[(slice(start, start+size),)*3]), start
    z, y, x = np.ogrid[:128, :128, :128]
    for width in (16, 4, 1):
        labels = (z//width + y//width + x//width) % 2
        yield f"tiles{width}", labels.astype(np.uint8)*255, -1
    thin = np.full((64,)*3, 255, dtype=np.uint8)
    thin[32, 32, :] = thin[:, 16, 16] = 0
    diagonal = np.arange(64)
    thin[diagonal, diagonal, diagonal] = 0
    thin[7, 8, 15] = thin[63, 32, 32] = 0
    yield "thin", thin, -1
    yield "solid", np.full_like(thin, 255), -1
    yield "empty", np.zeros_like(thin), -1


def describe(volume, name, start, write):
    small_min, small_max = _brick_bounds(volume, 4)
    big_min, big_max = _brick_bounds(volume, 8)
    mixed = big_min != big_max
    child_uniform = small_min == small_max
    children = child_uniform.reshape(mixed.shape[0], 2, mixed.shape[1], 2, mixed.shape[2], 2)
    totals = children.sum(axis=(1, 3, 5))
    write(volume=name, side=volume.shape[0], origin=start, porosity=float(np.mean(volume == 0)),
          pure_rock=int((big_min == 255).sum()), pure_pore=int((big_max == 0).sum()),
          mixed=int(mixed.sum()), uniform_children_of_mixed=int(totals[mixed].sum()),
          children_of_mixed=int(8*mixed.sum()))


def gpu(center):
    rng = np.random.default_rng(SEED)
    context = moderngl.create_standalone_context(require=330)
    shader = Path(__file__).with_name("ray_march.frag").read_text(encoding="utf-8")
    metadata = dict(gpu=context.info["GL_RENDERER"], opengl=context.info["GL_VERSION"],
                    python=platform.python_version(), numpy=np.__version__, moderngl=moderngl.__version__,
                    platform=platform.platform(), seed=SEED)
    print(metadata)
    (OUT / "machine.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    programs = []
    for source in (shader, shader.replace("#version 330 core", "#version 330 core\n#define COUNT_FETCHES")):
        program = context.program(vertex_shader=VERTEX_SHADER, fragment_shader=source)
        programs.append((program, context.vertex_array(program, [])))
    with table("counts") as record, table("gpu") as timing, table("structure") as structure:
        for name, volume, start in datasets(center):
            print("GPU", name, flush=True)
            describe(volume, name, start, structure)
            sizes = [4, 8, 16, 32] if name == "center" else [4, 8]
            with prepare(context, volume, sizes) as resources:
                def render(camera, material, runs, **kwargs):
                    methods = BASE + ["flat16", "flat32"] if name == "center" and runs else BASE
                    case(context, programs, resources, volume, camera, material, name, methods,
                         record, timing, rng, runs, **kwargs)

                sizes_px = [128, 256, 512] if name == "center" else [256]
                runs = 40 if name == "center" else 16
                if name in ("thin", "empty", "solid"):
                    runs = 0
                for size in sizes_px:
                    for angle in ANGLES:
                        for material in MATERIALS:
                            save = angle == (35, 25) and ((name == "center" and size == 512)
                                                         or name == "thin" or name.startswith("tiles"))
                            render(Camera(*angle, size=size), material, runs, save=save)
                if name == "center":
                    poses = np.random.default_rng(SEED)
                    for _ in range(24):
                        camera = Camera(poses.uniform(-180,180), poses.uniform(-80,80),
                                        poses.uniform(.85,1.6), size=256)
                        for material in MATERIALS:
                            render(camera, material, 0)
                    for opacity in (.05, .20, .60):
                        render(Camera(size=512), "pores", 0, opacity=opacity)
                if name == "thin":
                    for angle in [(90, 0), (180, 0), (45, 45), (-130, -35)]:
                        for material in MATERIALS:
                            render(Camera(*angle, size=256), material, 0)
    context.release()



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["cpu", "gpu"])
    stage = parser.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    volume = load_segmented_volume(bentheimer_crop_path())
    if stage == "cpu":
        cpu(volume)
    else:
        gpu(volume)


if __name__ == "__main__":
    main()
