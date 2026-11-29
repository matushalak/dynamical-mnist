"""Render additional systems and fixed class rotations using returned arrays.

Run make_gifs.py first for the original gallery. Existing GIFs are preserved;
each manifest entry records its own generator source and API version.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from dynamical_mnist import Dynamics, generate, load_mnist
from make_gifs import (BACKGROUND, DURATION_MS, INK, MUTED, _center_text, _font,
                       _pixels, plot_canvas, save_gif)
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator


SEED = 7
ROTATION_SEED = 2026


def specifications():
    return [
        ("vanderpol_smooth", "Van der Pol · smooth oscillation", Dynamics(
            system="vanderpol", parameters={"mu": .2}, layout="halves",
            frames=240, dt=.12, substeps=12, burn_in=10000), [2., 0.],
            "mu=0.2 · fixed coordinate gains · burn-in 100 time units"),
        ("vanderpol_relaxation", "Van der Pol · relaxation oscillation", Dynamics(
            system="vanderpol", parameters={"mu": 3.}, layout="halves",
            frames=240, dt=.12, substeps=12, burn_in=10000, scale=(2., 5.)), [2., 0.],
            "mu=3 · slow motion and fast transitions · burn-in 100 time units"),
        ("fitzhugh_nagumo", "FitzHugh–Nagumo · repetitive spiking", Dynamics(
            system="fitzhugh_nagumo", layout="halves", frames=240,
            dt=.4, substeps=40, burn_in=20000), [-1., 1.],
            "a=0.7, b=0.8, tau=12.5, current=0.5 · burn-in 200 time units"),
        ("torus", "Two-frequency torus · analytic phase evolution", Dynamics(
            system="torus", layout="thirds", frames=240, dt=.04), [0., 0.],
            "frequencies=(0.25, 0.25*sqrt(2)) · major radius 2 · minor radius 0.75"),
    ]


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def render_system(title, detail, config, sequence, rgb, template_index):
    states = np.asarray(sequence.states[0])
    dual = rgb is not None
    names = ("v", "w") if config.system == "fitzhugh_nagumo" else tuple("xyz"[:states.shape[1]])
    figure, plot = plot_canvas(states, sequence.times, names, is_ode=True,
                               width=450 if dual else 590)
    title_font, heading, small = _font(21, True), _font(15), _font(12)
    frames = []
    for t in range(config.frames):
        canvas = Image.new("RGB", (900, 340), BACKGROUND)
        draw = ImageDraw.Draw(canvas)
        draw.text((22, 10), title, font=title_font, fill=INK)
        draw.text((22, 40), detail, font=small, fill=MUTED)
        canvas.paste(plot(t), (430 if dual else 285, 53))
        draw = ImageDraw.Draw(canvas)
        positions = (24, 224) if dual else (70,)
        _center_text(draw, positions[0]+84, 77, "Horizontal thirds" if dual else "Horizontal halves", heading)
        canvas.paste(_pixels(sequence.frames[0, t]), (positions[0], 106))
        _center_text(draw, positions[0]+84, 280, "top / middle / bottom" if dual else "top / bottom", small, MUTED)
        if dual:
            _center_text(draw, positions[1]+84, 77, "RGB channels", heading)
            canvas.paste(_pixels(rgb.frames[0, t]), (positions[1], 106))
            _center_text(draw, positions[1]+84, 280, "red / green / blue", small, MUTED)
        draw.text((22, 315), f"Test #{template_index} · fixed image scale [0,1] · t={float(sequence.times[t]):5.2f} simulation units · loop restarts", font=small, fill=MUTED)
        frames.append(canvas)
    plt.close(figure)
    return frames


def render_rotations(sequence, labels, layout, *, frame_indices=None):
    canonical = np.asarray(sequence.states[0])
    figure, canonical_plot = plot_canvas(canonical, sequence.times, ("x", "y", "z"),
                                         is_ode=True, width=285)
    # The small reference retains raw physical coordinates. The three right
    # panels explicitly show normalized and rotated observations, not ODE state.
    figure.axes[0].set_title("Canonical Lorenz state", fontsize=11, pad=1)
    figure.subplots_adjust(left=.05, right=.95, bottom=.16, top=.88)
    for axis in (figure.axes[0].xaxis, figure.axes[0].yaxis, figure.axes[0].zaxis):
        axis.set_major_locator(MaxNLocator(nbins=3))
    figures, plots = [figure], []
    limit = float(np.max(np.abs(sequence.observations)))*1.08
    for i, label in enumerate(labels):
        figure, plot = plot_canvas(np.asarray(sequence.observations[i]), sequence.times,
                                    ("u1", "u2", "u3"), is_ode=True, width=350)
        figure.axes[0].set_title(f"Class {int(label)} rotated observation", fontsize=11, pad=1)
        figure.axes[0].set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit))
        figure.axes[0].set_box_aspect((1, 1, 1))
        tick = np.floor(limit*2)/2
        figure.axes[0].set(xticks=(-tick, 0, tick), yticks=(-tick, 0, tick), zticks=(-tick, 0, tick))
        figure.subplots_adjust(left=.05, right=.95, bottom=.16, top=.88)
        figures.append(figure); plots.append(plot)
    frames = []
    title, heading, small = _font(21, True), _font(15), _font(12)
    for t in range(len(sequence.times)) if frame_indices is None else frame_indices:
        canvas = Image.new("RGB", (900, 900), BACKGROUND)
        draw = ImageDraw.Draw(canvas)
        draw.text((22, 10), f"Well-separated class rotations · Lorenz · {'RGB' if layout == 'rgb' else 'horizontal thirds'}", font=title, fill=INK)
        draw.text((22, 40), "Identical canonical trajectory and parameters; a different fixed rotation for each digit class", font=small, fill=MUTED)
        canvas.paste(canonical_plot(t), (8, 320))
        draw = ImageDraw.Draw(canvas)
        _center_text(draw, 151, 598, "shared by all three classes", small, MUTED)
        _center_text(draw, 151, 618, "x, y, z are raw ODE coordinates", small, MUTED)
        for i, label in enumerate(labels):
            top = 62+i*260
            canvas.paste(plots[i](t), (535, top-1))
            draw = ImageDraw.Draw(canvas)
            _center_text(draw, 417, top+12, f"Digit class {int(label)}", heading)
            canvas.paste(_pixels(sequence.frames[i, t]), (333, top+43))
            _center_text(draw, 417, top+215, "RGB channels" if layout == "rgb" else "top / middle / bottom", small, MUTED)
        draw.text((22, 858), "u = R_class @ ((state - [0,0,25]) / 15); bounded gains from tanh(u). No learned latents.", font=small, fill=MUTED)
        draw.text((22, 878), f"Uniform code · seed {ROTATION_SEED} · fixed image scale [0,1] · t={float(sequence.times[t]):5.2f} simulation units · loop restarts", font=small, fill=MUTED)
        frames.append(canvas)
    for figure in figures:
        plt.close(figure)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="~/.cache/dynamical-mnist")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1]/"docs"/"gallery")
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    images, labels = load_mnist(args.root, train=False, download=args.download)
    template_index = int(np.flatnonzero(labels == 8)[0])
    template, label = images[template_index:template_index+1], labels[template_index:template_index+1]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output/"manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"animations": {}}
    legacy_hash = manifest.get("generator_sha256")
    for entry in manifest["animations"].values():
        if "source" not in entry:
            regenerated = "rotation_seed" in entry.get("config", {})
            entry["source"] = {"script": "scripts/make_gifs.py" if regenerated else "docs/gallery/generator_v02.py",
                               "sha256": legacy_hash, "api_version": "0.5.0" if regenerated else "0.2.0",
                               "numpy_version": manifest.get("numpy_version")}
    for key in ("generator", "generator_sha256", "numpy_version"):
        manifest.pop(key, None)
    manifest.update(schema_version=2, source_semantics="Each animation records its actual rendering source and API version; legacy media bytes are retained.",
                    template_semantics="The original template is MNIST test 61; new entries record their template indices, including three different classes for rotation examples.",
                    observation_semantics="Canonical states are separate from fixed normalized/rotated observations; gains illuminate static templates.")
    source = {"script": "scripts/make_extended_gifs.py", "sha256": _hash(__file__),
              "helpers": {"scripts/make_gifs.py": _hash(Path(__file__).with_name("make_gifs.py"))},
              "api_version": "0.5.0", "numpy_version": np.__version__}

    def save(name, title, config, sequence, frames, initial, indices, extra=None):
        path = args.output/f"{name}.gif"
        save_gif(frames, path)
        frames[len(frames)//2].save(args.output/f"{name}.png")
        entry = {"title": title, "source": source, "config": config.to_dict(), "seed": SEED,
                 "rotation_scheme": "uniform" if config.has_rotation else None,
                 "template_indices": indices, "labels": sequence.labels.tolist(),
                 "initial_state": initial.tolist(), "state_shape": list(sequence.states.shape),
                 "observation_shape": list(sequence.observations.shape), "gain_shape": list(sequence.gains.shape),
                 "state_min": sequence.states.min(axis=(0, 1)).tolist(), "state_max": sequence.states.max(axis=(0, 1)).tolist(),
                 "observation_min": sequence.observations.min(axis=(0, 1)).tolist(), "observation_max": sequence.observations.max(axis=(0, 1)).tolist(),
                 "gain_min": sequence.gains.min(axis=(0, 1)).tolist(), "gain_max": sequence.gains.max(axis=(0, 1)).tolist(),
                 "simulation_units_per_playback_second": config.dt/(DURATION_MS/1000),
                 "state_sha256": _array_hash(sequence.states), "observation_sha256": _array_hash(sequence.observations),
                 "gain_sha256": _array_hash(sequence.gains), "gif_bytes": path.stat().st_size,
                 "gif_sha256": _hash(path)}
        entry.update(extra or {})
        manifest["animations"][name] = entry
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
        print(f"Saved {name}: {path.stat().st_size/1e6:.2f} MB", flush=True)

    for name, title, config, ic, detail in specifications():
        if args.only and name not in args.only:
            continue
        initial = np.asarray([ic], np.float32)
        sequence = generate(template, label, config, seed=SEED, initial_state=initial)
        rgb = None
        if config.dimensions == 3:
            rgb = generate(template, label, replace(config, layout="rgb"), seed=SEED, initial_state=initial)
            for field in ("states", "observations", "gains"):
                np.testing.assert_array_equal(getattr(sequence, field), getattr(rgb, field))
        frames = render_system(title, detail, config, sequence, rgb, template_index)
        save(name, title, config, sequence, frames, initial, [template_index],
             {"thirds_rgb_states_observations_and_gains_exactly_equal": rgb is not None})

    indices = [int(np.flatnonzero(labels == digit)[0]) for digit in (0, 3, 8)]
    initial = np.tile(np.array([[1., 1., 20.]], np.float32), (3, 1))
    reference = None
    for layout in ("thirds", "rgb"):
        name = "lorenz_class_rotations_"+layout
        if args.only and name not in args.only:
            continue
        config = Dynamics(system="lorenz", layout=layout, frames=200, dt=.04,
                          substeps=4, burn_in=1000, class_rotations="uniform", rotation_seed=ROTATION_SEED)
        sequence = generate(images[indices], labels[indices], config, seed=SEED, initial_state=initial)
        for i in (1, 2):
            np.testing.assert_array_equal(sequence.states[0], sequence.states[i])
        if reference is not None:
            for field in ("states", "observations", "gains"):
                np.testing.assert_array_equal(getattr(reference, field), getattr(sequence, field))
        reference = sequence
        frames = render_rotations(sequence, labels[indices], layout)
        save(name, "Lorenz with fixed class rotations: "+layout, config, sequence, frames, initial, indices,
             {"canonical_states_identical_across_classes": True,
              "plotted_coordinates": "Raw canonical reference; normalized rotated observations in class panels"})

    # Separate poster sheets preserve readable aspect ratios for rotation panels.
    names = [name for name, *_ in specifications() if (args.output/f"{name}.png").exists()]
    preview = Image.new("RGB", (1800, 340*((len(names)+1)//2)), BACKGROUND)
    for index, name in enumerate(names):
        with Image.open(args.output/f"{name}.png") as poster:
            preview.paste(poster, ((index%2)*900, (index//2)*340))
    preview.save(args.output/"extended_preview.png")


if __name__ == "__main__":
    main()
