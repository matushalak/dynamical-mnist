"""Render actual MNIST images synchronized with their returned generating states.

Install the optional viz dependencies. No framewise contrast normalization is
used. Plotted coordinates come from Sequence.states, not a learned latent space.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"dynamical-mnist-matplotlib"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dynamical_mnist import Dynamics, generate, load_mnist


WIDTH, HEIGHT, DURATION_MS = 900, 340, 40
BACKGROUND = (246, 248, 251)
INK, MUTED, ACCENT = (27, 38, 59), (89, 103, 121), "#225ca5"
SEED = 7


def specifications():
    common = dict(frames=200, dt=.04, floor=.2)
    return [
        ("sinusoid_1d", "One sinusoid · global intensity", Dynamics(system="sinusoid", layout="global",
            frequencies=.5, phases=.2, **common), None),
        ("sinusoid_2d", "Sine / cosine · horizontal halves", Dynamics(system="sinusoid", layout="halves",
            frequencies=(.5, .5), phases=(0., np.pi/2), **common), None),
        ("sinusoid_3d", "Three sinusoidal signals · distinct frequencies", Dynamics(system="sinusoid", layout="thirds",
            frequencies=(.25, .375, .5), phases=(0., np.pi/2, np.pi/4), **common), None),
        *[("rossler_"+preset, "Rössler · "+label+" preset", Dynamics(system="rossler", preset=preset,
            layout="thirds", frames=180, dt=.16, substeps=16, burn_in=100000,
            center=(0., 0., center), scale=(scale, scale, zscale), floor=.2), [1., 1., 1.])
          for preset, label, center, scale, zscale in (
            ("periodic", "period-1", .15, 3.5, .3), ("period2", "period-2", 2.5, 6., 3.),
            ("period4", "period-4", 3.4, 6., 4.), ("chaotic", "chaotic-regime", 4.5, 6., 5.))],
        ("lorenz", "Lorenz · standard parameter example", Dynamics(system="lorenz", layout="thirds",
            substeps=4, burn_in=1000, **common), [1., 1., 20.]),
        *[(system, title, Dynamics(system=system, layout="patches", grid=(4, 4),
            parameters={"coupling": 1.0}, substeps=4, burn_in=1000, **common), None)
          for system, title in (("local", "Locally coupled Lorenz · fixed image patches"),
                                ("hierarchical", "Hierarchically coupled Lorenz · visible leaf patches"))],
    ]


def _font(size, bold=False):
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size=size)


def _center_text(draw, center, y, text, font, fill=INK):
    box = draw.textbbox((0, 0), text, font=font)
    draw.text((center-(box[2]-box[0])/2, y), text, font=font, fill=fill)


def _pixels(frame):
    array = np.repeat(frame[0, :, :, None], 3, axis=2) if frame.shape[0] == 1 else np.moveaxis(frame, 0, -1)
    return Image.fromarray(np.rint(np.clip(array, 0, 1)*255).astype(np.uint8)).resize((168, 168), Image.Resampling.NEAREST)


def _limits(values):
    low, high = float(np.min(values)), float(np.max(values))
    pad = max(.08*(high-low), .05)
    return low-pad, high+pad


def plot_canvas(states, times, dimensions, *, is_ode, width, node=None):
    three = states.shape[1] == 3
    figure = plt.figure(figsize=(width/100, 2.6), dpi=100, facecolor=np.array(BACKGROUND)/255)
    axis = figure.add_subplot(111, projection="3d" if three else None)
    axis.set_facecolor(np.array(BACKGROUND)/255)
    if three:
        axis.plot(*states.T, color="#b9c4d1", lw=.7, alpha=.8)
        trail, = axis.plot([], [], [], color=ACCENT, lw=2)
        marker, = axis.plot([], [], [], "o", color="#e28425", ms=5)
        for dimension, name in enumerate(dimensions):
            getattr(axis, "set_"+"xyz"[dimension]+"label")(name, fontsize=9, labelpad=-1)
            getattr(axis, "set_"+"xyz"[dimension]+"lim")(_limits(states[:, dimension]))
        axis.view_init(elev=24, azim=-58)
        axis.tick_params(labelsize=7, pad=-1)
        axis.set_box_aspect((1, 1, .8))
        figure.subplots_adjust(left=0, right=1, bottom=.04, top=.94)
    else:
        x, y = (times, states[:, 0]) if states.shape[1] == 1 else (states[:, 0], states[:, 1])
        axis.plot(x, y, color="#b9c4d1", lw=1)
        trail, = axis.plot([], [], color=ACCENT, lw=2)
        marker, = axis.plot([], [], "o", color="#e28425", ms=6)
        axis.set(xlim=_limits(x), ylim=_limits(y), xlabel="time" if states.shape[1] == 1 else dimensions[0],
                 ylabel=dimensions[0] if states.shape[1] == 1 else dimensions[1])
        if states.shape[1] == 2:
            axis.set_aspect("equal", adjustable="box")
        axis.tick_params(labelsize=8); axis.grid(alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
        figure.subplots_adjust(left=.11, right=.97, bottom=.2, top=.89)
    title = "Generator state (not learned)" if is_ode else "Signal coordinates (not learned)"
    if node is not None:
        title = f"Visible node {node} state (not learned)"
    axis.set_title(title,
                   fontsize=11, color=np.array(INK)/255, pad=1)

    def render(frame):
        start = max(0, frame-35)
        if three:
            trail.set_data(states[start:frame+1, 0], states[start:frame+1, 1])
            trail.set_3d_properties(states[start:frame+1, 2])
            marker.set_data(states[frame:frame+1, 0], states[frame:frame+1, 1])
            marker.set_3d_properties(states[frame:frame+1, 2])
        else:
            x, y = (times, states[:, 0]) if states.shape[1] == 1 else (states[:, 0], states[:, 1])
            trail.set_data(x[start:frame+1], y[start:frame+1])
            marker.set_data(x[frame:frame+1], y[frame:frame+1])
        figure.canvas.draw()
        return Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[:, :, :3].copy())
    return figure, render


def render_animation(title, config, sequence, rgb, *, label, template_index, node=None, patch=None):
    states = np.asarray(sequence.states[0])
    if node is not None:
        states = states[:, node]
    if states.ndim != 2 or states.shape[1] not in (1, 2, 3):
        raise ValueError("Plot expects 1D/2D/3D generating coordinates")
    dual = rgb is not None
    dimensions = ("x", "y", "z") if config.system != "sinusoid" else tuple(f"u{i+1}" for i in range(states.shape[1]))
    figure, plot = plot_canvas(states, sequence.times, dimensions, is_ode=config.system != "sinusoid",
                               width=450 if dual else 590, node=node)
    title_font, heading, small = _font(21, True), _font(15), _font(12)
    frames = []
    if config.system == "rossler":
        details = f"a={config.parameters['a']:g}, b=0.3, c=4.9 · fixed visualization scaling · burn-in 1000 time units"
    elif config.system == "lorenz":
        details = "sigma=10, rho=28, beta=8/3 · bounded coordinate gains · burn-in 10 time units"
    elif config.system in ("local", "hierarchical"):
        details = "4×4 image patches · coupling=1 · trace follows one visible node · burn-in 10 time units"
    else:
        details = f"frequencies={tuple(config.frequencies)} · fixed phases · bounded gains"
    for t in range(config.frames):
        canvas = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
        draw = ImageDraw.Draw(canvas)
        draw.text((22, 10), title, font=title_font, fill=INK)
        draw.text((22, 40), details, font=small, fill=MUTED)
        canvas.paste(plot(t), (430 if dual else 285, 53))
        draw = ImageDraw.Draw(canvas)
        positions = (24, 224) if dual else (70,)
        _center_text(draw, positions[0]+84, 77, {"global": "Global grayscale", "halves": "Horizontal halves", "thirds": "Horizontal thirds", "patches": "Coupled patches"}[config.layout], heading)
        canvas.paste(_pixels(sequence.frames[0, t]), (positions[0], 106))
        if dual:
            _center_text(draw, positions[1]+84, 77, "RGB channels", heading)
            canvas.paste(_pixels(rgb.frames[0, t]), (positions[1], 106))
            _center_text(draw, positions[0]+84, 280, "top / middle / bottom", small, MUTED)
            _center_text(draw, positions[1]+84, 280, "red / green / blue", small, MUTED)
        elif patch is not None:
            _center_text(draw, positions[0]+84, 280, f"trace: patch row {patch[0]+1}, col {patch[1]+1}", small, MUTED)
        else:
            _center_text(draw, positions[0]+84, 280, f"fixed MNIST digit {label}", small, MUTED)
        draw.text((22, 315), f"Test #{template_index} · fixed grayscale [0,1] / RGB [0,1] · t={float(sequence.times[t]):5.2f} simulation units · loop restarts", font=small, fill=MUTED)
        frames.append(canvas)
    plt.close(figure)
    return frames


def save_gif(frames, path):
    # One palette for the complete animation. Quantization changes neither the
    # numerical data nor the intensity scale; there is no per-frame adaptation.
    selected = np.linspace(0, len(frames)-1, 20, dtype=int)
    contact = Image.new("RGB", (225*5, 85*4))
    for index, frame in enumerate(selected):
        contact.paste(frames[frame].resize((225, 85)), ((index%5)*225, (index//5)*85))
    palette = contact.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    encoded = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    encoded[0].save(path, save_all=True, append_images=encoded[1:], duration=DURATION_MS,
                    loop=0, optimize=False, disposal=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="~/.cache/dynamical-mnist")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1]/"docs"/"gallery")
    parser.add_argument("--only", nargs="*", help="Optional names to regenerate only part of the gallery")
    args = parser.parse_args()
    images, labels = load_mnist(args.root, train=False, download=args.download)
    template_index = int(np.flatnonzero(labels == 8)[0])
    images, labels = images[template_index:template_index+1], labels[template_index:template_index+1]
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/"manifest.json"
    manifest = json.loads(path.read_text()) if args.only and path.exists() else {}
    manifest.update(generator="examples/make_gifs.py", generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    numpy_version=np.__version__, template={"source": "MNIST test", "index": template_index, "label": 8},
                    image_range=[0, 1], framewise_normalization=False, playback_frame_ms=DURATION_MS,
                    palette="One fixed 256-color palette per animation",
                    state_semantics="Returned generating coordinates, not learned latents. Sinusoidal signals need not form a complete autonomous state.",
                    loop_semantics="The loop restarts a finite example; it does not establish trajectory periodicity.")
    manifest.setdefault("animations", {})
    for name, title, config, initial in specifications():
        if args.only and name not in args.only:
            continue
        print(f"Generating {name} ...", flush=True)
        initial = None if initial is None else np.array([initial], np.float32)
        sequence = generate(images, labels, config, seed=SEED, initial_state=initial)
        rgb = None
        node, patch = None, None
        if config.system in ("local", "hierarchical"):
            # Choose a visible leaf by template ink, not by its trajectory.
            rows, columns = config.grid
            height, width = images.shape[-2:]
            patch_ids = (np.arange(height)[:, None]*rows//height)*columns + np.arange(width)[None, :]*columns//width
            energy = np.bincount(patch_ids.ravel(), weights=images[0].ravel()**2,
                                 minlength=rows*columns)
            leaf = int(energy.argmax())
            patch = [leaf//columns, leaf%columns]
            node = leaf if config.system == "local" else 1+((rows+1)//2)*((columns+1)//2)+leaf
        elif sequence.states.shape[-1] == 3:
            rgb = generate(images, labels, replace(config, layout="rgb", burn_in=0), seed=SEED,
                           initial_state=None if config.system == "sinusoid" else sequence.states[:, 0])
            np.testing.assert_array_equal(sequence.states, rgb.states)
            np.testing.assert_array_equal(sequence.gains, rgb.gains)
        assert np.isfinite(sequence.frames).all() and sequence.frames.min() >= 0 and sequence.frames.max() <= 1
        frames = render_animation(title, config, sequence, rgb, label=int(labels[0]), template_index=template_index,
                                  node=node, patch=patch)
        output = args.output/f"{name}.gif"
        save_gif(frames, output)
        frames[len(frames)//2].save(args.output/f"{name}.png")
        manifest["animations"][name] = {"title": title, "config": config.to_dict(), "seed": SEED,
            "initial_state": None if initial is None else initial.tolist(),
            "state_shape": list(sequence.states.shape), "gain_shape": list(sequence.gains.shape),
            "plotted_node": node, "plotted_patch_zero_based": patch,
            "simulation_units_per_playback_second": config.dt/(DURATION_MS/1000),
            "state_min": sequence.states.min(axis=(0, 1)).tolist(), "state_max": sequence.states.max(axis=(0, 1)).tolist(),
            "gain_min": sequence.gains.min(axis=(0, 1)).tolist(), "gain_max": sequence.gains.max(axis=(0, 1)).tolist(),
            "state_sha256": hashlib.sha256(np.ascontiguousarray(sequence.states).tobytes()).hexdigest(),
            "thirds_rgb_states_and_gains_exactly_equal": rgb is not None,
            "gif_bytes": output.stat().st_size, "gif_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
        path.write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
        print(f"Saved {output} ({output.stat().st_size/1e6:.2f} MB)", flush=True)
    names = [name for name, *_ in specifications() if (args.output/f"{name}.png").exists()]
    preview = Image.new("RGB", (WIDTH*2, HEIGHT*((len(names)+1)//2)), BACKGROUND)
    for index, name in enumerate(names):
        with Image.open(args.output/f"{name}.png") as poster:
            preview.paste(poster, ((index%2)*WIDTH, (index//2)*HEIGHT))
    preview.save(args.output/"preview.png")


if __name__ == "__main__":
    main()
