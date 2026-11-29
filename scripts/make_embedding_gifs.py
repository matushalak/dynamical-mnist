"""Show 2D canonical trajectories embedded in fixed class-specific 3D planes.

Every image and moving point uses the same returned sequence frame. Faint
planes and normals are prescribed observation geometry, not learned latents.
Existing gallery media is left unchanged.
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
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


SEED, ROTATION_SEED = 7, 2026
WIDTH, HEIGHT = 1200, 900


def specifications():
    shared = dict(embed_3d=True, layout="thirds", class_rotations="uniform", rotation_seed=ROTATION_SEED)
    return [
        ("embedding_sine_cosine", "Cosine / sine · fixed 3D observation planes", Dynamics(
            system="sinusoid", frequencies=(.5, .5), phases=(np.pi/2, 0.),
            frames=200, dt=.04, **shared), None),
        ("embedding_vanderpol_smooth", "Van der Pol, mu=0.2 · fixed 3D observation planes", Dynamics(
            system="vanderpol", parameters={"mu": .2}, frames=240, dt=.12,
            substeps=12, burn_in=10000, **shared), [2., 0.]),
        ("embedding_vanderpol_relaxation", "Van der Pol, mu=3 · fixed 3D observation planes", Dynamics(
            system="vanderpol", parameters={"mu": 3.}, scale=(2., 5.), frames=240,
            dt=.12, substeps=12, burn_in=10000, **shared), [2., 0.]),
        ("embedding_fitzhugh_nagumo", "FitzHugh–Nagumo · fixed 3D observation planes", Dynamics(
            system="fitzhugh_nagumo", frames=240, dt=.4, substeps=40,
            burn_in=20000, **shared), [-1., 1.]),
    ]


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def observation_plot(observations, rotation, label, half_extent, limit):
    figure = plt.figure(figsize=(5.15, 2.6), dpi=100, facecolor=np.array(BACKGROUND)/255)
    axis = figure.add_subplot(111, projection="3d")
    axis.set_facecolor(np.array(BACKGROUND)/255)
    corners = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])*half_extent
    corners = corners @ rotation.T
    axis.add_collection3d(Poly3DCollection([corners], facecolor="#b7c6d7", edgecolor="#91a4bb",
                                          alpha=.12, linewidths=.8))
    normal = rotation[:, 2]*half_extent*.85
    axis.quiver(0, 0, 0, *normal, color="#8395ad", linewidth=.9, arrow_length_ratio=.15)
    axis.text(*(normal*1.12), "n", fontsize=8, color="#677b94")
    axis.plot(*observations.T, color="#b9c4d1", lw=.8)
    trail, = axis.plot([], [], [], color="#225ca5", lw=2)
    marker, = axis.plot([], [], [], "o", color="#e28425", ms=5)
    tick = max(.5, np.floor(limit*2)/2)
    axis.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit),
             xticks=(-tick, 0, tick), yticks=(-tick, 0, tick), zticks=(-tick, 0, tick),
             xlabel="u1", ylabel="u2", zlabel="u3")
    axis.tick_params(labelsize=7, pad=-1)
    axis.set_box_aspect((1, 1, 1)); axis.view_init(elev=24, azim=-58)
    axis.set_title(f"Class {label} · fixed 3D observation", fontsize=11, color=np.array(INK)/255, pad=1)
    figure.subplots_adjust(left=.05, right=.95, bottom=.16, top=.88)

    def render(t):
        start = max(0, t-35)
        trail.set_data(observations[start:t+1, 0], observations[start:t+1, 1])
        trail.set_3d_properties(observations[start:t+1, 2])
        marker.set_data(observations[t:t+1, 0], observations[t:t+1, 1])
        marker.set_3d_properties(observations[t:t+1, 2])
        figure.canvas.draw()
        return Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[:, :, :3].copy())
    return figure, render


def render_comparison(title, config, sequence, rgb, *, frame_indices=None):
    names = ("v", "w") if config.system == "fitzhugh_nagumo" else ("x", "y")
    figure, canonical_plot = plot_canvas(np.asarray(sequence.states[0]), sequence.times,
                                         names, is_ode=config.system != "sinusoid", width=285)
    figure.axes[0].set_title("Canonical 2D coordinates", fontsize=11, pad=1)
    figure.axes[0].xaxis.set_major_locator(MaxNLocator(nbins=3))
    figure.axes[0].yaxis.set_major_locator(MaxNLocator(nbins=3))
    figures, plots, rotations = [figure], [], []
    q = []
    for i, label in enumerate(sequence.labels):
        rotation = np.asarray(config.class_rotations[int(label)], np.float32)
        rotations.append(rotation)
        q.append(np.asarray(sequence.observations[i]) @ rotation)
    half_extent = float(np.max(np.abs(q)))*1.12
    limit = half_extent*1.6
    for i, label in enumerate(sequence.labels):
        figure, plot = observation_plot(np.asarray(sequence.observations[i]), rotations[i], int(label), half_extent, limit)
        figures.append(figure); plots.append(plot)
    title_font, heading, small = _font(21, True), _font(15), _font(12)
    frames = []
    for t in range(config.frames) if frame_indices is None else frame_indices:
        canvas = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
        draw = ImageDraw.Draw(canvas)
        draw.text((22, 10), title, font=title_font, fill=INK)
        draw.text((22, 40), "Same canonical trajectory for all classes · zero-pad normalized 2D coordinates, then apply each fixed SO(3) rotation", font=small, fill=MUTED)
        canvas.paste(canonical_plot(t), (8, 320))
        draw = ImageDraw.Draw(canvas)
        _center_text(draw, 151, 598, "2D state is unchanged", small, MUTED)
        _center_text(draw, 151, 618, "no third dynamical coordinate", small, MUTED)
        for i, label in enumerate(sequence.labels):
            top = 62+i*260
            canvas.paste(plots[i](t), (665, top-1))
            draw = ImageDraw.Draw(canvas)
            _center_text(draw, 475, top+8, f"Digit class {int(label)}", heading)
            for x, heading_text, pixels in ((320, "Horizontal thirds", sequence.frames[i, t]),
                                            (486, "RGB channels", rgb.frames[i, t])):
                _center_text(draw, x+72, top+34, heading_text, small)
                canvas.paste(_pixels(pixels).resize((144, 144), Image.Resampling.NEAREST), (x, top+58))
            _center_text(draw, 475, top+214, "same observations and gains in both layouts", small, MUTED)
        draw.text((22, 858), "u = R_class @ [q1, q2, 0] · faint plane and normal n are fixed observation geometry · no learned latents", font=small, fill=MUTED)
        draw.text((22, 878), f"Uniform plane code · seed {ROTATION_SEED} · fixed image scale [0,1] · t={float(sequence.times[t]):5.2f} simulation units · loop restarts", font=small, fill=MUTED)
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
    indices = [int(np.flatnonzero(labels == digit)[0]) for digit in (0, 3, 8)]
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/"manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {"animations": {}}
    source = {"script": "scripts/make_embedding_gifs.py", "sha256": _hash(__file__),
              "helpers": {"scripts/make_gifs.py": _hash(Path(__file__).with_name("make_gifs.py"))},
              "api_version": "0.5.0", "numpy_version": np.__version__}
    for name, title, config, ic in specifications():
        if args.only and name not in args.only:
            continue
        initial = None if ic is None else np.tile(np.array([ic], np.float32), (3, 1))
        sequence = generate(images[indices], labels[indices], config, seed=SEED, initial_state=initial)
        rgb = generate(images[indices], labels[indices], replace(config, layout="rgb"), seed=SEED, initial_state=initial)
        for field in ("states", "observations", "gains"):
            np.testing.assert_array_equal(getattr(sequence, field), getattr(rgb, field))
        for i in (1, 2):
            np.testing.assert_array_equal(sequence.states[0], sequence.states[i])
        normals = np.array([config.class_rotations[int(label)] for label in sequence.labels], np.float32)[:, :, 2]
        plane_error = float(np.max(np.abs(np.einsum("btd,bd->bt", sequence.observations, normals))))
        assert plane_error < 2e-6
        frames = render_comparison(title, config, sequence, rgb)
        output = args.output/f"{name}.gif"
        save_gif(frames, output)
        frames[len(frames)//2].save(args.output/f"{name}.png")
        manifest["animations"][name] = {
            "title": title, "source": source, "config": config.to_dict(), "seed": SEED,
            "rotation_scheme": "uniform",
            "template_indices": indices, "labels": sequence.labels.tolist(),
            "initial_state": None if initial is None else initial.tolist(),
            "state_shape": list(sequence.states.shape), "observation_shape": list(sequence.observations.shape),
            "gain_shape": list(sequence.gains.shape), "fixed_plane_normals": normals.tolist(),
            "max_plane_residual": plane_error, "canonical_states_identical_across_classes": True,
            "thirds_rgb_states_observations_and_gains_exactly_equal": True,
            "simulation_units_per_playback_second": config.dt/(DURATION_MS/1000),
            "state_sha256": _array_hash(sequence.states), "observation_sha256": _array_hash(sequence.observations),
            "gain_sha256": _array_hash(sequence.gains),
            "state_min": sequence.states.min(axis=(0, 1)).tolist(), "state_max": sequence.states.max(axis=(0, 1)).tolist(),
            "observation_min": sequence.observations.min(axis=(0, 1)).tolist(), "observation_max": sequence.observations.max(axis=(0, 1)).tolist(),
            "gain_min": sequence.gains.min(axis=(0, 1)).tolist(), "gain_max": sequence.gains.max(axis=(0, 1)).tolist(),
            "gif_bytes": output.stat().st_size, "gif_sha256": _hash(output),
            "plot_semantics": "Canonical 2D state at left; fixed rotated 3D observations and prescribed plane normals at right.",
        }
        path.write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
        print(f"Saved {name}: {output.stat().st_size/1e6:.2f} MB; plane residual {plane_error:.3g}", flush=True)


if __name__ == "__main__":
    main()
