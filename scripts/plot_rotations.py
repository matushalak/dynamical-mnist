"""Inspect the ten-class uniform orientation designs through the public API."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from dynamical_mnist import Dynamics
from make_gifs import BACKGROUND
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def matrices(config):
    return np.asarray([config.class_rotations[digit] for digit in range(10)], dtype=np.float64)


def plane_distances(rotations):
    normals = rotations[:, :, 2]
    normals = normals/np.linalg.norm(normals, axis=1, keepdims=True)
    result = np.rad2deg(np.arccos(np.clip(np.abs(normals @ normals.T), 0, 1)))
    np.fill_diagonal(result, 0)
    return result


def orientation_distances(rotations):
    traces = np.einsum("iab,jab->ij", rotations, rotations)
    result = np.rad2deg(np.arccos(np.clip((traces-1)/2, -1, 1)))
    np.fill_diagonal(result, 0)
    return result


def angle_distances(rotations):
    angles = np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0])
    return np.rad2deg(np.abs((angles[:, None]-angles[None, :]+np.pi)%(2*np.pi)-np.pi))


def minimum(distances):
    return float(distances[np.triu_indices(10, 1)].min())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1]/"docs"/"gallery")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    common = dict(class_rotations="uniform", rotation_seed=args.seed)
    planar = Dynamics(system="sinusoid", frequencies=(.5, .5), layout="halves", **common)
    embedded = Dynamics(system="sinusoid", frequencies=(.5, .5), embed_3d=True, layout="rgb", **common)
    full = Dynamics(system="lorenz", layout="rgb", **common)
    plane_rotations, full_rotations = matrices(embedded), matrices(full)
    plane_angles, full_angles = plane_distances(plane_rotations), orientation_distances(full_rotations)
    two_angles = angle_distances(matrices(planar))

    fig = plt.figure(figsize=(12, 5.7), dpi=150, facecolor=np.array(BACKGROUND)/255)
    theta = np.linspace(0, 2*np.pi, 200)
    circle = np.stack((.7*np.cos(theta), .7*np.sin(theta), np.zeros_like(theta)), axis=1)
    corners = .8*np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
    for digit, rotation in enumerate(plane_rotations):
        axis = fig.add_subplot(2, 5, digit+1, projection="3d")
        axis.set_facecolor(np.array(BACKGROUND)/255)
        axis.add_collection3d(Poly3DCollection([corners @ rotation.T], facecolor="#b7c6d7",
                                              edgecolor="#8199b5", alpha=.16, linewidths=.7))
        axis.plot(*(circle @ rotation.T).T, color="#225ca5", lw=1.5)
        normal = rotation[:, 2]
        axis.plot(*np.stack((-normal, normal)).T, color="#d08a3e", lw=1.2)
        axis.scatter(*normal, color="#d08a3e", s=12)
        axis.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), zlim=(-1.2, 1.2),
                 xticks=[], yticks=[], zticks=[])
        axis.set_box_aspect((1, 1, 1)); axis.view_init(elev=24, azim=-58)
        axis.set_title(f"Class {digit}", fontsize=10, pad=0)
    fig.suptitle(f"Ten fixed observation planes · minimum unoriented-normal angle {minimum(plane_angles):.3f}°", fontsize=13, y=.98)
    fig.text(.5, .025, "Unit-circle orientation illustration; normals n and −n identify the same plane. Fixed finite code; no claim of globally optimal packing.", ha="center", fontsize=9)
    fig.subplots_adjust(left=.015, right=.985, top=.9, bottom=.07, wspace=.03, hspace=.05)
    fig.savefig(args.output/"rotation_planes.png", dpi=150)
    fig.savefig(args.output/"rotation_planes.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.7), dpi=150)
    for axis, distances, label, maximum in zip(axes, (plane_angles, full_angles),
            ("Embedded 2D: unoriented planes", "Native 3D: full orientations"), (90, 180)):
        shown = distances.copy(); np.fill_diagonal(shown, np.nan)
        artist = axis.imshow(shown, vmin=0, vmax=maximum, cmap="viridis")
        axis.set(xticks=range(10), yticks=range(10), xlabel="Digit class", ylabel="Digit class")
        axis.set_title(f"{label}\nminimum separation {minimum(distances):.3f}°", fontsize=11)
        for i in range(10):
            for j in range(10):
                if i != j:
                    axis.text(j, i, f"{distances[i,j]:.0f}", ha="center", va="center", fontsize=7,
                              color="black" if distances[i,j] > .65*maximum else "white")
        fig.colorbar(artist, ax=axis, fraction=.042, pad=.025, label="Angle (degrees)")
    fig.suptitle(f"Ten-class uniform rotation designs · seed {args.seed}", fontsize=13)
    fig.text(.5, .025, f"Ordinary 2D rotations use equally spaced angles: minimum {minimum(two_angles):.3f}°. The plane and full-orientation metrics are different.", ha="center", fontsize=9)
    fig.subplots_adjust(left=.065, right=.95, top=.84, bottom=.13, wspace=.34)
    fig.savefig(args.output/"rotation_separation.png", dpi=150)
    fig.savefig(args.output/"rotation_separation.pdf")
    plt.close(fig)

    result = {"scheme": "uniform", "rotation_seed": args.seed,
              "source": {"script": "scripts/plot_rotations.py", "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
              "interpretation": "Measured finite-code separation, not a claim of global optimality.",
              "so2": {"config": planar.to_dict(), "minimum_degrees": minimum(two_angles), "pairwise_degrees": two_angles.tolist()},
              "embedded_planes": {"config": embedded.to_dict(), "minimum_degrees": minimum(plane_angles), "pairwise_degrees": plane_angles.tolist()},
              "so3": {"config": full.to_dict(), "minimum_degrees": minimum(full_angles), "pairwise_degrees": full_angles.tolist()}}
    for name in ("rotation_planes.png", "rotation_planes.pdf", "rotation_separation.png", "rotation_separation.pdf"):
        result.setdefault("artifacts", {})[name] = hashlib.sha256((args.output/name).read_bytes()).hexdigest()
    (args.output/"rotation_design.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({name: result[name]["minimum_degrees"] for name in ("so2", "embedded_planes", "so3")}), flush=True)


if __name__ == "__main__":
    main()
