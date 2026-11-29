"""Backend-independent configuration tables, layouts, and graph construction."""

from numbers import Integral
from typing import Any, NamedTuple
import numpy as np

from .config import Dynamics


class Sequence(NamedTuple):
    """Frames [B,T,C,H,W], labels [B], times [T], states, gains, observations.

    Single-system states have shape [B,T,D]; observations/gains are [B,T,O],
    with O=3 when a canonical 2D system is embedded in 3D, otherwise O=D.
    Coupled states are [B,T,N,3]
    and gains [B,T,N]; the graph includes hidden root/coarse nodes in a hierarchy.
    Sinusoidal states are the emitted amplitude-scaled signal coordinates.
    Observations have the same shape as gains: normalized, rotated coordinates
    before the bounded gain map. Canonical states are never rotated or clipped.
    """

    frames: Any
    labels: Any
    times: Any
    states: Any
    gains: Any
    observations: Any


def parameter_table(config, name):
    """Ten class rows; coordinates are columns only for sinusoidal parameters."""
    default = getattr(config, name) if config.system == "sinusoid" else config.parameters[name]
    return np.asarray([config.class_parameters.get(digit, {}).get(name, default)
                       for digit in range(10)], dtype=np.float32)


def rotation_table(config):
    """Class readout rotations; class entries override the shared rotation."""
    default = np.eye(config.observation_dimensions) if config.rotation is None else config.rotation
    return np.asarray([config.class_rotations.get(digit, default) for digit in range(10)], dtype=np.float32)


def derivative(config, value, parameters, adjacency, connected, stack):
    """ODE arithmetic on native arrays; ``stack`` is the backend's own operation."""
    x, y = value[..., 0], value[..., 1]
    if config.system == "vanderpol":
        return stack((y, parameters["mu"] * (1 - x * x) * y - x), -1)
    if config.system == "fitzhugh_nagumo":
        a, b, tau, current = (parameters[name] for name in ("a", "b", "tau", "current"))
        return stack((x - x * x * x / 3 - y + current, (x + a - b * y) / tau), -1)
    z = value[..., 2]
    if config.system == "rossler":
        a, b, c = (parameters[name] for name in ("a", "b", "c"))
        return stack((-y - z, x + a * y, b * x + z * (x - c)), -1)
    sigma, rho, beta = (parameters[name] for name in ("sigma", "rho", "beta"))
    dx = sigma * (y - x)
    if config.is_coupled:
        dx = dx + parameters["coupling"] * (x @ adjacency.T - connected * x)
    return stack((dx, x * (rho - z) - y, x * y - beta * z), -1)


def coordinate_rows(config, height):
    """Fixed top-to-bottom coordinate map for a band layout."""
    bands = {"global": 1, "halves": 2, "thirds": 3}.get(config.layout, 1)
    if height < bands:
        raise ValueError(f"layout='{config.layout}' requires image height >= {bands}")
    return np.minimum(np.arange(height, dtype=np.int64) * bands // height, bands - 1)


def topology(config: Dynamics, height: int, width: int):
    """Return row-normalized neighbor weights and each pixel's oscillator index.

    A zero row denotes an isolated node; its diffusion term is zero. Hierarchy
    nodes are root, coarse cells, then leaves (row-major within each level).
    """
    if not config.is_coupled:
        return np.zeros((1, 1), np.float32), np.zeros((height, width), np.int64)
    rows, cols = config.grid
    if rows > height or cols > width:
        raise ValueError("grid cannot exceed the image height or width")
    leaves = rows * cols
    if config.system == "local":
        offset = 0
        adjacency = np.zeros((leaves, leaves), np.float32)
        for row in range(rows):
            for col in range(cols):
                node = row * cols + col
                for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                    if 0 <= r < rows and 0 <= c < cols:
                        adjacency[node, r * cols + c] = 1
    else:
        coarse_rows, coarse_cols = (rows + 1) // 2, (cols + 1) // 2
        coarse = coarse_rows * coarse_cols
        offset = 1 + coarse
        adjacency = np.zeros((offset + leaves, offset + leaves), np.float32)
        adjacency[0, 1:offset] = 1
        adjacency[1:offset, 0] = 1
        for row in range(rows):
            for col in range(cols):
                parent = 1 + (row // 2) * coarse_cols + col // 2
                child = offset + row * cols + col
                adjacency[parent, child] = adjacency[child, parent] = 1
    adjacency /= np.maximum(adjacency.sum(axis=1, keepdims=True), 1)
    pixel_rows = np.arange(height) * rows // height
    pixel_cols = np.arange(width) * cols // width
    nodes = offset + pixel_rows[:, None] * cols + pixel_cols[None, :]
    return adjacency, nodes


def initial_bounds(config):
    """Seeded initialization boxes; explicit states bypass these distributions."""
    if config.system == "rossler":
        return np.full(3, 0.9, np.float32), np.full(3, 1.1, np.float32)
    if config.system == "vanderpol":
        return np.array([0.9, -0.1], np.float32), np.array([1.1, 0.1], np.float32)
    if config.system == "fitzhugh_nagumo":
        return np.array([-1.1, -0.1], np.float32), np.array([-0.9, 0.1], np.float32)
    if config.system == "torus":
        return np.zeros(2, np.float32), np.full(2, 2 * np.pi, np.float32)
    return np.array([-10, -10, 10], np.float32), np.array([10, 10, 30], np.float32)


def validate_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    return int(seed)


def validate_inputs(images, labels):
    images, labels = np.asarray(images), np.asarray(labels)
    if images.ndim == 4 and images.shape[1] == 1:
        images = images[:, 0]
    if images.ndim != 3 or any(n == 0 for n in images.shape):
        raise ValueError("images must have nonempty shape [B,H,W] or [B,1,H,W]")
    if images.dtype.kind != "f" or not np.isfinite(images).all() or np.any((images < 0) | (images > 1)):
        raise ValueError("images must be finite floating-point intensities in [0, 1]")
    if labels.shape != (images.shape[0],) or labels.dtype.kind not in "iu":
        raise ValueError("labels must be an integer array of shape [B]")
    if np.any((labels < 0) | (labels > 9)):
        raise ValueError("labels must be categorical digits in [0, 9]")
    return images.astype(np.float32, copy=False), labels.astype(np.int64, copy=True)
