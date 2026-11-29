"""Reproducible NumPy reference generation, without framework dependencies."""

import math
import numpy as np

from ._core import (Sequence, coordinate_rows, derivative, initial_bounds,
                    parameter_table, rotation_table, topology, validate_inputs,
                    validate_seed)
from .config import Dynamics


def generate(images, labels, config=Dynamics(), *, seed=0, initial_state=None):
    """Generate static templates modulated by bounded coordinate intensities.

    Images are normalized floats [B,H,W] or [B,1,H,W]; labels are integers [B].
    ODE initial states are [B,D], or [B,N,3] for coupled systems, before burn-in.
    Torus initial states are two phases [B,2] in radians, although returned states
    are the canonical three-dimensional embedding. Analytic sinusoids and torus
    ignore burn-in. Private random generators never change global random state.
    """
    images, labels = validate_inputs(images, labels)
    seed = validate_seed(seed)
    batch, height, width = images.shape
    rows = coordinate_rows(config, height)
    adjacency, pixels = topology(config, height, width)
    times = np.arange(config.frames, dtype=np.float32) * np.float32(config.dt)

    def parameter(name):
        return parameter_table(config, name)[labels]

    if config.system == "sinusoid":
        if initial_state is not None:
            raise ValueError("sinusoids use configured phases instead of initial_state")
        frequency, amplitude, phase = (parameter(name)[:, None, :]
                                       for name in ("frequencies", "amplitudes", "phases"))
        states = amplitude * np.sin(np.float32(2 * np.pi) * frequency * times[None, :, None] + phase)
    else:
        dimensions = 2 if config.system == "torus" else config.dimensions
        shape = (batch, len(adjacency), dimensions)
        public_shape = shape if config.is_coupled else (batch, dimensions)
        if initial_state is None:
            rng = np.random.default_rng(seed)
            low, high = initial_bounds(config)
            state = rng.uniform(low, high, size=shape).astype(np.float32)
        else:
            state = np.array(initial_state, dtype=np.float32, copy=True)
            if state.shape != public_shape or not np.isfinite(state).all():
                raise ValueError(f"initial_state must be finite with shape {public_shape}")
            if not config.is_coupled:
                state = state[:, None, :]
        if config.system == "torus":
            # Phase wrapping is analytic, keeps very large finite inputs bounded,
            # and is differentiable almost everywhere in the native backends.
            phase = np.remainder(state[:, 0], np.float32(2 * np.pi))
            theta = phase[:, 0, None] + np.float32(2 * np.pi) * parameter("frequency1")[:, None] * times
            phi = phase[:, 1, None] + np.float32(2 * np.pi) * parameter("frequency2")[:, None] * times
            major, minor = (parameter(name)[:, None] for name in ("major_radius", "minor_radius"))
            radial = major + minor * np.cos(theta)
            states = np.stack((radial * np.cos(phi), radial * np.sin(phi), minor * np.sin(theta)), axis=-1)
        else:
            parameters = {name: parameter(name)[:, None] for name in config.parameters}
            connected = (adjacency.sum(axis=1) > 0).astype(np.float32)
            h = np.float32(config.dt / config.substeps)

            def rhs(value):
                return derivative(config, value, parameters, adjacency, connected, np.stack)

            def step(value):
                k1 = rhs(value)
                k2 = rhs(value + h * k1 / 2)
                k3 = rhs(value + h * k2 / 2)
                k4 = rhs(value + h * k3)
                result = value + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                if not np.isfinite(result).all():
                    raise FloatingPointError("ODE integration diverged; reduce dt / substeps or parameter magnitudes")
                return result

            with np.errstate(over="ignore", invalid="ignore"):
                for _ in range(config.burn_in):
                    state = step(state)
                trajectory = [state]
                for _ in range(config.frames - 1):
                    for _ in range(config.substeps):
                        state = step(state)
                    trajectory.append(state)
            states = np.stack(trajectory, axis=1)
            if not config.is_coupled:
                states = states[:, :, 0]

    with np.errstate(over="ignore", invalid="ignore"):
        if config.system == "sinusoid":
            observations = states / math.sqrt(config.dimensions) if config.has_rotation else states
        else:
            center, scale = np.asarray(config.center, np.float32), np.asarray(config.scale, np.float32)
            observations = ((states[..., 0] - center[0]) / scale[0] if config.is_coupled
                            else (states - center) / scale)
        if config.embed_3d:
            observations = np.concatenate((observations, np.zeros_like(observations[..., :1])), axis=-1)
        if config.has_rotation:
            rotations = rotation_table(config)[labels]
            observations = observations @ rotations.swapaxes(1, 2)
    if not np.isfinite(states).all() or not np.isfinite(observations).all():
        raise FloatingPointError("states or normalized observations overflowed; adjust parameters, center, or scale")
    signal = observations if config.system == "sinusoid" else np.tanh(observations)
    if config.system == "sinusoid" and config.has_rotation:
        signal = np.clip(signal, -1, 1)  # Roundoff guard; states/observations stay untouched.
    gains = config.floor + (1 - config.floor) * (1 + signal) / 2
    if config.layout == "rgb":
        frames = images[:, None, None] * gains[:, :, :, None, None]
    else:
        pixel_gains = gains[:, :, pixels] if config.is_coupled else gains[:, :, rows, None]
        frames = images[:, None, None] * pixel_gains[:, :, None]
    return Sequence(frames.astype(np.float32, copy=False), labels, times,
                    states.astype(np.float32, copy=False), gains.astype(np.float32, copy=False),
                    observations.astype(np.float32, copy=False))
