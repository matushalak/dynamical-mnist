"""Native JAX generation, compatible with jit, vmap, and autodiff."""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from .config import Dynamics
from ._core import (Sequence, coordinate_rows, derivative, initial_bounds,
                    parameter_table, rotation_table, topology)


def _is_traced(value):
    return isinstance(value, jax.core.Tracer)


def generate(images, labels, config: Dynamics = Dynamics(), *, key=None, initial_state=None):
    """Return native arrays, including canonical states and observation coordinates.

    Close over ``config`` or mark it static in ``jax.jit``. Split explicit PRNG
    keys for independent batches; the default is PRNGKey(0). Single ODE initial
    states are [B,D], coupled states [B,N,3], before burn-in. Torus initial states
    are phases [B,2] and ignore burn-in. Sines use configured phases and ignore
    the key. Eager invalid inputs/nonfinite trajectories raise. Under JAX
    transformations invalid sequences have NaN frames, states, gains, and
    observations. Static shape/dtype/configuration errors always raise.
    """
    images, labels = jnp.asarray(images), jnp.asarray(labels)
    if not jnp.issubdtype(images.dtype, jnp.floating):
        raise TypeError("images must be floating point, normalized to [0, 1]")
    if images.ndim == 4 and images.shape[1] == 1:
        images = images[:, 0]
    if images.ndim != 3 or any(size == 0 for size in images.shape):
        raise ValueError("images must have nonempty shape [B,H,W] or [B,1,H,W]")
    if not jnp.issubdtype(labels.dtype, jnp.integer):
        raise TypeError("labels must be integers")
    if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
        raise ValueError("labels must have shape [B]")
    valid_images = jnp.all(jnp.isfinite(images) & (images >= 0) & (images <= 1), axis=(1, 2))
    valid_labels = (labels >= 0) & (labels <= 9)
    if not _is_traced(valid_images) and not bool(jnp.all(valid_images)):
        raise ValueError("images must be finite and normalized to [0, 1]")
    if not _is_traced(valid_labels) and not bool(jnp.all(valid_labels)):
        raise ValueError("labels must lie in [0, 9]")
    images, labels = images.astype(jnp.float32), labels.astype(jnp.int32)
    valid = valid_images & valid_labels
    batch, height, width = images.shape
    rows = jnp.asarray(coordinate_rows(config, height), dtype=jnp.int32)
    adjacency, pixels = topology(config, height, width)
    adjacency = jnp.asarray(adjacency, dtype=jnp.float32)
    pixels = jnp.asarray(pixels, dtype=jnp.int32)
    times = jnp.arange(config.frames, dtype=jnp.float32) * config.dt

    def parameter(name):
        table = jnp.asarray(parameter_table(config, name), dtype=jnp.float32)
        return table[jnp.clip(labels, 0, 9)]

    if config.system == "sinusoid":
        if initial_state is not None:
            raise ValueError("sinusoids use configured phases instead of initial_state")
        frequency, amplitude, phase = (parameter(name)[:, None, :]
                                       for name in ("frequencies", "amplitudes", "phases"))
        states = amplitude * jnp.sin(2 * math.pi * frequency * times[None, :, None] + phase)
    else:
        dimensions = 2 if config.system == "torus" else config.dimensions
        shape = (batch, adjacency.shape[0], dimensions)
        public_shape = shape if config.is_coupled else (batch, dimensions)
        if initial_state is None:
            if key is None:
                key = jax.random.PRNGKey(0)
            low, high = (jnp.asarray(value, dtype=jnp.float32) for value in initial_bounds(config))
            state = jax.random.uniform(key, shape, dtype=jnp.float32) * (high - low) + low
        else:
            state = jnp.asarray(initial_state, dtype=jnp.float32)
            if state.shape != public_shape:
                raise ValueError(f"initial_state must have shape {public_shape}")
            finite = jnp.all(jnp.isfinite(state))
            if not _is_traced(finite) and not bool(finite):
                raise ValueError("initial_state must be finite")
            if not config.is_coupled:
                state = state[:, None, :]
        if config.system == "torus":
            phase = jnp.remainder(state[:, 0], 2 * math.pi)
            theta = phase[:, 0, None] + 2 * math.pi * parameter("frequency1")[:, None] * times
            phi = phase[:, 1, None] + 2 * math.pi * parameter("frequency2")[:, None] * times
            major, minor = (parameter(name)[:, None] for name in ("major_radius", "minor_radius"))
            radial = major + minor * jnp.cos(theta)
            states = jnp.stack((radial * jnp.cos(phi), radial * jnp.sin(phi), minor * jnp.sin(theta)), axis=-1)
        else:
            parameters = {name: parameter(name)[:, None] for name in config.parameters}
            connected = (jnp.sum(adjacency, axis=1) > 0).astype(jnp.float32)
            h = config.dt / config.substeps

            def rhs(value):
                return derivative(config, value, parameters, adjacency, connected, jnp.stack)

            def step(value):
                k1 = rhs(value)
                k2 = rhs(value + h * k1 / 2)
                k3 = rhs(value + h * k2 / 2)
                k4 = rhs(value + h * k3)
                return value + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

            state = jax.lax.fori_loop(0, config.burn_in, lambda _, value: step(value), state)

            def advance(value, _):
                value = jax.lax.fori_loop(0, config.substeps, lambda _, current: step(current), value)
                return value, value

            _, tail = jax.lax.scan(advance, state, xs=None, length=config.frames - 1)
            states = jnp.concatenate((state[None], tail), axis=0).swapaxes(0, 1)
            if not config.is_coupled:
                states = states[:, :, 0]
    if config.system == "sinusoid":
        observations = states / math.sqrt(config.dimensions) if config.has_rotation else states
    else:
        center, scale = jnp.asarray(config.center, jnp.float32), jnp.asarray(config.scale, jnp.float32)
        observations = ((states[..., 0] - center[0]) / scale[0] if config.is_coupled
                        else (states - center) / scale)
    if config.embed_3d:
        observations = jnp.concatenate((observations, jnp.zeros_like(observations[..., :1])), axis=-1)
    if config.has_rotation:
        rotations = jnp.asarray(rotation_table(config), dtype=jnp.float32)[jnp.clip(labels, 0, 9)]
        observations = observations @ jnp.swapaxes(rotations, 1, 2)
    finite = jnp.all(jnp.isfinite(states), axis=tuple(range(1, states.ndim))) & jnp.all(
        jnp.isfinite(observations), axis=(1, 2))
    if not _is_traced(finite) and not bool(jnp.all(finite)):
        raise FloatingPointError("states or observations diverged; reduce integration step or adjust parameters / scale")
    valid = valid & finite
    states = jnp.where(valid.reshape((batch,) + (1,) * (states.ndim - 1)), states, jnp.nan)
    observations = jnp.where(valid[:, None, None], observations, jnp.nan)
    signal = observations if config.system == "sinusoid" else jnp.tanh(observations)
    if config.system == "sinusoid" and config.has_rotation:
        signal = jnp.clip(signal, -1, 1)  # Roundoff guard; preserve raw observations.
    gains = config.floor + (1 - config.floor) * (1 + signal) / 2
    if config.layout == "rgb":
        frames = images[:, None, None] * gains[:, :, :, None, None]
    else:
        pixel_gains = gains[:, :, pixels] if config.is_coupled else gains[:, :, rows, None]
        frames = images[:, None, None] * pixel_gains[:, :, None]
    return Sequence(frames, labels, times, states, gains, observations)
