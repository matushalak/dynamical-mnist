"""Native PyTorch generation and a deterministic map-style Dataset."""
from __future__ import annotations

import math
import operator

import torch
from torch.utils.data import Dataset

from .config import Dynamics
from ._core import (Sequence, coordinate_rows, derivative, initial_bounds, parameter_table,
                    rotation_table, topology, validate_seed)


def _inputs(images, labels):
    images = torch.as_tensor(images)
    if not images.is_floating_point():
        raise TypeError("images must be floating point, normalized to [0, 1]")
    if images.ndim == 4 and images.shape[1] == 1:
        images = images[:, 0]
    if images.ndim != 3 or any(size == 0 for size in images.shape):
        raise ValueError("images must have nonempty shape [B,H,W] or [B,1,H,W]")
    labels = torch.as_tensor(labels, device=images.device)
    if labels.dtype == torch.bool or labels.is_floating_point() or labels.is_complex():
        raise TypeError("labels must be integers")
    if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
        raise ValueError("labels must have shape [B]")
    if not bool(torch.isfinite(images).all()) or bool(((images < 0) | (images > 1)).any()):
        raise ValueError("images must be finite and normalized to [0, 1]")
    if bool(((labels < 0) | (labels > 9)).any()):
        raise ValueError("labels must lie in [0, 9]")
    return images.to(torch.float32), labels.to(torch.int64)


def generate(images, labels, config: Dynamics = Dynamics(), *, seed=0, initial_state=None):
    """Return native tensors on the image device, with differentiable readouts.

    Explicit ODE initial states are [B,D], or [B,N,3] for coupled systems, before
    burn-in. Torus initial states are phases [B,2] in radians. Analytic systems
    ignore burn-in. A private CPU RNG leaves global random state unchanged.
    Nonfinite states or observations raise FloatingPointError.
    """
    images, labels = _inputs(images, labels)
    seed = validate_seed(seed)
    batch, height, width = images.shape
    device = images.device
    rows = torch.as_tensor(coordinate_rows(config, height), dtype=torch.int64, device=device)
    adjacency, pixels = topology(config, height, width)
    adjacency = torch.as_tensor(adjacency, dtype=torch.float32, device=device)
    pixels = torch.as_tensor(pixels, dtype=torch.int64, device=device)
    times = torch.arange(config.frames, dtype=torch.float32, device=device) * config.dt

    def parameter(name):
        return torch.as_tensor(parameter_table(config, name), device=device)[labels]

    if config.system == "sinusoid":
        if initial_state is not None:
            raise ValueError("sinusoids use configured phases instead of initial_state")
        frequency, amplitude, phase = (parameter(name)[:, None, :]
                                       for name in ("frequencies", "amplitudes", "phases"))
        states = amplitude * torch.sin(2 * math.pi * frequency * times[None, :, None] + phase)
    else:
        dimensions = 2 if config.system == "torus" else config.dimensions
        shape = (batch, adjacency.shape[0], dimensions)
        public_shape = shape if config.is_coupled else (batch, dimensions)
        if initial_state is None:
            generator = torch.Generator(device="cpu").manual_seed(seed)
            low, high = (torch.as_tensor(v, device=device) for v in initial_bounds(config))
            state = torch.rand(shape, generator=generator, dtype=torch.float32).to(device) * (high - low) + low
        else:
            state = torch.as_tensor(initial_state, dtype=torch.float32, device=device)
            if state.shape != public_shape or not bool(torch.isfinite(state).all()):
                raise ValueError(f"initial_state must be finite with shape {public_shape}")
            if not config.is_coupled:
                state = state[:, None, :]
        if config.system == "torus":
            phase = torch.remainder(state[:, 0], 2 * math.pi)
            theta = phase[:, 0, None] + 2 * math.pi * parameter("frequency1")[:, None] * times
            phi = phase[:, 1, None] + 2 * math.pi * parameter("frequency2")[:, None] * times
            major, minor = (parameter(name)[:, None] for name in ("major_radius", "minor_radius"))
            radial = major + minor * torch.cos(theta)
            states = torch.stack((radial * torch.cos(phi), radial * torch.sin(phi), minor * torch.sin(theta)), dim=-1)
        else:
            parameters = {name: parameter(name)[:, None] for name in config.parameters}
            connected = (adjacency.sum(dim=1) > 0).to(torch.float32)
            h = config.dt / config.substeps

            def rhs(value):
                return derivative(config, value, parameters, adjacency, connected, torch.stack)

            def step(value):
                k1 = rhs(value)
                k2 = rhs(value + h * k1 / 2)
                k3 = rhs(value + h * k2 / 2)
                k4 = rhs(value + h * k3)
                return value + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

            for _ in range(config.burn_in):
                state = step(state)
            trajectory = [state]
            for _ in range(config.frames - 1):
                for _ in range(config.substeps):
                    state = step(state)
                trajectory.append(state)
            states = torch.stack(trajectory, dim=1)
            if not config.is_coupled:
                states = states[:, :, 0]
    if config.system == "sinusoid":
        observations = states / math.sqrt(config.dimensions) if config.has_rotation else states
    else:
        center = torch.tensor(config.center, dtype=torch.float32, device=device)
        scale = torch.tensor(config.scale, dtype=torch.float32, device=device)
        observations = ((states[..., 0] - center[0]) / scale[0] if config.is_coupled
                        else (states - center) / scale)
    if config.embed_3d:
        observations = torch.cat((observations, torch.zeros_like(observations[..., :1])), dim=-1)
    if config.has_rotation:
        rotations = torch.as_tensor(rotation_table(config), device=device)[labels]
        observations = observations @ rotations.transpose(1, 2)
    if not bool(torch.isfinite(states).all()) or not bool(torch.isfinite(observations).all()):
        raise FloatingPointError("states or observations diverged; reduce integration step or adjust parameters / scale")
    signal = observations if config.system == "sinusoid" else torch.tanh(observations)
    if config.system == "sinusoid" and config.has_rotation:
        signal = torch.clamp(signal, -1, 1)  # Roundoff guard; preserve raw observations.
    gains = config.floor + (1 - config.floor) * (1 + signal) / 2
    if config.layout == "rgb":
        frames = images[:, None, None] * gains[:, :, :, None, None]
    else:
        pixel_gains = gains[:, :, pixels] if config.is_coupled else gains[:, :, rows, None]
        frames = images[:, None, None] * pixel_gains[:, :, None]
    return Sequence(frames, labels, times, states, gains, observations)


class DynamicalMNIST(Dataset):
    """Deterministic sequences over in-memory templates and categorical labels.

    Samples are dicts with frames [T,C,H,W], label scalar, times [T], states,
    gains, and observations. Seed (seed+i)%2**63 makes trajectories independent
    of access order and DataLoader scheduling. Keep templates on CPU for workers.
    """

    def __init__(self, images, labels, config: Dynamics = Dynamics(), *, seed=0):
        self.images, self.labels = _inputs(images, labels)
        self.config = config
        self.seed = validate_seed(seed)

    def __len__(self):
        return self.images.shape[0]

    def __getitem__(self, index):
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        sequence = generate(self.images[index:index + 1], self.labels[index:index + 1], self.config,
                            seed=(self.seed + index) % 2**63)
        return {"frames": sequence.frames[0], "label": sequence.labels[0], "times": sequence.times,
                "states": sequence.states[0], "gains": sequence.gains[0],
                "observations": sequence.observations[0]}
