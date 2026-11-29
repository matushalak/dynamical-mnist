"""Validated, immutable configuration shared by all generation backends."""

from collections.abc import Mapping
from dataclasses import dataclass, fields
import math
from numbers import Integral, Real

import numpy as np


class FrozenMap(Mapping):
    """A copied, hashable mapping; suitable for static JAX configuration."""

    __slots__ = ("_entries",)

    def __init__(self, values=()):
        object.__setattr__(self, "_entries", tuple(dict(values).items()))

    def __setattr__(self, name, value):
        raise TypeError("configuration mappings are immutable")

    def __delattr__(self, name):
        raise TypeError("configuration mappings are immutable")

    def __getitem__(self, key):
        for name, value in self._entries:
            if name == key:
                return value
        raise KeyError(key)

    def __iter__(self):
        return (name for name, _ in self._entries)

    def __len__(self):
        return len(self._entries)

    def __hash__(self):
        return hash(frozenset(self._entries))

    def __repr__(self):
        return repr(dict(self._entries))

    def __reduce__(self):
        return type(self), (dict(self._entries),)

    def __deepcopy__(self, memo):
        return self


_FLOAT32 = np.finfo(np.float32)
_ROSSLER_PRESETS = {"periodic": 0.08, "period2": 0.25, "period4": 0.275, "chaotic": 0.30}
_PLANAR_SYSTEMS = {"vanderpol", "fitzhugh_nagumo"}
_SYSTEMS = {"sinusoid", "torus", "rossler", "lorenz", "local", "hierarchical"} | _PLANAR_SYSTEMS


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must contain finite real numbers")
    value = float(value)
    if abs(value) > float(_FLOAT32.max):
        raise ValueError(f"{name} must be representable in float32")
    return value


def _vector(value, name, dimensions=None):
    if isinstance(value, Real):
        result = (_number(value, name),)
    else:
        try:
            result = tuple(_number(v, name) for v in value)
        except TypeError as exc:
            raise ValueError(f"{name} must be a scalar or a coordinate vector") from exc
    if dimensions is None:
        if len(result) not in (1, 2, 3):
            raise ValueError(f"{name} must contain one, two, or three coordinates")
    elif len(result) == 1:
        result = result * dimensions
    elif len(result) != dimensions:
        raise ValueError(f"{name} must be scalar or have {dimensions} coordinates")
    return result


def _mapping(value, name):
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return dict(value)


def _check_parameter(name, value):
    if name in {"frequencies", "rho", "coupling"} and min(value) < 0:
        raise ValueError(f"{name} must be nonnegative")
    if name in {"sigma", "beta", "tau", "frequency1", "frequency2", "major_radius", "minor_radius"} and min(value) <= 0:
        raise ValueError(f"{name} must be positive")
    if name == "amplitudes" and not all(0 <= v <= 1 for v in value):
        raise ValueError("amplitudes must lie in [0, 1]")


def _digit(value, name):
    if isinstance(value, str) and value in tuple(str(i) for i in range(10)):
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value <= 9:
        raise ValueError(f"{name} keys must be categorical digits in [0, 9]")
    return int(value)


def _rotation(value, dimensions):
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("rotation must be a finite square matrix") from exc
    if matrix.shape != (dimensions, dimensions) or not np.isfinite(matrix).all():
        raise ValueError(f"rotation must have finite shape {(dimensions, dimensions)}")
    if not np.allclose(matrix.T @ matrix, np.eye(dimensions), rtol=0, atol=2e-6) or not np.isclose(
        np.linalg.det(matrix), 1.0, rtol=0, atol=2e-6
    ):
        raise ValueError("rotation must be orthogonal with determinant +1 (a proper rotation)")
    return tuple(tuple(float(v) for v in row) for row in matrix.astype(np.float32))


def _random_rotations(dimensions, seed):
    """Haar SO(D) from sign-corrected Gaussian QR, using a private generator."""
    rng = np.random.default_rng(seed)
    result = {}
    for digit in range(10):
        q, r = np.linalg.qr(rng.normal(size=(dimensions, dimensions)))
        q = q * np.where(np.diag(r) >= 0, 1.0, -1.0)[None, :]
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        result[digit] = _rotation(q, dimensions)
    return result


@dataclass(frozen=True)
class Dynamics:
    """A dynamical system and a separate fixed observation layout.

    Frequencies are cycles per simulation-time unit; phases are radians.
    ``burn_in`` counts RK4 steps of duration ``dt / substeps`` and applies only
    to ODEs. Class overrides are flat dictionaries, e.g. ``{3: {'rho': 35}}``.
    Preset names describe reference Rössler regimes, not guaranteed behavior for
    every initial state, numerical step, or overridden parameter.

    Shared/class rotations act on normalized observation coordinates, not on the
    canonical dynamics. Class matrices override the shared matrix. 'uniform'
    uses fixed well-separated orientation codes, selected for the observation
    geometry; these are not claimed to be globally optimal packings. 'random'
    uses seeded Haar SO(2)/SO(3) draws. Both modes store the actual matrices.
    Rotated sinusoids use a fixed sqrt(D) divisor before rotation; only their
    gain conversion clamps roundoff outside [-1,1], preserving raw observations.
    ``embed_3d=True`` pads normalized 2D coordinates with zero before an optional
    SO(3) rotation. Canonical states and initial states stay 2D; observation
    coordinates become 3D. The sine divisor still uses its two canonical signals.
    """

    system: str = "sinusoid"
    layout: str = "global"
    frames: int = 64
    dt: float = 0.04
    substeps: int = 4
    burn_in: int = 100
    frequencies: tuple[float, ...] = (1.0,)
    amplitudes: tuple[float, ...] = (1.0,)
    phases: tuple[float, ...] = (0.0,)
    parameters: Mapping | None = None
    class_parameters: Mapping | None = None
    preset: str | None = None
    floor: float = 0.2
    center: float | tuple[float, ...] | None = None
    scale: float | tuple[float, ...] | None = None
    grid: tuple[int, int] = (4, 4)
    rotation: tuple[tuple[float, ...], ...] | None = None
    class_rotations: Mapping | str | None = None
    rotation_seed: int = 0
    embed_3d: bool = False

    @property
    def dimensions(self):
        if self.system == "sinusoid":
            return len(self.frequencies)
        return 2 if self.system in _PLANAR_SYSTEMS else 3

    @property
    def observation_dimensions(self):
        return 3 if self.embed_3d else self.dimensions

    @property
    def is_coupled(self):
        return self.system in {"local", "hierarchical"}

    @property
    def is_ode(self):
        return self.system not in {"sinusoid", "torus"}

    @property
    def has_rotation(self):
        return self.rotation is not None or bool(self.class_rotations)

    def __post_init__(self):
        if self.system not in _SYSTEMS:
            raise ValueError(f"system must be one of {', '.join(sorted(_SYSTEMS))}")
        for name, minimum in (("frames", 1), ("substeps", 1), ("burn_in", 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
            object.__setattr__(self, name, int(value))
        for name in ("dt", "floor"):
            value = _number(getattr(self, name), name)
            if value < float(_FLOAT32.tiny):
                raise ValueError(f"{name} must be a positive normal float32 value")
            object.__setattr__(self, name, value)
        if self.floor > 1:
            raise ValueError("floor must lie in (0, 1]")
        if self.is_ode:
            if self.dt / self.substeps > 0.010000000001:
                raise ValueError("ODE integration requires dt / substeps <= 0.01; increase substeps")
            if self.dt / self.substeps < float(_FLOAT32.tiny):
                raise ValueError("dt / substeps must be a positive normal float32 value")
        if not isinstance(self.grid, (tuple, list)) or len(self.grid) != 2 or any(
            isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in self.grid
        ):
            raise ValueError("grid must contain two positive integers")
        object.__setattr__(self, "grid", tuple(int(v) for v in self.grid))

        frequency = _vector(self.frequencies, "frequencies")
        object.__setattr__(self, "frequencies", frequency)
        for name in ("amplitudes", "phases"):
            object.__setattr__(self, name, _vector(getattr(self, name), name, len(frequency)))
        for name in ("frequencies", "amplitudes", "phases"):
            _check_parameter(name, getattr(self, name))

        if not isinstance(self.embed_3d, bool):
            raise ValueError("embed_3d must be a boolean")
        if self.embed_3d and (self.is_coupled or self.dimensions != 2):
            raise ValueError("embed_3d requires a single system with two canonical coordinates")

        if self.is_coupled and self.layout == "global":
            object.__setattr__(self, "layout", "patches")
        if self.is_coupled:
            if self.layout != "patches":
                raise ValueError("coupled systems use layout='patches'")
        elif self.layout not in {"global", "halves", "thirds", "rgb"}:
            raise ValueError("single systems use layout global, halves, thirds, or rgb")
        if self.layout == "halves" and self.observation_dimensions < 2:
            raise ValueError("halves requires at least two signal coordinates")
        if self.layout in {"thirds", "rgb"} and self.observation_dimensions != 3:
            raise ValueError(f"{self.layout} requires three signal coordinates")

        if self.preset is not None and (self.system != "rossler" or self.preset not in _ROSSLER_PRESETS):
            raise ValueError("preset must be periodic, period2, period4, or chaotic, for system='rossler'")
        if self.system == "sinusoid":
            defaults = {}
            allowed = {"frequencies", "amplitudes", "phases"}
            if self.center is not None or self.scale is not None:
                raise ValueError("center and scale apply only to ODE and torus observation maps")
        elif self.system == "rossler":
            defaults = {"a": _ROSSLER_PRESETS[self.preset or "periodic"], "b": 0.3, "c": 4.9}
            allowed = set(defaults)
        elif self.system == "vanderpol":
            defaults = {"mu": 1.0}
            allowed = set(defaults)
        elif self.system == "fitzhugh_nagumo":
            defaults = {"a": 0.7, "b": 0.8, "tau": 12.5, "current": 0.5}
            allowed = set(defaults)
        elif self.system == "torus":
            defaults = {"frequency1": 0.25, "frequency2": 0.25 * math.sqrt(2),
                        "major_radius": 2.0, "minor_radius": 0.75}
            allowed = set(defaults)
        else:
            defaults = {"sigma": 10.0, "rho": 28.0, "beta": 8 / 3}
            if self.is_coupled:
                defaults["coupling"] = 1.0
            allowed = set(defaults)
        supplied = _mapping(self.parameters, "parameters")
        if set(supplied) - set(defaults):
            raise ValueError(f"unknown parameters: {sorted(set(supplied) - set(defaults))}")
        defaults.update(supplied)
        for name, value in defaults.items():
            defaults[name] = _number(value, name)
            _check_parameter(name, (defaults[name],))
        object.__setattr__(self, "parameters", FrozenMap(defaults))

        classes = {}
        for digit, overrides in _mapping(self.class_parameters, "class_parameters").items():
            digit = _digit(digit, "class_parameters")
            overrides = _mapping(overrides, f"class_parameters[{digit}]")
            if set(overrides) - allowed:
                raise ValueError(f"unknown class parameters: {sorted(set(overrides) - allowed)}")
            normalized = {}
            for name, value in overrides.items():
                value = _vector(value, name, self.dimensions) if self.system == "sinusoid" else _number(value, name)
                _check_parameter(name, value if isinstance(value, tuple) else (value,))
                normalized[name] = value
            classes[int(digit)] = FrozenMap(sorted(normalized.items()))
        object.__setattr__(self, "class_parameters", FrozenMap(sorted(classes.items())))

        for overrides in ({}, *self.class_parameters.values()):
            params = {**self.parameters, **overrides}
            if self.system == "vanderpol" and params["mu"] < 0:
                raise ValueError("vanderpol mu must be nonnegative")
            if self.system == "torus" and params["major_radius"] <= params["minor_radius"]:
                raise ValueError("torus requires major_radius > minor_radius > 0")

        if self.system != "sinusoid":
            default_center = (0.0, 0.0, 25.0) if self.system in {"lorenz", "local", "hierarchical"} else 0.0
            default_scale = {"rossler": 10.0, "vanderpol": (2.0, 2.0),
                             "fitzhugh_nagumo": (2.0, 1.0), "torus": (2.75, 2.75, 0.75)}.get(self.system, 15.0)
            center = _vector(default_center if self.center is None else self.center, "center", self.dimensions)
            scale = _vector(default_scale if self.scale is None else self.scale, "scale", self.dimensions)
            if min(scale) < float(_FLOAT32.tiny):
                raise ValueError("scale must contain positive normal float32 values")
            object.__setattr__(self, "center", center)
            object.__setattr__(self, "scale", scale)
        final_time = self.dt * max(self.frames - 1, 1)
        if not math.isfinite(final_time) or final_time > float(_FLOAT32.max):
            raise ValueError("sequence times must be representable in float32")
        if self.system == "sinusoid":
            for overrides in ({}, *self.class_parameters.values()):
                freq = overrides.get("frequencies", self.frequencies)
                phase = overrides.get("phases", self.phases)
                if 2 * math.pi * max(freq) * max(final_time, 1) + max(map(abs, phase)) > float(_FLOAT32.max) / 2:
                    raise ValueError("sinusoidal angles must be representable in float32")
        if self.system == "torus":
            for overrides in ({}, *self.class_parameters.values()):
                params = {**self.parameters, **overrides}
                if params["major_radius"] + params["minor_radius"] > float(_FLOAT32.max) / 2:
                    raise ValueError("torus radii must fit within float32")
                if 2 * math.pi * max(params["frequency1"], params["frequency2"]) * max(final_time, 1) > float(_FLOAT32.max) / 4:
                    raise ValueError("torus phase advances must be representable in float32")

        if isinstance(self.rotation_seed, bool) or not isinstance(self.rotation_seed, Integral) or not 0 <= self.rotation_seed < 2**63:
            raise ValueError("rotation_seed must be an integer in [0, 2**63)")
        object.__setattr__(self, "rotation_seed", int(self.rotation_seed))
        if self.has_rotation and (self.is_coupled or self.observation_dimensions not in (2, 3)):
            raise ValueError("rotations require a single system with two or three coordinates")
        if self.rotation is not None:
            object.__setattr__(self, "rotation", _rotation(self.rotation, self.observation_dimensions))
        if isinstance(self.class_rotations, str):
            if self.class_rotations == "random":
                rotations = _random_rotations(self.observation_dimensions, self.rotation_seed)
            elif self.class_rotations == "uniform":
                from .rotations import uniform_rotations
                rotations = {_digit(digit, "class_rotations"): _rotation(matrix, self.observation_dimensions)
                             for digit, matrix in uniform_rotations(
                                 self.observation_dimensions, self.rotation_seed, planar=self.embed_3d).items()}
            else:
                raise ValueError("class_rotations must be a mapping, 'uniform', or 'random'")
        else:
            rotations = {_digit(digit, "class_rotations"): _rotation(matrix, self.observation_dimensions)
                         for digit, matrix in _mapping(self.class_rotations, "class_rotations").items()}
        object.__setattr__(self, "class_rotations", FrozenMap(sorted(rotations.items())))

    def to_dict(self):
        """Return ordinary JSON-serializable containers, suitable for reproduction."""
        def plain(value):
            if isinstance(value, Mapping):
                return {key: plain(item) for key, item in value.items()}
            if isinstance(value, tuple):
                return [plain(item) for item in value]
            return value
        return {field.name: plain(getattr(self, field.name)) for field in fields(self)}
