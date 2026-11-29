import numpy as np
import pytest

from dynamical_mnist import Dynamics


@pytest.fixture
def templates():
    images = np.zeros((3, 8, 8), dtype=np.float32)
    images[:, 1:7, 2:6] = np.linspace(0.1, 1.0, 24).reshape(6, 4)
    labels = np.array([0, 4, 9], dtype=np.int64)
    return images, labels


_CASES = [("sinusoid", layout) for layout in ("global", "halves", "thirds", "rgb")]
_CASES += [(system, layout) for system in ("lorenz", "rossler") for layout in ("global", "halves", "thirds", "rgb")]
_CASES += [("local", "patches"), ("hierarchical", "patches")]
_CASES += [(system, layout) for system in ("vanderpol", "fitzhugh_nagumo")
           for layout in ("global", "halves")]
_CASES += [("torus", layout) for layout in ("global", "halves", "thirds", "rgb")]


@pytest.fixture(params=_CASES, ids=["-".join(case) for case in _CASES])
def generation_case(request):
    system, layout = request.param
    arguments = dict(system=system, layout=layout, frames=5, dt=.02, substeps=2, burn_in=3, grid=(2, 2))
    if system == "sinusoid":
        dimension = {"global": 1, "halves": 2, "thirds": 3, "rgb": 3}[layout]
        arguments.update(frequencies=tuple(np.linspace(.4, 1.1, dimension)),
                         amplitudes=tuple(np.linspace(.4, .9, dimension)),
                         phases=tuple(np.linspace(-.8, .7, dimension)),
                         class_parameters={4: {"frequencies": 1.3, "amplitudes": .25}})
        state = None
    else:
        overrides = {"rossler": {"a": .275}, "vanderpol": {"mu": 2.},
                     "fitzhugh_nagumo": {"current": .7},
                     "torus": {"major_radius": 2.5, "frequency2": .4}}
        arguments["class_parameters"] = {4: overrides.get(system, {"rho": 31.})}
        if system in {"vanderpol", "fitzhugh_nagumo", "torus"}:
            state = np.random.default_rng(41).uniform(-1, 2, (3, 2)).astype(np.float32)
        else:
            shape = (3, 4, 3) if system == "local" else (3, 6, 3) if system == "hierarchical" else (3, 3)
            state = np.random.default_rng(41).uniform([-1, -1, .2], [2, 2, 4], shape).astype(np.float32)
    return Dynamics(**arguments), state


@pytest.fixture(params=[("sinusoid", 2, "halves"), ("sinusoid", 3, "rgb"),
                       ("lorenz", 3, "thirds"), ("vanderpol", 2, "halves"),
                       ("fitzhugh_nagumo", 2, "global"), ("torus", 3, "rgb")],
                ids=lambda value: f"rotated-{value[0]}-{value[1]}d")
def rotated_case(request):
    system, dimension, layout = request.param
    kwargs = dict(system=system, layout=layout, frames=4, burn_in=3,
                  class_rotations="random", rotation_seed=31)
    if system == "sinusoid":
        kwargs.update(frequencies=tuple(np.linspace(.4, .9, dimension)),
                      amplitudes=tuple(np.linspace(.4, .8, dimension)),
                      phases=tuple(np.linspace(.2, .6, dimension)))
        state = None
    else:
        initial_dimension = 2 if system == "torus" else dimension
        state = np.random.default_rng(32).uniform(.3, 1.2, (3, initial_dimension)).astype(np.float32)
    return Dynamics(**kwargs), state
