"""Independent analytic/numerical references, randomness and class overrides."""
import subprocess
import sys

import numpy as np
import pytest

from dynamical_mnist import Dynamics, generate


def rhs(state, system, parameters, adjacency=None):
    if system == "vanderpol":
        x, y = np.moveaxis(state, -1, 0)
        return np.stack((y, parameters["mu"]*(1-x*x)*y-x), axis=-1)
    if system == "fitzhugh_nagumo":
        v, w = np.moveaxis(state, -1, 0)
        return np.stack((v-v**3/3-w+parameters["current"],
                         (v+parameters["a"]-parameters["b"]*w)/parameters["tau"]), axis=-1)
    x, y, z = np.moveaxis(state, -1, 0)
    if system == "rossler":
        derivative = np.stack((-y-z, x+parameters["a"]*y,
                               parameters["b"]*x+z*(x-parameters["c"])), axis=-1)
    else:
        dx = parameters["sigma"]*(y-x)
        if adjacency is not None:
            degree = adjacency.sum(-1)
            neighbors = np.divide(adjacency @ x, degree, out=np.zeros_like(x), where=degree > 0)
            dx = dx + parameters["coupling"]*np.where(degree > 0, neighbors-x, 0)
        derivative = np.stack((dx, x*(parameters["rho"]-z)-y, x*y-parameters["beta"]*z), axis=-1)
    return derivative


def reference_trajectory(initial, config, parameters, adjacency=None):
    state = np.asarray(initial, np.float64).copy()
    h = config.dt/config.substeps
    def step(value):
        f = lambda v: rhs(v, config.system, parameters, adjacency)
        k1 = f(value)
        k2 = f(value+h*k1/2)
        k3 = f(value+h*k2/2)
        k4 = f(value+h*k3)
        return value+h*(k1+2*k2+2*k3+k4)/6
    for _ in range(config.burn_in):
        state = step(state)
    states = [state.copy()]
    for _ in range(1, config.frames):
        for _ in range(config.substeps):
            state = step(state)
        states.append(state.copy())
    return np.stack(states)


@pytest.mark.parametrize("system,parameters", [
    ("lorenz", {"sigma": 10., "rho": 28., "beta": 8/3}),
    ("rossler", {"a": .25, "b": .3, "c": 4.9}),
])
def test_ode_matches_independent_float64_rk4_reference(system, parameters):
    config = Dynamics(system=system, parameters=parameters, layout="thirds", frames=12,
                      dt=.02, substeps=4, burn_in=7)
    initial = np.array([[1.2, -2.1, 3.4], [-.5, 1.4, .2]], np.float32)
    result = generate(np.ones((2, 6, 5), np.float32), np.array([0, 9]), config, initial_state=initial)
    expected = np.stack([reference_trajectory(value, config, parameters) for value in initial])
    np.testing.assert_allclose(result.states, expected, rtol=2e-5, atol=5e-6)


def test_lorenz_decay_solution_and_burn_in_step_units():
    config = Dynamics(system="lorenz", frames=21, dt=.04, substeps=4, burn_in=7)
    initial = np.array([[0., 0., 4.]], np.float32)
    result = generate(np.ones((1, 3, 3), np.float32), np.array([0]), config, initial_state=initial)
    physical_time = config.burn_in*config.dt/config.substeps + np.arange(config.frames)*config.dt
    np.testing.assert_allclose(result.states[0, :, 2], 4*np.exp(-(8/3)*physical_time), atol=2e-6, rtol=1e-6)
    np.testing.assert_array_equal(result.states[..., :2], 0)
    assert result.times[0] == 0


@pytest.mark.parametrize("system,nodes", [("local", 4), ("hierarchical", 6)])
def test_coupling_is_degree_normalized_neighbor_diffusion_in_x_only(system, nodes):
    adjacency = np.zeros((nodes, nodes))
    edges = [(0, 1), (0, 2), (1, 3), (2, 3)] if system == "local" else [(0, 1), (1, 2), (1, 3), (1, 4), (1, 5)]
    for a, b in edges:
        adjacency[a, b] = adjacency[b, a] = 1
    initial = np.stack((np.arange(nodes)+1., np.full(nodes, .2), np.full(nodes, 14.)), axis=-1).astype(np.float32)
    parameters = {"sigma": 10., "rho": 28., "beta": 8/3, "coupling": 2.}
    config = Dynamics(system=system, grid=(2, 2), parameters=parameters, frames=5, dt=.008, substeps=4, burn_in=0)
    result = generate(np.ones((1, 6, 6), np.float32), np.array([0]), config, initial_state=initial[None])
    expected = reference_trajectory(initial, config, parameters, adjacency)
    np.testing.assert_allclose(result.states[0], expected, rtol=2e-5, atol=4e-6)


def test_isolated_local_node_is_uncoupled_and_zero_coupling_nodes_are_independent():
    images, labels = np.ones((1, 4, 4), np.float32), np.array([0])
    initial = np.array([[1., 2., 13.]], np.float32)
    isolated = generate(images, labels, Dynamics(system="local", grid=(1, 1), parameters={"coupling": 3},
                         frames=4, burn_in=0), initial_state=initial[:, None])
    single = generate(images, labels, Dynamics(system="lorenz", frames=4, burn_in=0), initial_state=initial)
    np.testing.assert_allclose(isolated.states[:, :, 0], single.states, atol=1e-6)
    state = np.concatenate((initial[:, None], initial[:, None]+1), axis=1)
    independent = generate(images, labels, Dynamics(system="local", grid=(1, 2), parameters={"coupling": 0},
                           frames=4, burn_in=0), initial_state=state)
    for node in range(2):
        expected = generate(images, labels, Dynamics(system="lorenz", frames=4, burn_in=0), initial_state=state[:, node])
        np.testing.assert_allclose(independent.states[:, :, node], expected.states, atol=1e-6)


def test_sinusoid_class_parameters_broadcast_without_changing_dimension():
    config = Dynamics(system="sinusoid", frequencies=(.4, .9), amplitudes=(.5, 1), phases=(0, .7),
                      layout="halves", frames=7, dt=.03,
                      class_parameters={4: {"frequencies": 1.3, "amplitudes": .25, "phases": -.4}})
    result = generate(np.ones((2, 5, 4), np.float32), np.array([0, 4]), config)
    times = np.arange(7)[:, None]*.03
    baseline = np.array([.5, 1])*np.sin(2*np.pi*times*np.array([.4, .9]) + np.array([0, .7]))
    custom = np.broadcast_to(.25*np.sin(2*np.pi*times*1.3-.4), (7, 2))
    np.testing.assert_allclose(result.states, np.stack((baseline, custom)), atol=2e-6)


@pytest.mark.parametrize("system,key,value", [("lorenz", "rho", 35), ("rossler", "a", .3)])
def test_ode_class_override_equals_a_separately_configured_system(system, key, value):
    initial = np.tile(np.array([1., -.7, 3.], np.float32), (2, 1))
    images = np.ones((2, 4, 4), np.float32)
    labels = np.array([0, 4])
    combined = generate(images, labels, Dynamics(system=system, frames=5, burn_in=3,
                        class_parameters={4: {key: value}}), initial_state=initial)
    baseline = generate(images[:1], labels[:1], Dynamics(system=system, frames=5, burn_in=3), initial_state=initial[:1])
    custom = generate(images[1:], labels[1:], Dynamics(system=system, frames=5, burn_in=3,
                      parameters={key: value}), initial_state=initial[1:])
    np.testing.assert_allclose(combined.states[0], baseline.states[0], atol=1e-6)
    np.testing.assert_allclose(combined.states[1], custom.states[0], atol=1e-6)
    assert not np.array_equal(combined.states[0], combined.states[1])


@pytest.mark.parametrize("system", ["sinusoid", "lorenz", "rossler", "local", "hierarchical"])
def test_reproducibility_and_global_randomness_are_local_to_the_call(templates, system):
    images, labels = templates
    config = Dynamics(system=system, frames=4, burn_in=3, grid=(2, 2))
    np.random.seed(72)
    before = np.random.get_state()
    a = generate(images, labels, config, seed=11)
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])
    b, c = generate(images, labels, config, seed=11), generate(images, labels, config, seed=12)
    np.testing.assert_array_equal(a.states, b.states)
    np.testing.assert_array_equal(a.frames, b.frames)
    if system == "sinusoid":
        np.testing.assert_array_equal(a.states, c.states)
    else:
        assert not np.array_equal(a.states, c.states)


def test_numpy_import_does_not_import_optional_frameworks():
    script = "import sys; import dynamical_mnist; assert not {'jax','jaxlib','torch'}.intersection(sys.modules)"
    subprocess.run([sys.executable, "-c", script], check=True)


def test_divergent_physical_state_is_not_hidden_by_bounded_pixel_modulation():
    config = Dynamics(system="lorenz", parameters={"rho": 1e30}, frames=3, burn_in=0)
    with pytest.raises(FloatingPointError, match="diverged"):
        generate(np.ones((1, 3, 3), np.float32), np.array([0]), config,
                 initial_state=np.ones((1, 3), np.float32))
