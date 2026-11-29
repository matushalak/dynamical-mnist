"""Independent physical/analytic references for the additional single systems."""
import numpy as np
import pytest

from dynamical_mnist import Dynamics, generate
from test_dynamics import reference_trajectory


@pytest.mark.parametrize("system,parameters", [
    ("vanderpol", {"mu": 1.7}),
    ("fitzhugh_nagumo", {"a": .8, "b": .6, "tau": 9., "current": .7}),
])
def test_two_dimensional_odes_match_independent_float64_rk4(system, parameters):
    config = Dynamics(system=system, parameters=parameters, layout="halves",
                      frames=17, dt=.02, substeps=4, burn_in=5)
    initial = np.array([[1.2, -.4], [-.7, .3]], np.float32)
    actual = generate(np.ones((2, 7, 5), np.float32), np.array([0, 9]), config, initial_state=initial)
    expected = np.stack([reference_trajectory(value, config, parameters) for value in initial])
    assert actual.states.shape == actual.observations.shape == actual.gains.shape == (2, 17, 2)
    np.testing.assert_allclose(actual.states, expected, atol=5e-6, rtol=2e-5)
    np.testing.assert_allclose(actual.observations,
                               (actual.states-np.asarray(config.center))/np.asarray(config.scale), atol=2e-6)


def test_vanderpol_zero_mu_has_the_exact_harmonic_solution():
    config = Dynamics(system="vanderpol", parameters={"mu": 0}, frames=41, burn_in=7)
    initial = np.array([[.7, -.2]], np.float32)
    result = generate(np.ones((1, 4, 4), np.float32), np.array([0]), config, initial_state=initial)
    time = np.arange(config.frames)*config.dt + config.burn_in*config.dt/config.substeps
    expected = np.stack((initial[0, 0]*np.cos(time)+initial[0, 1]*np.sin(time),
                          initial[0, 1]*np.cos(time)-initial[0, 0]*np.sin(time)), axis=-1)
    np.testing.assert_allclose(result.states[0], expected, atol=2e-6, rtol=1e-6)


def analytic_torus(phases, times, frequency1, frequency2, major_radius, minor_radius):
    theta = phases[:, 0:1] + 2*np.pi*frequency1*times[None]
    phi = phases[:, 1:2] + 2*np.pi*frequency2*times[None]
    radial = major_radius + minor_radius*np.cos(theta)
    return np.stack((radial*np.cos(phi), radial*np.sin(phi), minor_radius*np.sin(theta)), axis=-1)


def test_torus_equation_radii_and_analytic_burn_in_semantics():
    phases = np.array([[.3, -.7], [1.1, .4]], np.float32)
    parameters = {"frequency1": .4, "frequency2": .7, "major_radius": 2.4, "minor_radius": .6}
    config = Dynamics(system="torus", layout="thirds", parameters=parameters, frames=23, burn_in=100)
    images, labels = np.ones((2, 7, 4), np.float32), np.array([0, 4])
    result = generate(images, labels, config, initial_state=phases)
    expected = analytic_torus(phases.astype(np.float64), np.arange(23)*config.dt, **parameters)
    assert result.states.shape == result.observations.shape == result.gains.shape == (2, 23, 3)
    np.testing.assert_allclose(result.states, expected, atol=5e-6, rtol=2e-6)
    ring_distance = np.square(np.sqrt(np.square(result.states[..., :2]).sum(-1))-2.4) + np.square(result.states[..., 2])
    np.testing.assert_allclose(ring_distance, .6**2, atol=2e-6, rtol=2e-6)
    unburned = generate(images, labels, Dynamics(system="torus", layout="thirds", parameters=parameters,
                         frames=23, burn_in=0), initial_state=phases)
    np.testing.assert_array_equal(result.states, unburned.states)


def test_commensurate_torus_repeats_but_default_second_phase_does_not_after_one_first_phase_cycle():
    images, labels = np.ones((1, 3, 3), np.float32), np.array([0])
    phases = np.array([[.6, .2]], np.float32)
    periodic = generate(images, labels, Dynamics(system="torus", frames=101, dt=.04,
                        parameters={"frequency1": .5, "frequency2": .75}), initial_state=phases)
    np.testing.assert_allclose(periodic.states[:, 0], periodic.states[:, -1], atol=5e-6)
    config = Dynamics(system="torus", frames=101, dt=.04)
    assert config.parameters["frequency2"]/config.parameters["frequency1"] == pytest.approx(np.sqrt(2))
    quasiperiodic = generate(images, labels, config, initial_state=phases)
    assert np.linalg.norm(quasiperiodic.states[:, 0]-quasiperiodic.states[:, -1]) > .1
    # This checks the declared analytic phase evolution, not a finite-data proof of irrationality.


@pytest.mark.parametrize("system,override,initial", [
    ("vanderpol", {"mu": 2.}, [1.2, .3]),
    ("fitzhugh_nagumo", {"current": .9}, [-.9, .1]),
    ("torus", {"frequency1": .6, "minor_radius": .5}, [.3, .7]),
])
def test_new_system_class_override_matches_separate_configuration(system, override, initial):
    images, labels = np.ones((2, 4, 4), np.float32), np.array([0, 4])
    state = np.tile(np.asarray(initial, np.float32), (2, 1))
    combined = generate(images, labels, Dynamics(system=system, class_parameters={4: override}, frames=5, burn_in=3), initial_state=state)
    single = generate(images[1:], labels[1:], Dynamics(system=system, parameters=override, frames=5, burn_in=3), initial_state=state[1:])
    np.testing.assert_allclose(combined.states[1], single.states[0], atol=2e-6)
    assert not np.array_equal(combined.states[0], combined.states[1])


@pytest.mark.parametrize("system,low,high", [
    ("vanderpol", [.9, -.1], [1.1, .1]),
    ("fitzhugh_nagumo", [-1.1, -.1], [-.9, .1]),
])
def test_new_ode_seeded_initialization_boxes(system, low, high):
    config = Dynamics(system=system, frames=1, burn_in=0)
    images, labels = np.ones((20, 3, 3), np.float32), np.arange(20)%10
    first = generate(images, labels, config, seed=19)
    second = generate(images, labels, config, seed=19)
    np.testing.assert_array_equal(first.states, second.states)
    assert np.all(first.states[:, 0] >= low) and np.all(first.states[:, 0] <= high)
    assert not np.array_equal(first.states, generate(images, labels, config, seed=20).states)


@pytest.mark.parametrize("system", ["vanderpol", "fitzhugh_nagumo", "torus"])
def test_new_systems_preserve_templates_labels_and_bounded_pixel_values(templates, system):
    images, labels = templates
    original = images.copy()
    config = Dynamics(system=system, layout="halves", frames=6, burn_in=3)
    result = generate(images, labels, config, seed=18)
    template = np.broadcast_to(images[:, None, None], result.frames.shape)
    assert np.all(result.frames >= config.floor*template-1e-6) and np.all(result.frames <= template+1e-6)
    np.testing.assert_array_equal(result.frames == 0, template == 0)
    np.testing.assert_array_equal(result.labels, labels)
    np.testing.assert_array_equal(images, original)


@pytest.mark.parametrize("kwargs", [
    {"system": "vanderpol", "parameters": {"mu": -1}},
    {"system": "vanderpol", "layout": "rgb"},
    {"system": "fitzhugh_nagumo", "layout": "thirds"},
    {"system": "fitzhugh_nagumo", "parameters": {"tau": 0}},
    {"system": "torus", "parameters": {"frequency1": 0}},
    {"system": "torus", "parameters": {"frequency2": -1}},
    {"system": "torus", "parameters": {"major_radius": 0}},
    {"system": "torus", "parameters": {"minor_radius": 0}},
    {"system": "torus", "parameters": {"major_radius": .5, "minor_radius": .7}},
    {"system": "torus", "class_parameters": {4: {"minor_radius": 3}}},
])
def test_new_system_invalid_parameters_or_layout_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Dynamics(**kwargs)


@pytest.mark.parametrize("system", ["vanderpol", "fitzhugh_nagumo", "torus"])
def test_initial_state_requires_two_coordinates_even_for_embedded_torus(system):
    config = Dynamics(system=system, frames=1, burn_in=0)
    with pytest.raises(ValueError):
        generate(np.ones((1, 3, 3), np.float32), np.array([0]), config,
                 initial_state=np.ones((1, 3), np.float32))
