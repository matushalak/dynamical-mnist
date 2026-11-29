"""Observation layout tests use analytical signals and visible, odd-sized images."""
import numpy as np
import pytest

from dynamical_mnist import Dynamics, generate


@pytest.mark.parametrize("layout,frequencies,channels", [
    ("global", (.4,), 1), ("halves", (.4, .7), 1),
    ("thirds", (.4, .7, 1.1), 1), ("rgb", (.4, .7, 1.1), 3),
])
def test_layout_assigns_each_declared_coordinate(layout, frequencies, channels):
    images = np.ones((2, 7, 5), np.float32)
    labels = np.array([1, 7])
    dimension = len(frequencies)
    phase = np.array([-.8, .2, 1.3][:dimension])
    amplitude = np.array([.3, .7, 1.][:dimension])
    config = Dynamics(system="sinusoid", layout=layout, frequencies=frequencies,
                      phases=tuple(phase), amplitudes=tuple(amplitude), frames=9, dt=.03, floor=.15)
    sequence = generate(images, labels, config)
    expected_states = amplitude * np.sin(2*np.pi*np.arange(9)[:, None]*.03*np.array(frequencies) + phase)
    expected_gain = .15 + .85*(1 + expected_states)/2
    assert sequence.frames.shape == (2, 9, channels, 7, 5)
    assert sequence.states.shape == sequence.gains.shape == (2, 9, dimension)
    np.testing.assert_allclose(sequence.states, np.broadcast_to(expected_states, (2, 9, dimension)), atol=2e-6)
    np.testing.assert_allclose(sequence.gains, np.broadcast_to(expected_gain, (2, 9, dimension)), atol=2e-6)
    if layout == "rgb":
        expected_frames = np.broadcast_to(expected_gain[None, :, :, None, None], (2, 9, 3, 7, 5))
    else:
        bands = {"global": 1, "halves": 2, "thirds": 3}[layout]
        rows = np.arange(7)*bands//7
        expected_frames = np.broadcast_to(expected_gain[None, :, None, rows, None], (2, 9, 1, 7, 5))
    np.testing.assert_allclose(sequence.frames, expected_frames, atol=2e-6)


@pytest.mark.parametrize("system,layout", [
    ("sinusoid", "global"), ("sinusoid", "thirds"), ("sinusoid", "rgb"),
    ("lorenz", "global"), ("lorenz", "halves"), ("lorenz", "thirds"), ("lorenz", "rgb"),
    ("rossler", "thirds"), ("local", "patches"), ("hierarchical", "patches"),
])
def test_static_template_support_bounds_labels_and_no_mutation(templates, system, layout):
    images, labels = templates
    original_images, original_labels = images.copy(), labels.copy()
    extra = {"frequencies": (.3, .6, .9)} if system == "sinusoid" else {}
    config = Dynamics(system=system, layout=layout, frames=8, burn_in=4, floor=.23, grid=(2, 2), **extra)
    sequence = generate(images, labels, config, seed=41)
    expected_template = np.broadcast_to(images[:, None, None], sequence.frames.shape)
    assert sequence.frames.dtype == sequence.states.dtype == sequence.gains.dtype == np.float32
    assert np.isfinite(sequence.frames).all() and np.isfinite(sequence.states).all()
    assert np.all(sequence.frames >= .23*expected_template - 1e-6)
    assert np.all(sequence.frames <= expected_template + 1e-6)
    np.testing.assert_array_equal(sequence.frames == 0, expected_template == 0)
    np.testing.assert_array_equal(sequence.labels, original_labels)
    np.testing.assert_array_equal(images, original_images)
    np.testing.assert_array_equal(labels, original_labels)
    np.testing.assert_allclose(sequence.times, np.arange(config.frames)*config.dt, atol=2e-7)


def test_grayscale_channel_input_and_rgb_repeat_only_the_template(templates):
    images, labels = templates
    config = Dynamics(system="lorenz", layout="rgb", frames=3, burn_in=0)
    state = np.tile(np.array([3., -4., 27.], np.float32), (len(images), 1))
    a = generate(images, labels, config, initial_state=state)
    b = generate(images[:, None], labels, config, initial_state=state)
    np.testing.assert_array_equal(a.frames, b.frames)
    np.testing.assert_allclose(a.frames, images[:, None, None] * a.gains[:, :, :, None, None], atol=2e-7)


def test_ode_gains_keep_unobserved_coordinates_and_use_coordinate_normalization():
    config = Dynamics(system="lorenz", layout="global", frames=1, burn_in=0,
                      center=(1, 2, 3), scale=(2, 4, 8), floor=.1)
    initial = np.array([[3., 6., 11.]], np.float32)
    result = generate(np.ones((1, 5, 4), np.float32), np.array([0]), config, initial_state=initial)
    expected = .1 + .9*(1+np.tanh((initial-[1, 2, 3])/[2, 4, 8]))/2
    assert result.states.shape == result.gains.shape == (1, 1, 3)
    np.testing.assert_allclose(result.gains[:, 0], expected, atol=2e-7)
    np.testing.assert_allclose(result.frames, expected[0, 0], atol=2e-7)


@pytest.mark.parametrize("system,nodes,offset", [("local", 4, 0), ("hierarchical", 6, 2)])
def test_patch_layout_uses_the_correct_spatial_leaf(system, nodes, offset):
    initial = np.zeros((1, nodes, 3), np.float32)
    initial[0, :, 0] = np.arange(nodes)*3 - 5
    config = Dynamics(system=system, frames=1, burn_in=0, grid=(2, 2), center=0, scale=10)
    assert config.layout == "patches"
    result = generate(np.ones((1, 7, 5), np.float32), np.array([0]), config, initial_state=initial)
    assert result.states.shape == (1, 1, nodes, 3)
    assert result.gains.shape == (1, 1, nodes)
    node = offset + (np.arange(7)[:, None]*2//7)*2 + (np.arange(5)[None]*2//5)
    np.testing.assert_allclose(result.frames[0, 0, 0], result.gains[0, 0, node], atol=1e-7)


@pytest.mark.parametrize("layout,shape,frequencies", [
    ("halves", (1, 4), (.3, .6)), ("thirds", (2, 4), (.3, .6, .9)),
])
def test_layout_rejects_an_image_too_short_for_its_bands(layout, shape, frequencies):
    config = Dynamics(layout=layout, frequencies=frequencies, frames=1)
    with pytest.raises(ValueError):
        generate(np.ones((1, *shape), np.float32), np.array([0]), config)
