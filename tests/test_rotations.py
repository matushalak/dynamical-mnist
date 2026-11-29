"""Proper rotations, immutable class maps, and bounded observation semantics."""
import json
import pickle

import numpy as np
import pytest

from dynamical_mnist import Dynamics, generate


RZ = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
RX = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
R2 = np.array([[0., -1.], [1., 0.]])


def test_rotation_of_basis_vectors_fixes_matrix_orientation_and_normalization_order():
    images, labels = np.ones((3, 4, 4), np.float32), np.array([0, 0, 0])
    center, scale = np.array([1., 2., 3.]), np.array([2., 3., 4.])
    initial = (center+np.eye(3)*scale).astype(np.float32)
    config = Dynamics(system="lorenz", layout="rgb", rotation=RZ, center=center, scale=scale,
                      frames=1, burn_in=0)
    result = generate(images, labels, config, initial_state=initial)
    np.testing.assert_array_equal(result.states[:, 0], initial)
    np.testing.assert_allclose(result.observations[:, 0], RZ.T, atol=1e-7)
    expected = .2+.8*(1+np.tanh(RZ.T))/2
    np.testing.assert_allclose(result.gains[:, 0], expected, atol=1e-7)
    np.testing.assert_allclose(result.frames[:, 0], np.broadcast_to(expected[:, :, None, None], (3, 3, 4, 4)), atol=1e-7)
    one = generate(images[:1], labels[:1], config, initial_state=initial[:1])
    np.testing.assert_array_equal(one.observations[0], result.observations[0])


def test_class_rotation_overrides_shared_rotation_without_rotating_the_true_state():
    images, labels = np.ones((3, 5, 4), np.float32), np.array([0, 4, 9])
    initial = np.tile(np.array([1., -2., 3.], np.float32), (3, 1))
    config = Dynamics(system="lorenz", frames=4, burn_in=0, rotation=RX,
                      class_rotations={4: RZ}, center=0, scale=(2, 3, 4))
    result = generate(images, labels, config, initial_state=initial)
    original = generate(images, labels, Dynamics(system="lorenz", frames=4, burn_in=0, center=0, scale=(2, 3, 4)),
                        initial_state=initial)
    np.testing.assert_array_equal(result.states, original.states)
    for index, rotation in enumerate((RX, RZ, RX)):
        expected = np.einsum("ij,tj->ti", rotation, original.observations[index])
        np.testing.assert_allclose(result.observations[index], expected, atol=2e-6)
    np.testing.assert_allclose(np.linalg.norm(result.observations, axis=-1),
                               np.linalg.norm(original.observations, axis=-1), atol=2e-6)


def test_so2_rotates_two_dimensional_observations():
    config = Dynamics(system="vanderpol", layout="halves", frames=1, burn_in=0, rotation=R2, center=0, scale=1)
    result = generate(np.ones((1, 5, 4), np.float32), np.array([0]), config,
                      initial_state=np.array([[.3, .7]], np.float32))
    np.testing.assert_allclose(result.observations[0, 0], [-.7, .3], atol=1e-7)
    assert result.states.shape == result.observations.shape == (1, 1, 2)


@pytest.mark.parametrize("system,dimensions", [("lorenz", 3), ("vanderpol", 2)])
def test_random_class_rotations_are_proper_reproducible_and_do_not_consume_global_rng(system, dimensions):
    np.random.seed(91)
    before = np.random.get_state()
    first = Dynamics(system=system, class_rotations="random", rotation_seed=13)
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])
    second = Dynamics(system=system, class_rotations="random", rotation_seed=13)
    other = Dynamics(system=system, class_rotations="random", rotation_seed=14)
    assert set(first.class_rotations) == set(range(10))
    matrices = np.asarray([first.class_rotations[key] for key in range(10)])
    assert matrices.shape == (10, dimensions, dimensions)
    np.testing.assert_allclose(matrices @ matrices.transpose(0, 2, 1),
                               np.broadcast_to(np.eye(dimensions), matrices.shape), atol=2e-6)
    np.testing.assert_allclose(np.linalg.det(matrices), 1., atol=2e-6)
    assert first == second and hash(first) == hash(second)
    assert first != other
    assert any(not np.array_equal(matrices[0], matrix) for matrix in matrices[1:])
    restored = Dynamics(**json.loads(json.dumps(first.to_dict())))
    assert restored == first and hash(restored) == hash(first)
    assert pickle.loads(pickle.dumps(first)) == first


def test_random_rotation_configuration_does_not_change_seeded_trajectories(templates):
    images, labels = templates
    canonical = generate(images, labels, Dynamics(system="lorenz", frames=4, burn_in=3), seed=17)
    rotated = generate(images, labels, Dynamics(system="lorenz", frames=4, burn_in=3,
                       class_rotations="random", rotation_seed=51), seed=17)
    np.testing.assert_array_equal(rotated.states, canonical.states)
    np.testing.assert_array_equal(rotated.labels, canonical.labels)
    assert not np.array_equal(rotated.observations, canonical.observations)


def test_rotated_sinusoidal_readout_preserves_common_amplitude_scaling_and_bounds():
    axis = np.array([1., 1., 1.])/np.sqrt(3)
    angle = .8
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rotation = np.cos(angle)*np.eye(3)+(1-np.cos(angle))*np.outer(axis, axis)+np.sin(angle)*skew
    config = Dynamics(system="sinusoid", layout="rgb", frequencies=(.3, .7, .9),
                      amplitudes=.2, phases=(.4, .9, -.3), rotation=rotation, frames=101,
                      class_parameters={4: {"amplitudes": .8}})
    result = generate(np.ones((2, 4, 4), np.float32), np.array([0, 4]), config)
    expected = np.einsum("ij,btj->bti", rotation, result.states)/np.sqrt(3)
    np.testing.assert_allclose(result.observations, expected, atol=2e-7)
    np.testing.assert_allclose(result.observations[1], 4*result.observations[0], atol=2e-7)
    midpoint = config.floor+(1-config.floor)/2
    np.testing.assert_allclose(result.gains[1]-midpoint, 4*(result.gains[0]-midpoint), atol=3e-7)
    assert result.gains.min() >= config.floor and result.gains.max() <= 1


def test_no_rotation_retains_exact_old_sine_mapping_and_explicit_identity_uses_fixed_scaling():
    images, labels = np.ones((1, 3, 3), np.float32), np.array([0])
    kwargs = dict(frequencies=(.5, .7, .9), phases=(.2, .4, .6), frames=7)
    plain = generate(images, labels, Dynamics(**kwargs))
    identity = generate(images, labels, Dynamics(**kwargs, rotation=np.eye(3)))
    np.testing.assert_array_equal(plain.states, identity.states)
    np.testing.assert_array_equal(plain.observations, plain.states)
    np.testing.assert_allclose(plain.gains, .2+.8*(1+plain.states)/2, atol=1e-7)
    np.testing.assert_allclose(identity.observations, identity.states/np.sqrt(3), atol=1e-7)


def test_rotation_inputs_and_serialized_outputs_do_not_alias_immutable_configuration():
    shared, custom = RX.tolist(), RZ.tolist()
    config = Dynamics(system="lorenz", rotation=shared, class_rotations={4: custom})
    original = config.to_dict()
    shared[0][0] = 99
    custom[0][0] = 99
    serialized = config.to_dict()
    serialized["rotation"][0][0] = -99
    assert config.to_dict() == original
    with pytest.raises(TypeError):
        config.class_rotations[4] = np.eye(3)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_aligned_sine_peak_stays_bounded_despite_rotation_roundoff(backend):
    cosine = float(np.nextafter(np.float32(1/np.sqrt(2)), np.float32(np.inf)))
    matrix = [[cosine, -cosine], [cosine, cosine]]
    config = Dynamics(frequencies=(0, 0), phases=(np.pi/2, np.pi/2), layout="halves",
                      rotation=matrix, frames=1)
    images, labels = np.ones((1, 4, 4), np.float32), np.array([0])
    if backend == "torch":
        torch = pytest.importorskip("torch")
        from dynamical_mnist.torch import generate as native
        result = native(torch.from_numpy(images), torch.from_numpy(labels), config)
    elif backend == "jax":
        jax = pytest.importorskip("jax")
        from dynamical_mnist.jax import generate as native
        result = jax.jit(lambda x, y: native(x, y, config))(images, labels)
    else:
        result = generate(images, labels, config)
    assert np.asarray(result.gains).min() >= config.floor
    assert np.asarray(result.gains).max() <= 1
    assert np.asarray(result.observations).max() >= 1
    np.testing.assert_allclose(result.states, 1., atol=1e-7)


@pytest.mark.parametrize("kwargs", [
    {"system": "lorenz", "rotation": np.diag([-1., 1., 1.])},
    {"system": "lorenz", "rotation": np.diag([2., 1., 1.])},
    {"system": "lorenz", "rotation": np.full((3, 3), np.nan)},
    {"system": "lorenz", "rotation": np.eye(2)},
    {"system": "vanderpol", "rotation": np.eye(3)},
    {"system": "sinusoid", "rotation": np.eye(1)},
    {"system": "local", "rotation": np.eye(3)},
    {"system": "hierarchical", "class_rotations": "random"},
    {"system": "lorenz", "class_rotations": {10: np.eye(3)}},
    {"system": "lorenz", "class_rotations": {True: np.eye(3)}},
    {"system": "lorenz", "class_rotations": {4: "random"}},
    {"system": "lorenz", "class_rotations": "arbitrary"},
    {"system": "lorenz", "class_rotations": "random", "rotation_seed": -1},
    {"system": "lorenz", "class_rotations": "random", "rotation_seed": True},
])
def test_nonrotations_or_unsupported_rotation_configurations_are_rejected(kwargs):
    with pytest.raises((TypeError, ValueError)):
        Dynamics(**kwargs)
