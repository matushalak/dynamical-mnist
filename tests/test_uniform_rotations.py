"""Intrinsic separation of deterministic class rotations, without optimality claims."""
import json
import pickle

import numpy as np
import pytest

from dynamical_mnist import Dynamics, generate


MODES = ("so2", "planes", "so3")


def configuration(mode, seed=0, **overrides):
    options = dict(system="lorenz" if mode == "so3" else "vanderpol",
                   embed_3d=mode == "planes", layout="halves" if mode == "so2" else "rgb",
                   frames=4, dt=.02, substeps=2, burn_in=1,
                   class_rotations="uniform", rotation_seed=seed)
    options.update(overrides)
    return Dynamics(**options)


def matrices(config):
    return np.asarray([config.class_rotations[digit] for digit in range(10)], dtype=np.float64)


def plane_distances(rotations):
    normals = rotations[:, :, 2]
    normals = normals/np.linalg.norm(normals, axis=1, keepdims=True)
    return np.arccos(np.clip(np.abs(normals @ normals.T), 0, 1))


def so3_distances(rotations):
    relative = np.einsum("aki,bkj->abij", rotations, rotations)
    cosine = (np.trace(relative, axis1=-2, axis2=-1)-1)/2
    skew = np.stack((relative[..., 2, 1]-relative[..., 1, 2],
                     relative[..., 0, 2]-relative[..., 2, 0],
                     relative[..., 1, 0]-relative[..., 0, 1]), axis=-1)
    # atan2 is well conditioned at pi, unlike arccos of rounded float32 traces.
    return np.arctan2(np.linalg.norm(skew, axis=-1)/2, cosine)


def so2_distances(rotations):
    angle = np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0])
    return np.abs(np.arctan2(np.sin(angle[:, None]-angle), np.cos(angle[:, None]-angle)))


def distances(rotations, mode):
    return {"so2": so2_distances, "planes": plane_distances, "so3": so3_distances}[mode](rotations)


def pair_values(values):
    return values[np.triu_indices(len(values), 1)]


def matrix_quaternions(rotations):
    """Independent symmetric-eigenvector extraction; each sign is immaterial."""
    result = []
    for r in rotations:
        symmetric = np.array([
            [r[0, 0]-r[1, 1]-r[2, 2], r[1, 0]+r[0, 1], r[2, 0]+r[0, 2], r[2, 1]-r[1, 2]],
            [r[1, 0]+r[0, 1], r[1, 1]-r[0, 0]-r[2, 2], r[2, 1]+r[1, 2], r[0, 2]-r[2, 0]],
            [r[2, 0]+r[0, 2], r[2, 1]+r[1, 2], r[2, 2]-r[0, 0]-r[1, 1], r[1, 0]-r[0, 1]],
            [r[2, 1]-r[1, 2], r[0, 2]-r[2, 0], r[1, 0]-r[0, 1], np.trace(r)],
        ])
        result.append(np.linalg.eigh(symmetric)[1][:, -1])
    return np.asarray(result)


@pytest.mark.parametrize("mode", MODES)
def test_uniform_class_rotations_are_proper_seeded_immutable_and_rng_local(mode):
    np.random.seed(82)
    before = np.random.get_state()
    config = configuration(mode, 9)
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])
    rotation = matrices(config)
    dimension = config.observation_dimensions
    assert rotation.shape == (10, dimension, dimension)
    np.testing.assert_allclose(rotation @ rotation.transpose(0, 2, 1),
                               np.broadcast_to(np.eye(dimension), rotation.shape), atol=2e-6)
    np.testing.assert_allclose(np.linalg.det(rotation), 1, atol=2e-6)
    assert config == configuration(mode, 9) and config != configuration(mode, 10)
    restored = Dynamics(**json.loads(json.dumps(config.to_dict())))
    assert config == restored and hash(config) == hash(restored)
    assert pickle.loads(pickle.dumps(config)) == config
    serialized = config.to_dict()
    serialized["class_rotations"][0][0][0] = 99
    assert config.class_rotations[0][0][0] != 99
    with pytest.raises(TypeError):
        config.class_rotations[0] = np.eye(dimension)


@pytest.mark.parametrize("mode", MODES)
def test_seed_changes_orientation_and_assignment_but_preserves_intrinsic_separations(mode):
    reference = np.sort(pair_values(distances(matrices(configuration(mode, 0)), mode)))
    for seed in (1, 9, 2**31+7, 2**63-1):
        actual = np.sort(pair_values(distances(matrices(configuration(mode, seed)), mode)))
        np.testing.assert_allclose(actual, reference, atol=3e-6)
    # Fixed checks on these shipped codes, not claims of a globally optimal packing.
    minimum_degrees = {"so2": 35.999, "planes": 46.674, "so3": 128.523}
    assert np.degrees(reference.min()) >= minimum_degrees[mode]


def test_so2_uniform_rotations_have_ten_equal_circular_gaps():
    for seed in (0, 71):
        rotation = matrices(configuration("so2", seed))
        angles = np.sort(np.mod(np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0]), 2*np.pi))
        gaps = np.diff(np.r_[angles, angles[0]+2*np.pi])
        np.testing.assert_allclose(gaps, 2*np.pi/10, atol=2e-7)


@pytest.mark.parametrize("mode", MODES)
def test_distance_metrics_respect_global_rotations_and_class_permutations(mode):
    rotation = matrices(configuration(mode, 17))
    dimension = rotation.shape[-1]
    global_rotation = np.array([[0., -1.], [1., 0.]]) if dimension == 2 else np.array(
        [[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])
    permutation = np.array([9, 2, 4, 8, 0, 1, 6, 3, 7, 5])
    transformed = global_rotation @ rotation[permutation]
    expected = distances(rotation, mode)[permutation][:, permutation]
    np.testing.assert_allclose(pair_values(distances(transformed, mode)), pair_values(expected), atol=1e-7)


def test_plane_distance_identifies_opposite_normals_as_the_same_unoriented_plane():
    rotation = matrices(configuration("planes", 8))
    same_planes = rotation.copy()
    # Flipping two columns preserves det+1 while negating the plane normal.
    same_planes[::2, :, 0] *= -1
    same_planes[::2, :, 2] *= -1
    np.testing.assert_allclose(plane_distances(same_planes), plane_distances(rotation), atol=1e-7)
    a = np.stack((np.eye(3), np.diag([-1., 1., -1.])))
    assert plane_distances(a)[0, 1] == 0


def test_full_so3_distance_agrees_with_quaternion_metric_and_identifies_both_signs():
    rotation = matrices(configuration("so3", 3))
    quaternion = matrix_quaternions(rotation)
    quaternion_distance = 2*np.arccos(np.clip(np.abs(quaternion @ quaternion.T), 0, 1))
    np.testing.assert_allclose(pair_values(so3_distances(rotation)), pair_values(quaternion_distance), atol=2e-6)
    quaternion[::2] *= -1
    flipped_distance = 2*np.arccos(np.clip(np.abs(quaternion @ quaternion.T), 0, 1))
    np.testing.assert_allclose(flipped_distance, quaternion_distance, atol=1e-7)
    # q and -q represent the same orientation, not antipodal distinct classes.
    q = quaternion[0]
    assert 2*np.arccos(np.clip(abs(q @ -q), 0, 1)) < 1e-7


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("mode", MODES)
def test_uniform_native_readouts_match_numpy_and_leave_canonical_states_unchanged(backend, mode):
    config = configuration(mode, 23)
    images, labels = np.ones((10, 4, 4), np.float32), np.arange(10)
    vector = [1., -.5, 2.] if mode == "so3" else [.7, -.3]
    state = np.tile(np.array([vector], np.float32), (10, 1))
    expected = generate(images, labels, config, initial_state=state)
    if backend == "torch":
        torch = pytest.importorskip("torch")
        from dynamical_mnist.torch import generate as native
        x, y, initial = torch.from_numpy(images), torch.from_numpy(labels), torch.from_numpy(state)
        actual = native(x, y, config, initial_state=initial)
    elif backend == "jax":
        jax = pytest.importorskip("jax")
        from dynamical_mnist.jax import generate as native
        native = jax.jit(native, static_argnames=("config",))
        x, y, initial = images, labels, state
        actual = native(x, y, config, initial_state=initial)
    else:
        native = generate
        x, y, initial = images, labels, state
        actual = expected
    for field in ("states", "observations", "gains", "frames"):
        np.testing.assert_allclose(getattr(actual, field), getattr(expected, field), atol=2e-5, rtol=2e-5)
    plain = configuration(mode, 23, class_rotations=None)
    reference = native(x, y, plain, initial_state=initial)
    np.testing.assert_array_equal(actual.states, reference.states)
    assert not np.allclose(actual.observations, reference.observations)
    assert np.asarray(actual.frames).min() >= config.floor-1e-7 and np.asarray(actual.frames).max() <= 1+1e-7
    if mode == "planes":
        normals = matrices(config)[:, :, 2]
        residual = np.einsum("bti,bi->bt", np.asarray(actual.observations), normals)
        np.testing.assert_allclose(residual, 0, atol=2e-7)
