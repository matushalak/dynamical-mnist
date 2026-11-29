"""Independent geometry and native-autodiff checks for lifted planar dynamics."""
import json
import pickle

import numpy as np
import pytest

from dynamical_mnist import Dynamics, generate


SYSTEMS = ("sinusoid", "vanderpol", "fitzhugh_nagumo")
ANGLE = .63
RY = np.array([[np.cos(ANGLE), 0, np.sin(ANGLE)], [0, 1, 0],
               [-np.sin(ANGLE), 0, np.cos(ANGLE)]])
RX = np.array([[1, 0, 0], [0, np.cos(.41), -np.sin(.41)],
               [0, np.sin(.41), np.cos(.41)]])
ROTATION = RX @ RY


def configuration(system, layout="thirds", **overrides):
    options = dict(system=system, layout=layout, embed_3d=True, frames=5,
                   burn_in=2, rotation=ROTATION, class_rotations={4: RY})
    if system == "sinusoid":
        options.update(frequencies=(.4, .7), amplitudes=(.6, .9), phases=(.2, -.7),
                       class_parameters={4: {"amplitudes": .3}})
    else:
        options.update(center=(.1, -.2), scale=(2., 3.))
    options.update(overrides)
    return Dynamics(**options)


def initial_state(system, batch=3):
    return None if system == "sinusoid" else np.tile(np.array([[.7, -.3]], np.float32), (batch, 1))


@pytest.mark.parametrize("system", SYSTEMS)
@pytest.mark.parametrize("layout", ["global", "halves", "thirds", "rgb"])
def test_embedding_matches_independent_rotated_plane_and_pixel_map(templates, system, layout):
    images, labels = templates
    config = configuration(system, layout)
    result = generate(images, labels, config, initial_state=initial_state(system))
    assert config.dimensions == 2 and config.observation_dimensions == 3
    assert result.states.shape == (3, 5, 2)
    assert result.observations.shape == result.gains.shape == (3, 5, 3)
    unembedded = config.to_dict()
    unembedded.update(embed_3d=False, layout="halves", rotation=None, class_rotations=None)
    reference = generate(images, labels, Dynamics(**unembedded), initial_state=initial_state(system))
    np.testing.assert_array_equal(result.states, reference.states)
    coordinates = (result.states/np.sqrt(2) if system == "sinusoid" else
                   (result.states-np.asarray(config.center))/np.asarray(config.scale))
    for batch, rotation in enumerate((ROTATION, RY, ROTATION)):
        expected = np.einsum("ij,tj->ti", rotation[:, :2], coordinates[batch])
        np.testing.assert_allclose(result.observations[batch], expected, atol=2e-7)
        # The normal of the rotated coordinate plane is R e_z, before tanh.
        np.testing.assert_allclose(result.observations[batch] @ rotation[:, 2], 0, atol=2e-7)
        np.testing.assert_allclose(np.square(result.observations[batch]).sum(-1),
                                   np.square(coordinates[batch]).sum(-1), atol=3e-7)
    signal = result.observations if system == "sinusoid" else np.tanh(result.observations)
    expected_gains = config.floor+(1-config.floor)*(1+signal)/2
    np.testing.assert_allclose(result.gains, expected_gains, atol=1e-7)
    if layout == "rgb":
        expected_frames = images[:, None, None]*expected_gains[:, :, :, None, None]
    else:
        bands = {"global": 1, "halves": 2, "thirds": 3}[layout]
        rows = np.arange(images.shape[1])*bands//images.shape[1]
        expected_frames = images[:, None, None]*expected_gains[:, :, None, rows, None]
    np.testing.assert_allclose(result.frames, expected_frames, atol=1e-7)
    template = np.broadcast_to(images[:, None, None], result.frames.shape)
    np.testing.assert_array_equal(result.frames == 0, template == 0)
    np.testing.assert_array_equal(result.labels, labels)
    assert np.all(result.frames >= config.floor*template-1e-7)
    assert np.all(result.frames <= template+1e-7)


@pytest.mark.parametrize("system", SYSTEMS)
def test_unrotated_embedding_only_adds_a_zero_observation_coordinate(system):
    config = configuration(system, "rgb", rotation=None, class_rotations=None)
    images, labels = np.ones((3, 4, 4), np.float32), np.array([0, 4, 9])
    actual = generate(images, labels, config, initial_state=initial_state(system))
    original = config.to_dict()
    original.update(embed_3d=False, layout="halves")
    reference = generate(images, labels, Dynamics(**original), initial_state=initial_state(system))
    np.testing.assert_array_equal(actual.states, reference.states)
    np.testing.assert_array_equal(actual.observations[..., :2], reference.observations)
    np.testing.assert_array_equal(actual.gains[..., :2], reference.gains)
    np.testing.assert_array_equal(actual.observations[..., 2], 0)
    np.testing.assert_allclose(actual.gains[..., 2], (1+config.floor)/2, atol=1e-7)


def test_pre_gain_plane_does_not_imply_that_nonlinearly_bounded_gains_form_a_plane():
    config = configuration("vanderpol", frames=1, burn_in=0, center=0, scale=1, class_rotations=None)
    state = np.array([[2., 0.], [0., 2.], [2., 1.]], np.float32)
    result = generate(np.ones((3, 3, 3), np.float32), np.zeros(3, dtype=int), config, initial_state=state)
    normal = ROTATION[:, 2]
    np.testing.assert_allclose(result.observations[:, 0] @ normal, 0, atol=2e-7)
    bounded_signal = 2*(result.gains[:, 0]-config.floor)/(1-config.floor)-1
    assert np.max(np.abs(bounded_signal @ normal)) > .05


def test_embedded_random_class_rotations_are_so3_reproducible_immutable_and_serializable():
    config = configuration("vanderpol", rotation=None, class_rotations="random", rotation_seed=81)
    matrices = np.asarray([config.class_rotations[digit] for digit in range(10)])
    assert matrices.shape == (10, 3, 3)
    np.testing.assert_allclose(matrices @ matrices.transpose(0, 2, 1),
                               np.broadcast_to(np.eye(3), matrices.shape), atol=2e-6)
    np.testing.assert_allclose(np.linalg.det(matrices), 1, atol=2e-6)
    restored = Dynamics(**json.loads(json.dumps(config.to_dict())))
    assert config == restored and hash(config) == hash(restored)
    assert pickle.loads(pickle.dumps(config)) == config
    assert config == configuration("vanderpol", rotation=None, class_rotations="random", rotation_seed=81)
    assert config != configuration("vanderpol", rotation=None, class_rotations="random", rotation_seed=82)
    serialized = config.to_dict()
    serialized["class_rotations"][0][0][0] = 99
    assert config.class_rotations[0][0][0] != 99
    images, labels = np.ones((3, 4, 4), np.float32), np.array([0, 4, 9])
    first = generate(images, labels, config, seed=13)
    repeated = generate(images, labels, restored, seed=13)
    np.testing.assert_array_equal(first.frames, repeated.frames)
    plain = generate(images, labels, Dynamics(system="vanderpol", frames=5, burn_in=2), seed=13)
    np.testing.assert_array_equal(first.states, plain.states)


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("system", SYSTEMS)
@pytest.mark.parametrize("layout", ["thirds", "rgb"])
def test_embedded_native_outputs_match_numpy(templates, backend, system, layout):
    images, labels = templates
    config = configuration(system, layout, rotation=None, class_rotations="random", rotation_seed=12)
    state = initial_state(system)
    expected = generate(images, labels, config, initial_state=state)
    if backend == "torch":
        torch = pytest.importorskip("torch")
        from dynamical_mnist.torch import generate as native
        actual = native(torch.from_numpy(images), torch.from_numpy(labels), config, initial_state=state)
    else:
        jax = pytest.importorskip("jax")
        from dynamical_mnist.jax import generate as native
        actual = jax.jit(native, static_argnames=("config",))(images, labels, config, initial_state=state)
    for field in ("states", "observations", "gains", "frames", "labels", "times"):
        np.testing.assert_allclose(np.asarray(getattr(actual, field)), getattr(expected, field), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("system", SYSTEMS)
def test_embedded_jax_vmap_and_initial_state_gradient(templates, system):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from dynamical_mnist.jax import generate as native
    images, labels = map(jnp.asarray, templates)
    config = configuration(system, "rgb")
    state = None if system == "sinusoid" else jnp.asarray(initial_state(system))
    if state is None:
        one = lambda x, y: native(x[None], y[None], config)
        mapped = jax.jit(jax.vmap(one))(images, labels)
    else:
        one = lambda x, y, s: native(x[None], y[None], config, initial_state=s[None])
        mapped = jax.jit(jax.vmap(one))(images, labels, state)
    batch = native(images, labels, config, initial_state=state)
    for field in ("frames", "states", "observations", "gains"):
        np.testing.assert_allclose(getattr(mapped, field)[:, 0], getattr(batch, field), atol=2e-6)
    if state is not None:
        objective = lambda s: native(images, labels, config, initial_state=s).frames.mean()
        gradient = jax.jit(jax.grad(objective))(state)
        numerical = (objective(state.at[1, 0].add(.002))-objective(state.at[1, 0].add(-.002)))/.004
        np.testing.assert_allclose(gradient[1, 0], numerical, atol=2e-5, rtol=.01)
    image_gradient = jax.jit(jax.grad(lambda x: native(x, labels, config, initial_state=state).frames.sum()))(images)
    expected = native(jnp.ones_like(images), labels, config, initial_state=state).frames.sum(axis=(1, 2))
    np.testing.assert_allclose(image_gradient, expected, atol=2e-6)


@pytest.mark.parametrize("system", SYSTEMS)
def test_embedded_torch_autograd_and_dataloader_dimensions(templates, system):
    torch = pytest.importorskip("torch")
    from dynamical_mnist.torch import generate as native, DynamicalMNIST
    images = torch.from_numpy(templates[0]).clone().requires_grad_()
    labels = torch.from_numpy(templates[1])
    config = configuration(system, "rgb")
    state = None if system == "sinusoid" else torch.tensor(initial_state(system), requires_grad=True)
    if state is not None:
        objective = lambda s: native(images, labels, config, initial_state=s).frames.mean()
        gradient = torch.autograd.grad(objective(state), state)[0]
        plus, minus = state.detach().clone(), state.detach().clone()
        plus[1, 0] += .002
        minus[1, 0] -= .002
        numerical = (objective(plus)-objective(minus))/.004
        torch.testing.assert_close(gradient[1, 0], numerical, atol=2e-5, rtol=.01)
    image_gradient = torch.autograd.grad(native(images, labels, config, initial_state=state).frames.sum(), images)[0]
    expected = native(torch.ones_like(images), labels, config, initial_state=state).frames.sum(dim=(1, 2))
    torch.testing.assert_close(image_gradient, expected, atol=2e-6, rtol=1e-6)
    batch = next(iter(torch.utils.data.DataLoader(DynamicalMNIST(images.detach(), labels, config), batch_size=3)))
    assert batch["states"].shape == (3, 5, 2)
    assert batch["observations"].shape == batch["gains"].shape == (3, 5, 3)
    assert batch["frames"].shape == (3, 5, 3, 8, 8)


def test_harmonic_vanderpol_and_quadrature_sine_match_canonical_motion_not_pixel_maps():
    radius, phase = .7, .3
    common = dict(embed_3d=True, layout="rgb", rotation=ROTATION, frames=51, dt=.02, burn_in=0)
    harmonic = Dynamics(system="vanderpol", parameters={"mu": 0}, scale=np.sqrt(2), **common)
    sine = Dynamics(frequencies=(1/(2*np.pi), 1/(2*np.pi)), amplitudes=radius,
                    phases=(phase, phase+np.pi/2), **common)
    images, labels = np.ones((1, 3, 3), np.float32), np.array([0])
    initial = np.array([[radius*np.sin(phase), radius*np.cos(phase)]], np.float32)
    a = generate(images, labels, harmonic, initial_state=initial)
    b = generate(images, labels, sine)
    np.testing.assert_allclose(a.states, b.states, atol=3e-6)
    np.testing.assert_allclose(a.observations, b.observations, atol=3e-6)
    assert np.max(np.abs(a.frames-b.frames)) > .005  # tanh versus the affine sine gain map.


@pytest.mark.parametrize("kwargs", [
    {"system": "vanderpol", "embed_3d": 1}, {"system": "vanderpol", "embed_3d": "yes"},
    {"system": "vanderpol", "embed_3d": None},
    {"system": "sinusoid", "embed_3d": True},
    {"system": "sinusoid", "frequencies": (1, 2, 3), "embed_3d": True},
    {"system": "lorenz", "embed_3d": True}, {"system": "rossler", "embed_3d": True},
    {"system": "torus", "embed_3d": True}, {"system": "local", "embed_3d": True},
    {"system": "hierarchical", "embed_3d": True},
    {"system": "vanderpol", "embed_3d": True, "rotation": np.eye(2)},
    {"system": "vanderpol", "embed_3d": True, "class_rotations": {4: np.eye(2)}},
    {"system": "vanderpol", "embed_3d": True, "center": (0, 0, 0)},
    {"system": "vanderpol", "embed_3d": True, "scale": (1, 1, 1)},
])
def test_invalid_embeddings_and_dimension_mismatches_are_rejected(kwargs):
    with pytest.raises((TypeError, ValueError)):
        Dynamics(**kwargs)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_embedding_does_not_accept_a_three_dimensional_initial_state(backend):
    config = configuration("vanderpol", frames=1)
    images, labels, initial = np.ones((1, 3, 3), np.float32), np.array([0]), np.ones((1, 3), np.float32)
    if backend == "torch":
        torch = pytest.importorskip("torch")
        from dynamical_mnist.torch import generate as native
        images, labels, initial = torch.from_numpy(images), torch.from_numpy(labels), torch.from_numpy(initial)
    elif backend == "jax":
        pytest.importorskip("jax")
        from dynamical_mnist.jax import generate as native
    else:
        native = generate
    with pytest.raises(ValueError):
        native(images, labels, config, initial_state=initial)
