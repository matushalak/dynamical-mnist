import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from dynamical_mnist import Dynamics, generate as generate_numpy
from dynamical_mnist.jax import generate


def test_every_layout_and_system_jits_and_matches_numpy(templates, generation_case):
    images, labels = templates
    config, initial = generation_case
    expected = generate_numpy(images, labels, config, initial_state=initial)
    compiled = jax.jit(lambda x, y, state: generate(x, y, config, initial_state=state))
    actual = compiled(jnp.asarray(images), jnp.asarray(labels), None if initial is None else jnp.asarray(initial))
    for name in ("frames", "states", "observations", "gains", "labels", "times"):
        value = getattr(actual, name)
        assert isinstance(value, jax.Array)
        np.testing.assert_allclose(np.asarray(value), getattr(expected, name), atol=3e-5, rtol=3e-5)
    assert actual.frames.dtype == actual.states.dtype == actual.gains.dtype == jnp.float32


@pytest.mark.parametrize("system", ["sinusoid", "lorenz", "rossler", "local", "hierarchical",
                                    "vanderpol", "fitzhugh_nagumo", "torus"])
def test_keys_reproduce_single_frame_and_independent_keys_change_ode_states(templates, system):
    images, labels = map(jnp.asarray, templates)
    config = Dynamics(system=system, frames=1, burn_in=0, grid=(2, 2))
    compiled = jax.jit(lambda key: generate(images, labels, config, key=key))
    key1, key2 = jax.random.split(jax.random.PRNGKey(91))
    a, b, c = compiled(key1), compiled(key1), compiled(key2)
    np.testing.assert_array_equal(a.states, b.states)
    np.testing.assert_array_equal(a.frames, b.frames)
    assert a.frames.shape == (3, 1, 1, 8, 8)
    if system != "sinusoid":
        assert not np.array_equal(a.states, c.states)


def test_hashable_static_config_round_trip_works_under_jit(templates):
    import json
    images, labels = map(jnp.asarray, templates)
    config = Dynamics(system="sinusoid", frequencies=(.5, 1.1), layout="halves", frames=3,
                      class_parameters={4: {"phases": .3}})
    restored = Dynamics(**json.loads(json.dumps(config.to_dict())))
    compiled = jax.jit(generate, static_argnames=("config",))
    first, second = compiled(images, labels, config), compiled(images, labels, restored)
    np.testing.assert_array_equal(first.frames, second.frames)


@pytest.mark.parametrize("system", ["lorenz", "rossler", "local", "vanderpol", "fitzhugh_nagumo", "torus"])
def test_vmap_over_templates_labels_and_initial_states_matches_batch_generation(templates, system):
    images, labels = map(jnp.asarray, templates)
    config = Dynamics(system=system, frames=3, burn_in=1, grid=(2, 2))
    shape = (3, 4, 3) if system == "local" else (3, 2) if system in {"vanderpol", "fitzhugh_nagumo", "torus"} else (3, 3)
    initial = jnp.asarray(np.random.default_rng(6).uniform(.5, 1.5, shape).astype(np.float32))
    one = lambda x, y, state: generate(x[None], y[None], config, initial_state=state[None])
    mapped = jax.jit(jax.vmap(one))(images, labels, initial)
    batch = generate(images, labels, config, initial_state=initial)
    np.testing.assert_allclose(mapped.frames[:, 0], batch.frames, atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(mapped.states[:, 0], batch.states, atol=2e-6, rtol=2e-6)
    np.testing.assert_array_equal(mapped.labels[:, 0], batch.labels)


def test_template_gradient_matches_unit_template_render(templates):
    images, labels = map(jnp.asarray, templates)
    config = Dynamics(system="lorenz", layout="rgb", frames=4, burn_in=1)
    initial = jnp.tile(jnp.array([[1., -2., 13.]]), (3, 1))
    gradient = jax.jit(jax.grad(lambda x: generate(x, labels, config, initial_state=initial).frames.sum()))(images)
    expected = generate(jnp.ones_like(images), labels, config, initial_state=initial).frames.sum(axis=(1, 2))
    np.testing.assert_allclose(gradient, expected, atol=2e-6, rtol=1e-6)
    assert np.all(np.asarray(gradient) > 0)


@pytest.mark.parametrize("system", ["lorenz", "rossler", "vanderpol", "fitzhugh_nagumo", "torus"])
def test_initial_state_gradient_matches_finite_difference(templates, system):
    images, labels = map(jnp.asarray, templates)
    two_dimensional = system in {"vanderpol", "fitzhugh_nagumo"}
    config = Dynamics(system=system, layout="halves" if two_dimensional else "thirds", frames=4, burn_in=2)
    values = [[1., -.5]] if two_dimensional or system == "torus" else [[1., -.5, 2.]]
    initial = jnp.tile(jnp.array(values), (3, 1))
    def objective(state):
        result = generate(images, labels, config, initial_state=state)
        return result.frames.mean() + .1*result.states[:, -1, 0].sum()
    gradient = jax.jit(jax.grad(objective))(initial)
    step = 2e-3
    finite_difference = (objective(initial.at[0, 0].add(step))-objective(initial.at[0, 0].add(-step)))/(2*step)
    np.testing.assert_allclose(gradient[0, 0], finite_difference, atol=2e-4, rtol=5e-3)
    assert np.isfinite(gradient).all() and np.abs(np.asarray(gradient)).sum() > 0


def test_invalid_rows_are_marked_nan_under_jit_without_corrupting_valid_rows():
    images = jnp.ones((2, 3, 3))
    labels = jnp.array([0, 10])
    config = Dynamics(system="lorenz", frames=2, burn_in=0)
    initial = jnp.ones((2, 3))
    compiled = jax.jit(lambda x, y, s: generate(x, y, config, initial_state=s))
    sequence = compiled(images, labels, initial)
    for name in ("frames", "states", "observations", "gains"):
        assert np.isfinite(getattr(sequence, name)[0]).all()
        assert np.isnan(getattr(sequence, name)[1]).all()
    sequence = compiled(images, jnp.array([0, 1]), initial.at[1, 0].set(jnp.nan))
    assert np.isfinite(sequence.states[0]).all() and np.isnan(sequence.states[1]).all()
    with pytest.raises(ValueError):
        generate(images, labels, config, initial_state=initial)


def test_divergence_is_explicit_eagerly_and_under_jit():
    images, labels, initial = jnp.ones((1, 3, 3)), jnp.array([0]), jnp.ones((1, 3))
    config = Dynamics(system="lorenz", parameters={"rho": 1e30}, frames=3, burn_in=0)
    with pytest.raises(FloatingPointError):
        generate(images, labels, config, initial_state=initial)
    result = jax.jit(lambda state: generate(images, labels, config, initial_state=state))(initial)
    assert np.isnan(result.frames).all() and np.isnan(result.states).all() and np.isnan(result.gains).all()


def test_class_rotations_jit_and_match_numpy(templates, rotated_case):
    images, labels = templates
    config, initial = rotated_case
    expected = generate_numpy(images, labels, config, initial_state=initial)
    actual = jax.jit(lambda x, y, state: generate(x, y, config, initial_state=state))(
        jnp.asarray(images), jnp.asarray(labels), None if initial is None else jnp.asarray(initial))
    for field in ("states", "observations", "gains", "frames"):
        np.testing.assert_allclose(getattr(actual, field), getattr(expected, field), atol=2e-5, rtol=2e-5)
    assert np.all(actual.frames >= 0) and np.all(actual.frames <= 1)


def test_rotated_class_map_vmap_and_gradient_match_batch_and_finite_difference(templates):
    images, labels = map(jnp.asarray, templates)
    config = Dynamics(system="vanderpol", layout="halves", frames=3, burn_in=2,
                      class_rotations="random", rotation_seed=4)
    initial = jnp.tile(jnp.array([[.7, -.3]]), (3, 1))
    single = lambda x, y, state: generate(x[None], y[None], config, initial_state=state[None])
    mapped = jax.jit(jax.vmap(single))(images, labels, initial)
    batch = generate(images, labels, config, initial_state=initial)
    np.testing.assert_allclose(mapped.observations[:, 0], batch.observations, atol=2e-6)
    objective = lambda state: generate(images, labels, config, initial_state=state).frames.mean()
    derivative = jax.jit(jax.grad(objective))(initial)
    numerical = (objective(initial.at[1, 0].add(.002))-objective(initial.at[1, 0].add(-.002)))/.004
    np.testing.assert_allclose(derivative[1, 0], numerical, atol=2e-5, rtol=.01)
