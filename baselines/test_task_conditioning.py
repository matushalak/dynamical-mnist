"""Task identity, causality, autonomous gradients and data alignment."""
import numpy as np
import pytest

jax = pytest.importorskip('jax')
jnp = pytest.importorskip('jax.numpy')
from .models import (ARCHITECTURES, init_model, predict, rollout_latents,
                     autoregressive_loss)


@pytest.mark.parametrize('architecture', ARCHITECTURES)
def test_task_conditioning_and_autonomous_gradients(architecture):
    params = init_model(jax.random.key(1), architecture, width=8, layers=1,
                        latent_dim=4, num_tasks=3, task_embedding_dim=5)
    z = jax.random.normal(jax.random.key(2), (1, 3, 4))
    task = jnp.eye(3)[:1]
    prediction = predict(params, z, task)
    assert not np.allclose(prediction, predict(params, z, jnp.eye(3)[1:2]), atol=1e-8)
    np.testing.assert_allclose(prediction[:, :2],
        predict(params, z.at[:, 2:].set(99), task)[:, :2], atol=1e-6)
    actual = jax.jit(lambda p, z, t: rollout_latents(p, z, 3, t))(params, z, task)
    history = z
    for _ in range(3):
        history = jnp.concatenate((history, predict(params, history, task)[:, -1:]), axis=1)
    np.testing.assert_allclose(actual, history[:, -3:], rtol=3e-5, atol=3e-6)

    frames = jax.random.uniform(jax.random.key(3), (1, 4, 1, 28, 28))
    objective = lambda p: autoregressive_loss(
        p, frames[:, :2], frames[:, 2:], reconstruction_weight=0., task_onehot=task)[0]
    value, gradients = jax.jit(jax.value_and_grad(objective))(params)
    assert np.isfinite(value)
    for branch in gradients['predictor']['task'].values():
        leaves = jax.tree_util.tree_leaves(branch)
        assert all(np.isfinite(x).all() for x in leaves)
        assert sum(float(jnp.sum(x*x)) for x in leaves) > 0
    # Only the supplied task's embedding row receives a gradient.
    np.testing.assert_array_equal(gradients['predictor']['task']['embedding'][1:], 0)


def test_task_input_contract_and_default_compatibility():
    plain = init_model(jax.random.key(0), width=8, layers=1, latent_dim=4)
    conditioned = init_model(jax.random.key(0), width=8, layers=1, latent_dim=4, num_tasks=2)
    for branch in ('encoder', 'decoder', 'next'):
        for a, b in zip(jax.tree_util.tree_leaves(plain[branch]),
                        jax.tree_util.tree_leaves(conditioned[branch])):
            np.testing.assert_array_equal(a, b)
    z = jnp.ones((1, 3, 4))
    with pytest.raises(ValueError, match='requires task_onehot'):
        predict(conditioned, z)
    with pytest.raises(ValueError, match='shape'):
        predict(conditioned, z, jnp.ones((1, 3)))
    with pytest.raises(ValueError, match='num_tasks'):
        predict(plain, z, jnp.ones((1, 2)))
    for kwargs in ({'num_tasks': -1}, {'num_tasks': True}, {'task_embedding_dim': 0}):
        with pytest.raises(ValueError):
            init_model(jax.random.key(0), **kwargs)


def test_sampling_keeps_task_ids_aligned_and_training_step_accepts_them():
    pytest.importorskip('optax')
    from .training import sample_batch, make_optimizer, make_train_step
    frames = np.broadcast_to(np.arange(3)[:, None, None, None, None] / 3,
                              (3, 5, 1, 28, 28)).astype(np.float32)
    onehots = np.eye(3, dtype=np.float32)
    context, targets, horizon, task = sample_batch(
        frames, np.random.default_rng(0), 2, 2, (2,), onehots)
    np.testing.assert_array_equal(np.rint(np.asarray(context[:, 0, 0, 0, 0])*3),
                                  np.argmax(task, axis=1))
    params = init_model(jax.random.key(1), width=8, layers=1, latent_dim=4, num_tasks=3)
    optimizer = make_optimizer()
    updated, _, value, _ = make_train_step(optimizer)(
        params, optimizer.init(params), context, targets, task)
    assert np.isfinite(value)
    assert not np.array_equal(params['predictor']['task']['embedding'],
                              updated['predictor']['task']['embedding'])
    with pytest.raises(ValueError, match='one-hot'):
        sample_batch(frames, np.random.default_rng(0), 2, 2, (2,), onehots * .5)


def test_conditioned_checkpoint_roundtrip(tmp_path):
    from .train import save_checkpoint, load_checkpoint
    config = dict(width=8, layers=1, latent_dim=4, num_tasks=3, task_embedding_dim=5)
    params = init_model(jax.random.key(0), **config)
    save_checkpoint(tmp_path, params, config)
    restored = load_checkpoint(tmp_path)
    for a, b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(restored)):
        np.testing.assert_array_equal(a, b)


def test_example_crosses_systems_and_digits_with_shared_rotations():
    from examples.task_conditioning import prepare
    from dynamical_mnist import Dynamics, generate
    images = np.ones((10, 28, 28), np.float32)
    labels = np.arange(10)
    data, config, _ = prepare(images, labels, frames=3)
    assert data['frames'].shape == (30, 3, 3, 28, 28)
    assert data['task_names'] == ('lorenz', 'rossler', 'vanderpol')
    assert data['held_out'].sum() == 10
    for mask in (data['held_out'], ~data['held_out']):
        assert set(data['labels'][mask]) == set(range(10))
        assert set(data['task_ids'][mask]) == {0, 1, 2}
    rotations = data['configs'][0]['class_rotations']
    for cfg in data['configs']:
        assert cfg['class_rotations'] == rotations
        assert not cfg['class_parameters']
        # Changing only the digit rotates observations, not canonical dynamics.
        a = generate(images[:1], labels[:1], Dynamics(**cfg), seed=7)
        b = generate(images[:1], labels[1:2], Dynamics(**cfg), seed=7)
        np.testing.assert_array_equal(a.states, b.states)
        assert not np.allclose(a.observations, b.observations)
