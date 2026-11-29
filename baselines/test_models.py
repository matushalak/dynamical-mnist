"""Causality, matched architecture and autonomous prediction checks."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from .models import (ARCHITECTURES, _selective_parallel, _selective_recurrence,
                     encode, init_model, loss, predict, rollout)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_framewise_encoder_and_causal_predictor(architecture):
    params = init_model(jax.random.key(0), architecture, channels=1, width=8, layers=1, latent_dim=4)
    assert tuple(params["predictor"]["blocks"]) == (architecture,)
    assert set(params["encoder"]) == {"conv1", "conv2", "out"}
    x = jax.random.normal(jax.random.key(1), (2, 6, 1, 28, 28))
    altered = x.at[:, 3:].set(100.)
    mu = encode(params, x)
    np.testing.assert_allclose(mu[:, :3], encode(params, altered)[:, :3], atol=1e-6)
    prediction = predict(params, mu)
    np.testing.assert_allclose(prediction[:, :3],
        predict(params, mu.at[:, 3:].set(-100.))[:, :3], atol=1e-6)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_rollout_matches_explicit_growing_history_and_gradients(architecture):
    params = init_model(jax.random.key(2), architecture, channels=1, width=8, layers=1, latent_dim=4)
    x = jax.random.uniform(jax.random.key(3), (2, 4, 1, 28, 28))
    images, latents = jax.jit(lambda p, x: rollout(p, x, 3))(params, x)
    history = encode(params, x)
    for _ in range(3):
        future = predict(params, history)[:, -1:]
        history = jnp.concatenate((history, future), axis=1)
    np.testing.assert_allclose(latents, history[:, -3:], atol=3e-6, rtol=3e-5)
    assert images.shape == (2, 3, 1, 28, 28)
    assert np.all((np.asarray(images) >= 0) & (np.asarray(images) <= 1))
    value, gradients = jax.jit(jax.value_and_grad(loss))(params, x, jax.random.key(4))
    assert np.isfinite(value)
    for branch in ("encoder", "predictor", "decoder"):
        leaves = jax.tree_util.tree_leaves(gradients[branch])
        assert all(np.isfinite(leaf).all() for leaf in leaves)
        assert sum(float(jnp.sum(jnp.abs(leaf))) for leaf in leaves) > 0


def test_mamba_parallel_matches_serial_state_recurrence():
    rng = np.random.default_rng(5)
    arrays = [jnp.asarray(rng.normal(size=shape), dtype=jnp.float32)
              for shape in ((2, 9, 8), (2, 9, 8), (2, 9, 3), (2, 9, 3), (8, 3), (8,))]
    arrays[1] = jax.nn.softplus(arrays[1])
    arrays[4] = -jnp.exp(arrays[4])
    np.testing.assert_allclose(_selective_parallel(*arrays), _selective_recurrence(*arrays),
                               rtol=2e-5, atol=2e-5)


def test_checkpoint_roundtrip(tmp_path):
    pytest.importorskip("optax")
    from .train import load_checkpoint, save_checkpoint
    config = dict(architecture="mamba", channels=1, width=8, layers=1, latent_dim=4)
    params = init_model(jax.random.key(6), **config)
    save_checkpoint(tmp_path, params, config)
    restored = load_checkpoint(tmp_path)
    for before, after in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(restored)):
        np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("corruption", ["missing", "extra", "nonfinite", "dtype"])
def test_checkpoint_rejects_incompatible_or_corrupt_arrays(tmp_path, corruption):
    pytest.importorskip("optax")
    from .train import load_checkpoint, save_checkpoint
    config = dict(architecture="mlp", channels=1, width=8, layers=1, latent_dim=4)
    save_checkpoint(tmp_path, init_model(jax.random.key(7), **config), config)
    with np.load(tmp_path / "weights.npz") as saved:
        arrays = {name: saved[name] for name in saved.files}
    if corruption == "missing":
        del arrays["arr_0"]
    elif corruption == "extra":
        arrays["unexpected"] = np.zeros(1, np.float32)
    elif corruption == "nonfinite":
        arrays["arr_0"].flat[0] = np.nan
    else:
        arrays["arr_0"] = arrays["arr_0"].astype(np.float64)
    np.savez_compressed(tmp_path / "weights.npz", **arrays)
    with pytest.raises(ValueError, match="checkpoint"):
        load_checkpoint(tmp_path)


def test_visual_modules_identical_for_all_architectures():
    models = [init_model(jax.random.key(42), name) for name in ARCHITECTURES]
    for branch in ("encoder", "decoder"):
        reference = jax.tree_util.tree_leaves(models[0][branch])
        for model in models[1:]:
            for a, b in zip(reference, jax.tree_util.tree_leaves(model[branch])):
                np.testing.assert_array_equal(a, b)


def test_encoder_has_no_cross_frame_dependence():
    params = init_model(jax.random.key(0))
    x = jax.random.uniform(jax.random.key(1), (1, 4, 1, 28, 28))
    z = encode(params, x)
    changed = encode(params, x.at[:, 1].set(0))
    np.testing.assert_array_equal(z[:, [0, 2, 3]], changed[:, [0, 2, 3]])


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_feedback_is_predicted_latent_not_decoded_reencoding(architecture):
    params = init_model(jax.random.key(0), architecture, width=8, layers=1, latent_dim=4)
    context = jnp.ones((1, 3, 1, 28, 28)) * .4
    _, z = rollout(params, context, 3)
    # Altering the decoder cannot change any autoregressive latent prediction.
    altered = dict(params, decoder=jax.tree_util.tree_map(jnp.zeros_like, params["decoder"]))
    _, changed = rollout(altered, context, 3)
    np.testing.assert_array_equal(z, changed)


def test_horizon_metrics_use_prefix_and_endpoint_correctly():
    from .benchmark import image_metrics
    target = np.zeros((2, 4, 3, 28, 28), np.float32)
    prediction = np.broadcast_to(np.arange(1, 5)[None, :, None, None, None], target.shape)
    metrics = image_metrics(prediction, target, np.ones((2,28,28)), horizons=(1,4))
    assert metrics['1']['pixel_mse'] == 1
    assert metrics['4']['pixel_mse'] == 7.5
    assert metrics['4']['endpoint_mse'] == 16
    assert metrics['4']['foreground_mse'] == 7.5


@pytest.mark.parametrize('architecture', ARCHITECTURES)
def test_autoregressive_future_loss_updates_every_module(architecture):
    from .models import autoregressive_loss
    params = init_model(jax.random.key(3), architecture, width=8, layers=1, latent_dim=4)
    frames = jax.random.uniform(jax.random.key(5), (1, 7, 1, 28, 28))
    # Zero reconstruction weight isolates learning from autonomous future error.
    objective = lambda p: autoregressive_loss(p, frames[:, :3], frames[:, 3:], 0.)[0]
    value, grad = jax.jit(jax.value_and_grad(objective))(params)
    assert np.isfinite(value)
    for branch in ('encoder', 'predictor', 'next', 'decoder'):
        leaves = jax.tree_util.tree_leaves(grad[branch])
        assert all(np.isfinite(x).all() for x in leaves)
        assert sum(float(jnp.sum(x*x)) for x in leaves) > 0


@pytest.mark.parametrize('architecture', ARCHITECTURES)
def test_rollout_gradient_matches_untruncated_reference(architecture):
    from .models import decode
    params = init_model(jax.random.key(6), architecture, width=8, layers=1, latent_dim=4)
    context = jax.random.uniform(jax.random.key(7), (1, 3, 1, 28, 28))
    def reference(p):
        z = encode(p, context)
        for _ in range(4):
            z = jnp.concatenate((z, predict(p,z)[:, -1:]), axis=1)
        # Only the last frame is scored: gradients must cross previous predictions.
        return jnp.mean(decode(p,z[:, -1:])**2)
    def actual(p):
        return jnp.mean(rollout(p,context,4)[0][:,-1:]**2)
    expected = jax.jit(jax.grad(reference))(params)
    observed = jax.jit(jax.grad(actual))(params)
    for a,b in zip(jax.tree_util.tree_leaves(expected),jax.tree_util.tree_leaves(observed)):
        np.testing.assert_allclose(a,b,rtol=2e-4,atol=2e-7)


def test_joint_loss_scores_future_without_encoding_it():
    from .models import autoregressive_loss
    params = init_model(jax.random.key(0), width=8, layers=1, latent_dim=4)
    context = jnp.ones((1, 3, 1, 28, 28)) * .5
    targets = jnp.ones((1, 5, 1, 28, 28)) * .3
    value, parts = autoregressive_loss(params,context,targets)
    expected = jnp.mean((rollout(params,context,5)[0]-targets)**2)
    np.testing.assert_allclose(parts['forecast_mse'],expected,rtol=1e-6)
    _, changed = autoregressive_loss(params,context,targets*2)
    np.testing.assert_array_equal(parts['reconstruction_mse'],changed['reconstruction_mse'])
    np.testing.assert_allclose(value,parts['forecast_mse']+parts['reconstruction_mse'])


def test_variable_horizon_sampling_is_matched_and_contiguous():
    from .training import sample_batch, TRAIN_HORIZONS
    frames = np.broadcast_to(np.arange(125)[None,:,None,None,None],(12,125,1,28,28)).copy()
    left,right = np.random.default_rng(8),np.random.default_rng(8)
    seen = set()
    for _ in range(1000):
        context,target,h = sample_batch(frames,left)
        again_context,again_target,again_h = sample_batch(frames,right)
        assert h==again_h
        np.testing.assert_array_equal(context,again_context)
        np.testing.assert_array_equal(target,again_target)
        window = np.concatenate((context,target),axis=1)
        np.testing.assert_array_equal(np.diff(window[:,:,0,0,0],axis=1),np.ones((8,24+h)))
        assert context.shape[1]==25 and target.shape[1]==h
        seen.add(h)
    assert seen==set(TRAIN_HORIZONS)


def test_rgb_benchmark_layouts_preserve_canonical_dynamics():
    from dataclasses import replace
    from dynamical_mnist import generate
    from .benchmark import task_configs, PLANAR_RGB_ROTATION
    rotation = np.asarray(PLANAR_RGB_ROTATION)
    np.testing.assert_allclose(rotation.T@rotation,np.eye(3),atol=1e-7)
    np.testing.assert_allclose(np.linalg.det(rotation),1.,atol=1e-7)
    assert np.all(np.linalg.norm(rotation[:,:2],axis=1)>0)
    rgb,striped = task_configs(),task_configs('striped')
    images = np.ones((2,28,28),np.float32)
    labels = np.array([0,8])
    for name,cfg in rgb.items():
        if cfg.is_coupled:
            assert cfg.layout=='patches'
        elif cfg.dimensions==1:
            assert cfg.layout=='global'
        else:
            assert cfg.layout=='rgb'
            if cfg.dimensions==2:assert cfg.embed_3d
        a = generate(images,labels,replace(cfg,frames=8,burn_in=0),seed=7)
        b = generate(images,labels,replace(striped[name],frames=8,burn_in=0),seed=7)
        np.testing.assert_array_equal(a.states,b.states)
        if cfg.dimensions==2:
            assert np.all(np.std(a.frames[0,:,:,14,14],axis=0)>1e-6)


def test_reuse_requires_identical_task_and_training_configuration():
    from copy import deepcopy
    from .benchmark import reusable_record
    metadata = dict(seed=0,train_horizons=list(range(1,33)),task_configs={'x':{'layout':'rgb'}},
        evaluation_task_configs={'x':{'frames':108}},source_sha256={'baselines/models.py':'a'},
        results={'x':{'models':{'mlp':{'metrics':{}}}}})
    assert reusable_record(metadata,metadata,'x','mlp')=={'metrics':{}}
    for field,value in (('seed',1),('train_horizons',[1,2]),
                        ('task_configs',{'x':{'layout':'thirds'}}),
                        ('source_sha256',{'baselines/models.py':'b'})):
        altered=deepcopy(metadata);altered[field]=value
        assert reusable_record(metadata,altered,'x','mlp') is None
