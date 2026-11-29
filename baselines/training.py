"""Shared end-to-end training used by the benchmark, CLI and notebook."""
from collections import Counter
import jax
import jax.numpy as jnp
import numpy as np
import optax
from .models import autoregressive_loss

TRAIN_HORIZONS = tuple(range(25, 101))


def make_optimizer():
    return optax.chain(optax.clip_by_global_norm(1.), optax.adam(1e-3))


def make_train_step(optimizer):
    # JAX caches one executable per context/target shape and model parameter tree.
    @jax.jit
    def step(params, state, context, targets):
        (value, metrics), gradients = jax.value_and_grad(
            autoregressive_loss, has_aux=True)(params, context, targets)
        updates, state = optimizer.update(gradients, state, params)
        return optax.apply_updates(params, updates), state, value, metrics
    return step


def sample_batch(frames, rng, batch_size=8, context=25, horizons=TRAIN_HORIZONS):
    """Uniformly sample a horizon and then independent sequence/window indices."""
    if (batch_size < 1 or context < 1 or not horizons or min(horizons) < 1
            or context + max(horizons) > frames.shape[1]):
        raise ValueError('positive sizes and horizons fitting the sequence required')
    horizon = int(rng.choice(horizons))
    ids = rng.integers(len(frames), size=batch_size)
    starts = rng.integers(0, frames.shape[1] - context - horizon + 1, size=batch_size)
    window = frames[ids[:, None], starts[:, None] + np.arange(context + horizon)]
    return jnp.asarray(window[:, :context]), jnp.asarray(window[:, context:]), horizon


def train_model(params, frames, *, steps=1000, batch_size=8, context=25,
                horizons=TRAIN_HORIZONS, seed=200, step_fn=None, optimizer=None,
                log_every=100, prefix=''):
    if steps < 1:
        raise ValueError('steps must be positive')
    optimizer = make_optimizer() if optimizer is None else optimizer
    step_fn = make_train_step(optimizer) if step_fn is None else step_fn
    state = optimizer.init(params)
    rng = np.random.default_rng(seed)
    counts = Counter()
    records = []
    for i in range(steps):
        observed, targets, horizon = sample_batch(frames, rng, batch_size, context, horizons)
        params, state, value, metrics = step_fn(params, state, observed, targets)
        record = dict(step=i+1, horizon=horizon, loss=float(value),
                      **{k: float(v) for k,v in metrics.items()})
        if not all(np.isfinite(v) for v in record.values()):
            raise ValueError(f'Nonfinite training objective: {prefix} step {i+1}')
        counts[horizon] += 1
        records.append(record)
        if log_every and ((i+1) % log_every == 0 or i+1 == steps):
            print(prefix, 'step', i+1, 'horizon', horizon,
                  'loss', record['loss'], flush=True)
    return params, dict(horizon_counts={str(k):v for k,v in sorted(counts.items())},
                        history=records)
