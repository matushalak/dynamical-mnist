"""Work in progress: task-conditioned dynamics and held-out digit-task pairs.

Run from the repository root: ``python -m examples.task_conditioning``.
This prepares data and an untrained model; it does not run a baseline.
Install the ``baselines`` extra first. To train explicitly:

    data, model_config, params = prepare(images, labels)
    from baselines.training import train_model
    train = ~data['held_out']
    params, history = train_model(
        params, data['frames'][train], context=25, horizons=(25, 50, 100),
        task_onehots=data['task_onehots'][train])
    from baselines.models import rollout
    held_out = data['held_out']
    predicted_frames, predicted_latents = rollout(
        params, data['frames'][held_out, :25], horizon=100,
        task_onehot=data['task_onehots'][held_out])

Pass the matching task_onehot to models.rollout at evaluation time. Save
model_config with save_checkpoint; preserve data['task_names'] and configs too.
Use separate official MNIST test templates when evaluating: the mask here
isolates combinations, not image identities. A held-out combination uses a
known system and a known digit; it does not establish unseen-system transfer.
"""
from dataclasses import replace

import jax
import numpy as np

from dynamical_mnist import Dynamics, generate, load_mnist
from baselines.models import init_model


def prepare(images, labels, *, frames=125, seed=0):
    """Cross every supplied digit with three independently specified systems.

    A single SO(3) rotation table is shared by all tasks. Canonical 2D dynamics
    are zero-padded before rotation; all observations have the same RGB shape.
    Neither task identity nor dynamics parameters depend on the digit label.
    """
    shared = Dynamics(system='lorenz', layout='rgb', frames=frames,
                      class_rotations='uniform', rotation_seed=2026)
    configs = (
        shared,
        replace(shared, system='rossler', parameters=None, center=None, scale=None),
        replace(shared, system='vanderpol', parameters=None, center=None,
                scale=None, embed_3d=True),
    )
    sequences = [generate(images, labels, cfg, seed=seed) for cfg in configs]
    task_ids = np.repeat(np.arange(len(configs)), len(images))
    digit_labels = np.concatenate([sequence.labels for sequence in sequences])
    data = dict(
        frames=np.concatenate([sequence.frames for sequence in sequences]),
        labels=digit_labels,
        task_ids=task_ids,
        task_onehots=np.eye(len(configs), dtype=np.float32)[task_ids],
        held_out=(digit_labels % len(configs) == task_ids),
        task_names=tuple(cfg.system for cfg in configs),
        configs=tuple(cfg.to_dict() for cfg in configs),
    )
    model_config = dict(architecture='transformer', channels=3, width=32,
                        layers=2, latent_dim=32, num_tasks=len(configs),
                        task_embedding_dim=16)
    return data, model_config, init_model(jax.random.key(seed), **model_config)


if __name__ == '__main__':
    images, labels = load_mnist('data', train=True)
    # Include each digit without a large allocation or an experiment run.
    ids = np.concatenate([np.flatnonzero(labels == digit)[:2] for digit in range(10)])
    data, model_config, params = prepare(images[ids], labels[ids])
    print('Prepared:', data['frames'].shape, 'tasks:', data['task_names'])
    print('Training pairs:', int((~data['held_out']).sum()),
          'held-out pairs:', int(data['held_out'].sum()))
    print('Model initialized; no training performed.')
