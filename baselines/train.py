"""Train a small JAX CNN + latent dynamics model on one benchmark task.

python -m baselines.train --task lorenz --architecture transformer --root data
"""
from __future__ import annotations
import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from .models import init_model

def save_checkpoint(directory, params, model_config):
    """Portable arrays + JSON, without pickled Python objects."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.json").write_text(json.dumps(model_config, indent=2) + "\n")
    np.savez_compressed(directory / "weights.npz",
                        *[np.asarray(x) for x in jax.tree_util.tree_leaves(params)])


def load_checkpoint(directory):
    directory = Path(directory)
    config = json.loads((directory / "model.json").read_text())
    template = init_model(jax.random.key(0), **config)
    leaves, structure = jax.tree_util.tree_flatten(template)
    with np.load(directory / "weights.npz", allow_pickle=False) as saved:
        if set(saved.files) != {f"arr_{i}" for i in range(len(leaves))}:
            raise ValueError("checkpoint arrays do not match model.json")
        arrays = [saved[f"arr_{i}"] for i in range(len(leaves))]
    if any(a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(a).all()
           for a, b in zip(arrays, leaves)):
        raise ValueError("checkpoint needs finite arrays with the expected shapes and dtypes")
    return jax.tree_util.tree_unflatten(structure, [jnp.asarray(a) for a in arrays])


def main():
    # The single-task CLI uses exactly the benchmark training/evaluation protocol.
    from .benchmark import main as benchmark_main
    benchmark_main(single=True)

if __name__ == "__main__":
    main()
