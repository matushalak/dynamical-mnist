# dynamical-mnist

MNIST sequences with **fixed digit shapes and labels**, driven by changing pixel
intensities. Choose the dynamics, the image layout, and optional class-specific
parameters or rotations. Native NumPy, PyTorch, and JAX APIs.

## Choose the dynamics

![Supported single-system dynamics](docs/overview/systems.gif)

Sinusoids (1–3 coordinates), Van der Pol, FitzHugh–Nagumo, torus, Rössler, and
Lorenz. Rössler includes periodic through chaotic presets. Chaotic motion is
bounded and recurrent, but does not repeat an exact cycle.

## Choose the image layout

![Global, halves, thirds, RGB, and local coupling](docs/overview/modes.gif)

Use `layout="global"`, `"halves"`, `"thirds"`, or `"rgb"`. For a 2D system,
`embed_3d=True` also enables thirds and RGB. Local coupling is an optional system
using `layout="patches"`; [coupling details](docs/dynamics.md#coupled-lorenz-systems)
stay separate from the basic API.

## Generate sequences

```sh
pip install .             # NumPy only
pip install '.[torch]'    # or '.[jax]'
```

```python
from dynamical_mnist import Dynamics, generate, load_mnist

images, labels = load_mnist("data", train=False, download=True)
config = Dynamics(system="lorenz", layout="rgb", frames=64, burn_in=2000)
sequence = generate(images[:32], labels[:32], config, seed=7)
# sequence.frames: [32, 64, 3, 28, 28]
```

Downloads are explicit. You can also supply your own float images in `[0,1]`
and integer labels. Reuse inputs, configuration, and a backend's seed/key to
reproduce a sequence. `burn_in` counts integration steps; the example discards
20 simulation-time units. [System settings and settling recipes](docs/dynamics.md).

**PyTorch** — generate on your tensors' device, or use a dataset:

```python
import torch
from torch.utils.data import DataLoader
from dynamical_mnist.torch import generate as generate_torch, DynamicalMNIST

sequence = generate_torch(torch.as_tensor(images[:32]),
                          torch.as_tensor(labels[:32]), config, seed=7)
batch = next(iter(DataLoader(DynamicalMNIST(images, labels, config, seed=7),
                             batch_size=32)))
```

**JAX** — generate with an explicit key and compile with `jit`:

```python
import jax
import jax.numpy as jnp
from dynamical_mnist.jax import generate as generate_jax

make_batch = jax.jit(lambda x, y, key: generate_jax(x, y, config, key=key))
sequence = make_batch(jnp.asarray(images[:32]), jnp.asarray(labels[:32]),
                      jax.random.key(7))
```

Frames have shape `[batch, time, channels, height, width]`; labels are `[batch]`.
`states` contains the true system coordinates; `observations` contains normalized,
optionally rotated coordinates; `gains` contains bounded intensity multipliers.
For embedded 2D systems, states stay 2D while observations and gains become 3D.
[Full shape and device details](docs/dynamics.md) · [Dataset and Transformer walkthrough](examples/dataset_and_transformer.ipynb).

## Share dynamics, vary the class view

![Shared Lorenz dynamics with thirds, RGB, and class trajectories](docs/overview/lorenz_classes.gif)

```python
config = Dynamics(system="lorenz", layout="rgb", burn_in=2000,
                  class_rotations="uniform", rotation_seed=2026)
# Or vary the dynamics themselves: class_parameters={3: {"rho": 35.0}}
```

Rotations are fixed per class and leave the underlying trajectory unchanged.
The same option works for embedded 2D systems. Parameters are shared unless
`class_parameters` supplies overrides.

![Separated 2D planes and 3D orientations for all ten classes](docs/overview/class_separation.gif)

`uniform` uses optimized ten-class arrangements: minimum separation **46.67°**
for embedded planes and **128.52°** for full 3D orientations. Changing the seed
preserves those distances. These are numerical designs, without a proof of
global optimality. [Rotation details](docs/dynamics.md#fixed-observation-rotations).

[Reproduce these figures](docs/overview/README.md)

<!-- baseline-results:start -->
## Autoregressive JAX baselines

**CNN encoder → MLP / Transformer / Mamba dynamics → CNN decoder.**
All modules train jointly on horizons sampled uniformly from 25–100 frames.
Columns are the five dynamical systems; rows are Ground-truth RGB, MLP,
Transformer, Mamba, and Ground-truth dynamics. All columns advance together
through 25 context frames and 250 autonomous predictions, using the first
held-out template. In the bottom row, each ground-truth system trajectory
is colored by the RGB it induces in the image (grayscale for the 1D sinusoid).
The marker follows the current frame. Trajectory colors fade to gray over 25 frames,
so each new pass repaints the path. Playback loops restart the sequence.

[Results tables](baselines/RESULTS.md) · [Protocol](baselines/README.md) ·
[Dataset-to-Transformer notebook](examples/dataset_and_transformer.ipynb)

![Five systems as columns; ground-truth RGB, MLP, Transformer, Mamba, and RGB-colored ground-truth dynamics as rows](docs/baselines/rollouts.gif)

<!-- baseline-results:end -->

## Work in progress
> **Task-conditioned dynamics.** Digit identity can set the
> observation orientation while a separate one-hot dynamical-system ID passes
> through a learned embedding layer and small task encoder directly into the
> MLP, Transformer, or Mamba latent dynamics model. Training and autonomous rollout support
> this option; [the example](examples/task_conditioning.py) holds out digit–task
> combinations to study generalization.


## License and citation

[MIT](LICENSE). Cite **Matúš Halák (2026), dynamical-mnist**:
[CITATION.cff](CITATION.cff) · [BibTeX](CITATION.bib) ·
[ORCID](https://orcid.org/0009-0001-0868-2232).
