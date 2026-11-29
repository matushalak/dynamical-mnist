# Systems, observations, and reproducibility

`Dynamics` separates a generating system from its image layout. Configurations
are immutable; `config.to_dict()` returns JSON-safe settings. `generate` accepts
finite float templates `[B,H,W]` or `[B,1,H,W]` in `[0,1]` and categorical integer
labels `[B]` in `0…9`. Generation does not rotate, translate, deform, or replace
templates, and never changes labels over time.

## Signals and bounded gains

For `system="sinusoid"`, the length of `frequencies` determines `D=1,2,3`.
Scalar or length-one `amplitudes` and `phases` broadcast to those coordinates:

```text
s_d(t) = amplitude_d * sin(2*pi*frequency_d*t + phase_d)
g_d(t) = floor + (1-floor) * (1+s_d(t))/2  # without observation rotations
```

Frequencies are cycles per simulation-time unit, phases are radians, and
amplitudes lie in `[0,1]`. Defaults are frequency 1, amplitude 1, phase 0, and
`floor=0.2`. Amplitude zero produces the midpoint gain `(1+floor)/2`.
`Sequence.states` contains the amplitude-scaled signal values `s`, not phases.
In general, several sine values alone are not a closed autonomous state: missing
phase/derivative information can make identical instantaneous values evolve
differently. Equal-frequency sine/cosine coordinates are a special convenient pair.

```python
Dynamics(system="sinusoid", frequencies=0.5, layout="global")
Dynamics(system="sinusoid", frequencies=(0.5, 0.5),
         phases=(0.0, 1.57079632679), layout="halves")
Dynamics(system="sinusoid", frequencies=(0.25, 0.375, 0.5),
         phases=(0.0, 1.57, 0.79), layout="rgb")
```

ODE and torus coordinates use a fixed bounded observation map:

```text
normalized(t) = (state(t)-center)/scale
observation(t) = R_class @ E(normalized(t))  # identity rotation unless requested
g_d(t) = floor + (1-floor) * (1+tanh(observation_d(t)))/2
```

`center` and positive `scale` can be scalar or coordinate-length vectors. Lorenz
defaults are center `(0,0,25)`, scale `15`; Rössler defaults are center `(0,0,0)`,
scale `10`. These affect observations, not the integrated physical states.
`floor` lies in `(0,1]`, so valid gains remain in `[floor,1]`. This bounds image
intensities; it does not make arbitrary ODE parameters numerically stable.
`E` is the identity unless `embed_3d=True`, when it zero-pads two coordinates
to three before rotation; see [embedding](#embedding-a-2d-system-in-3d).

## Fixed observation rotations

`Sequence.states` always contains canonical generating coordinates;
`Sequence.observations` contains the fixed normalized/rotated coordinates fed
to the gain map. A rotation changes the observation function, not the ODE or
its initial condition. To compare rotated observations of exactly the same
trajectory, use shared physical parameters and explicit identical initial states.

```python
import numpy as np
from dynamical_mnist import Dynamics, generate

config = Dynamics(system="lorenz", layout="thirds", burn_in=2000,
                  class_rotations="uniform", rotation_seed=2026)
initial = np.tile(np.array([[1., 1., 20.]], np.float32), (len(images), 1))
sequence = generate(images, labels, config, seed=7, initial_state=initial)

# An explicit quarter-turn for one class in a two-dimensional system:
planar = Dynamics(system="vanderpol", layout="halves",
                  class_rotations={3: ((0., -1.), (1., 0.))})
```

`rotation=R` applies one shared proper rotation. `class_rotations={digit: R}`
overrides it for selected classes; unlisted classes inherit the shared rotation
or identity. Matrices must be SO(2) or SO(3), according to the observation
coordinate count (`config.observation_dimensions`).
One-dimensional and coupled systems reject rotations. Rotations are fixed over
time; changing class labels along a trajectory is not supported.
Rotations alone do not guarantee class-distinct trajectory distributions;
rotating a circular orbit, for example, can simply shift its phase.

`class_rotations="uniform"` selects a deterministic, well-separated set of ten
proper rotations matched to the observation geometry:

The design is fixed for all ten digit classes. Batch subsets reuse their
assigned matrices; orientations are not repacked per batch.

- Ordinary 2D observations use ten equally spaced SO(2) angles.
- Embedded 2D observations separate the planes' **unoriented normals**:
  `angle(i,j)=acos(abs(dot(n_i,n_j)))`. Normals `n` and `-n` describe the same plane.
- Native 3D observations separate full SO(3) orientations using their relative
  rotation angle, `acos((trace(R_i.T @ R_j)-1)/2)`.

`rotation_seed` changes only the shared global orientation and class assignment,
preserving pairwise distances. Embedded planes retain their fixed tangent
frames under that common transformation. This is a finite geometric design, not a claim of globally
optimal packing or equal distance between every pair. The resolved float32
matrices, not merely a seed, are serialized by `config.to_dict()`.

For controls, `class_rotations="random"` retains independent seeded proper
rotations from a Gaussian-QR construction; explicit per-class matrices remain
available. Rotation configuration uses its own seed, independent of sequence
generation. [Orientation overview and measured separations](gallery/rotation_separation.png)
show the ten-class design used by the examples. [Design audit and references](rotation_design.json)
record the construction and its comparison to published packing tables.

For the serialized float32 matrices at seed 2026, the measured minimum angles are:

| Observation geometry | Minimum separation |
|---|---:|
| Ordinary 2D angles | 36.00° |
| Embedded, unoriented plane normals | 46.67° |
| Full 3D orientations | 128.52° |

These geometric distances do not guarantee that a symmetric attractor or its
image observations make every class distinguishable.

Sinusoids need a separate bounded rule. If **any** rotation is enabled, all
classes use `observations = R_class @ E(states/sqrt(D))`, then the affine sine
gain map. The fixed factor preserves amplitude changes and bounds every
rotated coordinate when amplitudes are in `[0,1]`. Even an explicit identity
rotation therefore changes multidimensional sinusoidal scaling. Unlisted
classes also use this factor when another class has a rotation. A tiny
`[-1,1]` guard before the affine gain map protects against numerical roundoff;
returned states and observations are not clipped. With rotations disabled,
the original sinusoidal observation rule is unchanged.

## Embedding a 2D system in 3D

Set `embed_3d=True` for a single system with two canonical coordinates:
two-coordinate sinusoids, van der Pol, or FitzHugh–Nagumo. This enables
`thirds` and `rgb` layouts while leaving the canonical dynamics unchanged:

```text
canonical state:        s = (s1, s2)
normalized coordinates: q = (s-center)/scale       # ODEs
padded coordinates:    p = (q1, q2, 0)
observations:          u = R_class @ p
gains:                 g = floor + (1-floor)*(1+tanh(u))/2
```

The 2D normalization precedes zero padding and rotation. For sinusoidal
signals, use `q=s` without rotations or `q=s/sqrt(2)` when any rotation is
enabled, then the existing affine sine gain rule. Embedding alone does not
rescale unrotated sinusoids. Without rotation the third observation is zero,
giving the midpoint gain `(1+floor)/2` in the third band/channel.

`states` remains `[B,T,2]`; `observations` and `gains` become `[B,T,3]`.
`initial_state`, `center`, and `scale` remain two-dimensional for these ODEs.
`config.dimensions` is 2 and `config.observation_dimensions` is 3. Shared and
class-specific rotations now require SO(3) matrices; `uniform` selects the
plane-normal code and `random` samples SO(3). With embedding disabled, the
ordinary SO(2) behavior is unchanged. Three-dimensional and coupled systems
reject `embed_3d=True`.

Each class's observations lie in a fixed plane through the origin, with normal
equal to column 3 of its rotation matrix. The third coordinate is a view of the
same two-dimensional dynamics, not an additional state variable. Componentwise
`tanh` can bend the curve in **gain** space; the gallery therefore plots the
pre-gain `observations` when showing the plane.

```python
Dynamics(system="sinusoid", frequencies=(.5, .5), phases=(1.57079632679, 0.),
         layout="rgb", embed_3d=True, class_rotations="uniform", rotation_seed=2026)
Dynamics(system="vanderpol", layout="thirds", embed_3d=True,
         parameters={"mu": 3.}, scale=(2., 5.), burn_in=10000)
```

## Two-dimensional systems

These systems use `global` or `halves` layouts (or `thirds`/`rgb` with
`embed_3d=True`) and return canonical states
`[B,T,2]`. The gallery uses horizontal halves, so both coordinates affect the
image. All parameter dictionaries below can also be supplied by class.

### Van der Pol

```text
dx/dt = y
dy/dt = mu*(1-x*x)*y-x
```

Default `mu=1`, center `(0,0)`, scale `(2,2)`. Small positive `mu` gives smoother
oscillation; larger positive values separate slow motion from fast transitions.
The gallery compares `mu=0.2` and `mu=3`. The latter uses observation scale
`(2,5)` to accommodate its larger y excursions. These are illustrative choices,
not claims that all parameter changes preserve one regime. See the autonomous
model discussion in [Belousov et al.](https://arxiv.org/html/1908.05313v2).

### FitzHugh–Nagumo

```text
dv/dt = v-v^3/3-w+current
dw/dt = (v+a-b*w)/tau
```

Defaults are `a=0.7`, `b=0.8`, `tau=12.5`, `current=0.5`, center `(0,0)`, and
scale `(2,1)`. This conventional rescaled form is specified explicitly to avoid
mixing parameter conventions. It is an excitable/oscillatory model, not a
calibrated physiological voltage simulation; [FitzHugh (1961)](https://pmc.ncbi.nlm.nih.gov/articles/PMC1366333/)
introduces the underlying model family. The gallery's constant-current example
shows repetitive spikes; other currents and initial conditions can show rest
or transient excursions.

```python
Dynamics(system="vanderpol", parameters={"mu": 3.}, layout="halves")
Dynamics(system="fitzhugh_nagumo", parameters={"current": 0.5}, layout="halves")
```

## Analytic torus

The torus evolves two phases analytically and embeds them in three dimensions:

```text
theta(t) = theta0 + 2*pi*frequency1*t
phi(t) = phi0 + 2*pi*frequency2*t
x(t) = (major_radius + minor_radius*cos(theta))*cos(phi)
y(t) = (major_radius + minor_radius*cos(theta))*sin(phi)
z(t) = minor_radius*sin(theta)
```

Defaults are frequencies `0.25` and `0.25*sqrt(2)`, major radius `2`, and minor
radius `0.75`. The intended incommensurate frequencies yield quasiperiodic
motion; finite numerical trajectories do not establish non-recurrence forever.
The model is not chaotic. Parameters require `major_radius > minor_radius > 0`.

`Sequence.states` stores the canonical 3D embedding. Explicit `initial_state`
instead contains the **two initial phases** `[B,2]` in radians, wrapped modulo
`2*pi`. Without it, phases are sampled uniformly in `[0,2*pi)` using the backend
seed/key. `burn_in` is ignored. Default center is `(0,0,0)` and fixed scale is
`(2.75,2.75,0.75)`; changing radii does not automatically change these scales.

```python
Dynamics(system="torus", layout="rgb",
         parameters={"frequency1": 0.25, "frequency2": 0.3535533905932738})
```

## Lorenz

```text
dx/dt = sigma*(y-x)
dy/dt = x*(rho-z)-y
dz/dt = x*y-beta*z
```

Defaults are `sigma=10`, `rho=28`, `beta=8/3`. For example:

```python
Dynamics(system="lorenz", layout="thirds", parameters={"rho": 28.0})
```

The familiar parameter choice produces well-known chaotic behavior, but a
short generated sequence, arbitrary override, or coupled variant is not by
itself a chaos guarantee.

## Rössler representation and presets

This package implements the representation used in Malykh et al.,
[*Homoclinic chaos in the Rössler model* (2020), equation 1 and figure 1](https://arxiv.org/html/2008.12865v1):

```text
dx/dt = -y-z
dy/dt = x+a*y
dz/dt = b*x+z*(x-c)
```

The third equation contains **`b*x`**. It is not the other common form with an
additive constant `b`; their parameter values cannot be interchanged.

| Preset | a | b | c | Reference regime |
|---|---:|---:|---:|---|
| `periodic` (default) | 0.08 | 0.3 | 4.9 | Period-1 orbit |
| `period2` | 0.25 | 0.3 | 4.9 | Period-2 orbit |
| `period4` | 0.275 | 0.3 | 4.9 | Period-4 orbit |
| `chaotic` | 0.30 | 0.3 | 4.9 | Period-doubling chaotic regime |

```python
Dynamics(system="rossler", preset="period2", layout="rgb")
Dynamics(system="rossler", parameters={"a": 0.25, "b": 0.3, "c": 4.9}, layout="thirds")
```

Explicit `parameters` override a preset. Construct a fresh `Dynamics` to change
presets; if using `dataclasses.replace`, clear resolved parameters too:
`replace(config, preset="chaotic", parameters={})`.

An independent high-accuracy check started at `(1,1,1)`, integrated to time 4000,
discarded the first 2000 units, and found these repeating z-maxima:

| a | Retained z-maxima pattern | Maximum matching-lag discrepancy |
|---:|---|---:|
| 0.08 | `0.419660` | `1.3e-10` at lag 1 |
| 0.25 | `1.649564, 5.208531` | `2.3e-10` at lag 2 |
| 0.275 | `1.819496, 6.895726, 0.888768, 5.517816` | `5.2e-10` at lag 4 |
| 0.30 | Variable maxima; no repeat at tested lags 1/2/4/8/16 | Relative RMS differences `0.46–0.62` |

The last row is finite numerical evidence consistent with the reference regime,
not a proof of chaos. Transients and the initial state matter. The check uses
SciPy DOP853 with `rtol=1e-10`, `atol=1e-12`, and maximum step 0.2; it is separate
from the library's float32 RK4 generator. [Recorded results](rossler_regimes.json)
and [optional reproduction script](../scripts/check_rossler.py) are included.

## Layouts and return shapes

| Layout | Observation | Requirements |
|---|---|---|
| `global` | First gain multiplies every pixel | Any single system |
| `halves` | First two gains multiply top/bottom halves | At least two observation coordinates |
| `thirds` | Three gains multiply top/middle/bottom thirds | Three observation coordinates |
| `rgb` | Three gains multiply copies of the template in R/G/B | Three observation coordinates |
| `patches` | One gain per spatial leaf oscillator | Coupled systems |

Band index is `min(row*number_of_bands//H, number_of_bands-1)`. At height 28,
halves use rows `0:14,14:28`; thirds use `0:10,10:19,19:28`. Layout changes do not
change the underlying trajectory. A blank band carries no information about its
gain; the general generator does not exclude such templates or promise state
identifiability from images alone.

All backends return `Sequence(frames, labels, times, states, gains, observations)`:

- Frames: `[B,T,C,H,W]`, with `C=3` for RGB and `1` otherwise.
- Labels: `[B]`, static categorical integers; expand across time if a loss needs it.
- Times: `[T]`, beginning at zero after any ODE burn-in.
- Single-system states: `[B,T,D]`; `D=2` for planar ODEs,
  `D=3` for Lorenz/Rössler/torus, and `D=1…3` for sinusoids.
- Single-system observations/gains: `[B,T,K]`, where `K=D` normally and
  `K=3` for an explicitly embedded 2D system.
- Coupled states: `[B,T,N,3]`; gains/observations: `[B,T,N]`, including hidden hierarchy nodes.

The PyTorch dataset yields a dictionary with `frames`, `label`, `times`,
`states`, `gains`, and `observations`. DataLoader collates per-item time vectors to `[B,T]`.
NumPy/Torch use `seed`; JAX takes an explicit `key` and supports `jax.jit`.
The native framework implementations retain their own tensor operations.

## Parameters by class

Shared parameters apply to all labels by default. Seeded ODE trajectories can
still differ between examples because their initial states differ. An explicit
mapping changes selected classes, without changing their labels:

```python
Dynamics(system="sinusoid", frequencies=(0.5, 0.75, 1.0), layout="thirds",
         class_parameters={3: {"frequencies": (0.7, 0.9, 1.1), "phases": (0.0, 0.4, 0.8)},
                           7: {"amplitudes": 0.5}})
Dynamics(system="lorenz", layout="rgb", parameters={"rho": 28.0},
         class_parameters={3: {"rho": 32.0}, 7: {"rho": 35.0}})
```

Unlisted classes inherit defaults. Class overrides cannot change the coordinate
count or layout. Top-level `parameters` contains ODE parameters; sinusoidal
settings use the dedicated `frequencies`, `amplitudes`, and `phases` fields.

## Coupled Lorenz systems

```python
Dynamics(system="local", grid=(4, 4), parameters={"coupling": 1.0})
Dynamics(system="hierarchical", grid=(4, 4), parameters={"coupling": 1.0})
```

Both use fixed `patches` layouts; the default `global` is converted to `patches`.
Each oscillator follows Lorenz equations, with an additional x-only term
`coupling*(mean_neighbor_x-x)`. An isolated oscillator has zero coupling term.
Neighbor weights are row-normalized; coupling zero removes interactions.

`local` uses four-neighbor grid connections without wraparound. It has
`N=grid_rows*grid_cols` nodes. `hierarchical` uses a root, coarse cells covering
2×2 leaf blocks, and leaves; parent/child edges are bidirectional. Nodes are
ordered root, row-major coarse cells, row-major leaves. With a 4×4 grid there are
21 nodes: 1 root, 4 coarse cells, and 16 visible leaves. Only leaf x gains drive
image patches, but all nodes' states/gains are returned. A scalar `center`/`scale`
or its first coordinate controls this x readout. Coupling need not preserve chaos.

## Numerical and seed semantics

Defaults are 64 frames, `dt=0.04`, `substeps=4`, and `burn_in=100`. ODE integration
uses float32 fixed-step RK4, step `h=dt/substeps`, and requires `h<=0.01`.
`burn_in` counts **RK4 steps**, so the default discards only one simulation-time
unit. It does not ensure convergence to an attractor. Frame zero records the
post-burn state; each subsequent frame follows `substeps` RK4 updates.

Rössler initial states are sampled independently in `[0.9,1.1]^3`; Lorenz and
coupled states use `[-10,10]×[-10,10]×[10,30]`. Van der Pol draws are within
0.1 of `(1,0)` per coordinate; FitzHugh–Nagumo draws are within 0.1 of `(-1,0)`.
Explicit `initial_state` is `[B,D]` for a single ODE or `[B,N,3]` for a coupled
system, **before** burn-in. Torus instead takes phase pairs `[B,2]`.
Initial states are rejected for sinusoidal systems. Sinusoids use exact configured
frequencies/phases and do not randomize phases with a seed. Both analytic
sinusoids and torus ignore ODE burn-in.

Repeat a backend's seed/key, configuration, and inputs to reproduce its draw.
Random-number streams differ across NumPy, Torch, and JAX. Explicit initial
states support short-trajectory comparisons, but floating-point/backend changes
can amplify over long chaotic trajectories; bitwise agreement is not promised.
No clipping or renormalization is applied to physical ODE states. Invalid or
divergent integration is rejected in eager paths; under JAX tracing, invalid
values yield NaN frames/states/gains. Small steps and bounded gains are not a
universal stability guarantee for arbitrary parameters.

## Gallery reproduction

```sh
pip install '.[viz]'
python scripts/make_gifs.py --root data --download
python scripts/make_extended_gifs.py --root data
python scripts/make_embedding_gifs.py --root data
# Optional independent regime check; SciPy is not a core dependency:
pip install scipy
python scripts/check_rossler.py --output docs/rossler_regimes.json
```

The gallery uses real MNIST test template 61 (digit 8), seed 7, and recorded
explicit single-ODE initial states. It asserts exact agreement of returned states and
gains between thirds and RGB. Every moving dot/trail uses the same frame index
as the displayed image. The background curve is the full displayed trajectory;
plot limits, observation scales, and color palette stay fixed within a GIF.

Rössler examples use `(1,1,1)`, burn-in 1000 time units (`100000` RK4 steps),
180 frames with `dt=0.16`, and `substeps=16`. Lorenz uses `(1,1,20)`, burn-in 10
units, 200 frames with `dt=0.04`, and `substeps=4`. Sinusoids use 200 frames with
`dt=0.04`; the three-signal example has frequencies `(0.25,0.375,0.5)` and phases
`(0,pi/2,pi/4)`.

The optional coupled examples use a 4×4 grid, coupling 1, seed 7, burn-in 10
time units, and 200 frames with `dt=0.04`. Each image displays all 16 visible
patches; the accompanying curve follows only the visible node whose patch has
the most template ink energy. This selection depends on the template, not the
trajectory. Node and patch indices are recorded in the manifest; root/coarse
hierarchy nodes remain available in the returned states.

For readability, Rössler observation centers/scales are fixed **per preset**:

| Preset | Center | Scale |
|---|---|---|
| periodic | `(0,0,0.15)` | `(3.5,3.5,0.3)` |
| period2 | `(0,0,2.5)` | `(6,6,3)` |
| period4 | `(0,0,3.4)` | `(6,6,4)` |
| chaotic | `(0,0,4.5)` | `(6,6,5)` |

These visualization choices differ across presets and from the simple API
default. They do not alter physical dynamics; plot axes display raw states.
There is no framewise autocontrast. All GIFs display at 40 ms/frame: Rössler
therefore advances four simulation-time units per playback second. The other
original examples advance one. Simulation time is not a physical seconds claim. The loop
restarts the example and should not be interpreted as proof of periodicity.

The additional systems use these settings, all with internal ODE step 0.01:

| Example | Initial state | Burn time | Frames × dt | Observation scale |
|---|---|---:|---|---|
| Van der Pol, mu=0.2 | `(2,0)` | 100 | `240 × 0.12` | `(2,2)` |
| Van der Pol, mu=3 | `(2,0)` | 100 | `240 × 0.12` | `(2,5)` |
| FitzHugh–Nagumo, current=0.5 | `(-1,1)` | 200 | `240 × 0.4` | `(2,1)` |
| Analytic torus | phases `(0,0)` | ignored | `240 × 0.04` | `(2.75,2.75,0.75)` |

Van der Pol plays at three simulation units per playback second;
FitzHugh–Nagumo at ten; the torus example at one. The faster playback
allows slow oscillations and spikes to be seen in a short animation. Time,
pixel modulation, and moving state markers remain synchronized.

The class-rotation gallery uses the first test examples of digits 0, 3, and 8.
All three receive exactly the same initial state `(1,1,20)`, Lorenz parameters,
and 10-unit burn-in. Canonical states are asserted identical across classes;
thirds and RGB layouts have exactly identical states, observations, and gains.
The left reference shows raw canonical state. Right panels show
`R_class @ ((state-(0,0,25))/15)`, with shared axis limits and equal aspect.
Rotation seed 2026 and all resolved matrices are recorded. These coordinates
are prescribed observations, not learned latents or different physical systems.

The embedding gallery uses the same three digit classes and rotation seed.
Four examples show both thirds and RGB in every class row: cosine/sine,
smooth/relaxation van der Pol, and FitzHugh–Nagumo. Their ODE
initial states and burn-in settings match the corresponding unembedded gallery
examples above. The sine pair uses phases `(pi/2,0)`, giving the canonical motion
`(cos(pi*t), sin(pi*t))`. Plane outlines and normals are fixed by the recorded
SO(3) matrices from the `uniform` plane-normal design. Every run asserts identical canonical states across classes,
identical states/observations/gains across layouts, and small plane residuals.

[Gallery manifest](gallery/manifest.json) records complete configurations,
initial states, seeds, state/observation hashes, intensity ranges, and media
checksums. Every entry has its actual rendering source hash and API version;
the ten original 0.2 GIFs retain their original bytes and an exact source snapshot.
The current renderers produce four additional system animations, two Lorenz
rotation comparisons, and four 2D embedding comparisons. Rotation examples
use `uniform`; non-rotated dynamics retain their original settings.
[Original poster sheet](gallery/preview.png) and [extended poster sheet](gallery/extended_preview.png)
provide static overviews; rotation comparisons have separate PNG posters.

Version 0.2 intentionally replaces the old `kind`/`readout` interface. It also
uses coordinate vectors plus explicit class mappings instead of ten-entry class
tuples, and returns `states` and `gains` alongside frames, labels, and times.
Version 0.3 appends `observations` as the sixth field; use named attributes to
avoid depending on the tuple length.
Version 0.4 adds `embed_3d` and `observation_dimensions`; canonical state shapes
and all non-embedded generation behavior are preserved.
Version 0.5 adds geometry-aware `uniform` class rotations, with separate
designs for 2D angles, embedded plane normals, and full 3D orientations.
