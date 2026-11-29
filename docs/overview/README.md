# Reproduce the README figures

From the repository root, with MNIST already cached:

```sh
pip install '.[viz]'
python scripts/make_readme_figures.py --root data
```

The four GIFs use 120 frames at 40 ms per frame. Moving markers and MNIST
intensities come from the same generated sequence samples; no framewise contrast
normalization is applied. GIF replay does not imply an exactly periodic system.

- **Dynamics grid:** twelve single-system examples. Each tile has its own time
  scale; full trajectory outlines and sampled animation indices are recorded.
  Advanced coupled systems remain in the [detailed documentation](../dynamics.md).
- **Modulation grid:** one fixed digit, global/halves/thirds/RGB sinusoidal
  signals, and locally coupled Lorenz patches. The local tile is a separate
  system, not another readout of the sinusoidal trajectory.
- **Lorenz comparison:** classes 0, 3, and 8 share an initial state and dynamics;
  only their templates and fixed rotations differ. Thirds and RGB have identical
  states and gains. Every second sample of the 240-frame sequence is displayed.
- **Class separation:** all ten plane orientations and full 3D orientations,
  using the same camera for every class. Both rows animate generated coordinates
  with a moving marker and recent trail, sampling every second frame. Each row
  uses a single shared radial scale for display. Explicit row/column baselines
  align labels, and the renderer rejects overlapping or out-of-canvas text.
  The two angular metrics differ;
  neither guarantees distinct distributions for symmetric attractors.

[manifest.json](manifest.json) records configurations, seeds, MNIST indices,
initial states, generating-array hashes, sampled grid indices, and asset hashes.
These figures are computed from the dataset; no learned latent states are shown.
