# Truth versus autoregressive rollout animations

From the repository root, using the final run and verified local MNIST cache:

```sh
pip install -e '.[viz]'
PYTHONPATH=src python scripts/plot_baseline_rollouts.py runs/rgb-context25-h25-100-eval250 --root data
```

The single [animated figure](rollouts.gif) has five system columns: sinusoid 1D
intensity, Rössler period 1, Van der Pol relaxation, sinusoids 3D, and Lorenz. Its five
rows are Ground-truth RGB, MLP, Transformer, Mamba, and Ground-truth dynamics. The first
held-out template (test-split index 6145, digit 8) is shown in every task, without
selecting it based on forecast quality.

The animation contains 275 synchronized frames across all five systems: 25 observed context frames,
then 250 predicted frames. During the context, all four image rows show the same
observations within each system. During the rollout, models receive no further ground-truth frames.
Steps beyond 100 are labeled as extrapolation. Playback uses 80 ms per frame,
with a 500 ms pause on the last context frame and 800 ms on the final prediction.
All tasks use the same playback rate, although simulation time steps differ.
Looping restarts the saved sequence; it does not imply exact physical periodicity.

The bottom row shows each **ground-truth generator trajectory**, not a learned
model latent trajectory. ODEs use their canonical phase-space coordinates; the
3D sinusoid uses its three signal coordinates, and the 1D sinusoid shows signal versus
time. The faint outline shows the full evaluated window. The marker follows the displayed frame. Only the most recent 25 segments carry
color, fading linearly back to gray as they age. The freshest segment uses the
current image RGB; a returning trajectory paints a new colored pass over the
gray outline. This fading continues across the context/forecast boundary.

Color is the actual RGB at the template's brightest pixel: the generator gains
multiplied by that fixed pixel intensity. For the 1D sinusoid, the grayscale gain
is repeated across RGB. Each segment starts from its endpoint's frame color, then blends toward gray
as it ages.
No framewise contrast normalization is used. A gray outline keeps the white
portion of the sinusoidal trajectory visible against the light background.

The renderer regenerates the exact seeded trajectory, checks it against the saved
truth frames, verifies that the colors equal the image's brightest-pixel RGB,
and rejects overlapping or out-of-canvas figure labels. [manifest.json](manifest.json)
records the source and run hashes, selected template, configurations, trajectory
and prediction hashes, row and column order, playback durations, fade length, and the GIF hash.
[rollouts.png](rollouts.png) is a static preview at forecast step 150, beyond the training horizon.
