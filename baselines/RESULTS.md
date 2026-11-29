# Baseline results

Jointly trained CNN encoder → latent dynamics → CNN decoder, using MLP,
Transformer, or Mamba dynamics. RGB is the main layout; the 1D sinusoid
uses global intensity.

Seed 0; 256 training and 64 official test MNIST templates;
1,000 joint updates per model/task, batch size 8.
Training horizons are sampled uniformly from every integer 25–100. Evaluation
observes 25 frames, then generates 250 frames autonomously without resets.

Each cell is **MLP / Transformer / Mamba**. Values are **pixel MSE × 1,000**
(lower is better), averaged over predictions 1 through H. The same uninterrupted
rollout supplies all horizons.

## Within the training horizon

| Task | H=1 | H=25 | H=50 | H=100 |
|---|---:|---:|---:|---:|
| Sinusoid 1D intensity | 8.73 / 8.32 / 8.71 | 12.41 / 8.96 / 8.95 | 12.94 / 9.07 / 9.14 | 14.04 / 8.82 / 9.47 |
| Rössler period 1 | 8.23 / 8.19 / 8.25 | 12.58 / 9.71 / 9.83 | 11.35 / 8.29 / 8.37 | 11.18 / 8.25 / 8.40 |
| Van der Pol relaxation | 8.99 / 8.85 / 8.96 | 10.46 / 10.27 / 10.43 | 10.07 / 9.98 / 10.08 | 9.88 / 9.82 / 9.94 |
| Sinusoids 3D | 8.70 / 8.62 / 8.77 | 15.25 / 9.42 / 10.42 | 13.86 / 9.50 / 10.30 | 14.83 / 11.08 / 11.81 |
| Lorenz | 8.38 / 8.56 / 8.61 | 9.90 / 10.05 / 9.99 | 10.06 / 10.17 / 10.17 | 10.59 / 10.81 / 10.79 |

## Extrapolation beyond training

The last column scores only frames 101–250, excluding the first 100.

| Task | H=150 | H=200 | H=250 | Steps 101–250 only |
|---|---:|---:|---:|---:|
| Sinusoid 1D intensity | 16.36 / 11.59 / 10.09 | 18.13 / 14.29 / 10.93 | 19.97 / 16.31 / 12.06 | 23.92 / 21.31 / 13.79 |
| Rössler period 1 | 11.14 / 9.42 / 8.17 | 11.38 / 10.35 / 8.43 | 11.97 / 12.46 / 8.85 | 12.50 / 15.26 / 9.16 |
| Van der Pol relaxation | 9.77 / 9.80 / 9.89 | 10.01 / 10.11 / 10.19 | 10.14 / 10.36 / 10.39 | 10.31 / 10.72 / 10.69 |
| Sinusoids 3D | 15.58 / 13.61 / 14.52 | 16.17 / 14.84 / 16.06 | 16.84 / 16.24 / 16.77 | 18.18 / 19.69 / 20.07 |
| Lorenz | 10.72 / 11.06 / 10.96 | 10.92 / 11.42 / 11.20 | 11.17 / 11.92 / 11.48 | 11.56 / 12.66 / 11.94 |

## Where rollout error grows

These are separate 50-frame windows, not cumulative averages. The 51–100
window is inside the training range; the next three windows are extrapolation.
Each cell remains MLP / Transformer / Mamba, in pixel MSE × 1,000.
Comparing consecutive windows reveals late drift that prefix averages can hide.

| Task | Frames 51–100 | Frames 101–150 | Frames 151–200 | Frames 201–250 |
|---|---:|---:|---:|---:|
| Sinusoid 1D intensity | 15.14 / 8.57 / 9.80 | 21.01 / 17.15 / 11.34 | 23.44 / 22.39 / 13.43 | 27.30 / 24.39 / 16.61 |
| Rössler period 1 | 11.02 / 8.21 / 8.42 | 11.05 / 11.76 / 7.71 | 12.13 / 13.14 / 9.20 | 14.33 / 20.89 / 10.56 |
| Van der Pol relaxation | 9.70 / 9.67 / 9.80 | 9.54 / 9.74 / 9.78 | 10.73 / 11.03 / 11.09 | 10.66 / 11.38 / 11.21 |
| Sinusoids 3D | 15.80 / 12.66 / 13.32 | 17.07 / 18.65 / 19.92 | 17.95 / 18.56 / 20.71 | 19.50 / 21.85 / 19.57 |
| Lorenz | 11.11 / 11.46 / 11.41 | 10.98 / 11.55 / 11.30 | 11.54 / 12.49 / 11.94 | 12.15 / 13.95 / 12.58 |

