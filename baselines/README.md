# JAX CNN + latent dynamics baselines

All models use the same framewise CNN encoder and CNN decoder architecture.
Only the causal latent dynamics architecture differs. Each model starts from
scratch and **jointly updates its encoder, dynamics, and decoder** on every
training step. Initial CNN weights are identical across families; learned weights
are separate. Only the selected official MNIST training images enter optimization.

Training horizons are sampled uniformly from **all integers 25 through 100**.
Evaluation generates **250 future frames** after 25 observed frames. Errors at
150, 200, and 250 frames therefore test rollout-length extrapolation.

**RGB is the main observation layout** for multidimensional single systems.
Each coordinate modulates the entire digit in a separate color channel. Planar
systems use the existing 3D embedding plus one fixed, shared proper rotation
whose plane normal is `(1,1,1)/sqrt(3)`. Thus all color channels vary while the
canonical dynamics remain two-dimensional; there is no extra independent state
or constant template channel. The 1D sinusoid uses global intensity; the other
four displayed systems use RGB.
Resolved matrices and every observation setting are saved in the result JSON.

```text
observed frames → CNN encoder → observed representations
                                      ↓
                              MLP / Transformer / Mamba
                                      ↓ ↑ feedback
                              predicted representation → CNN decoder → predicted frame
```

The encoder applies 3×3 stride-2 convolutions with 8 and 16 channels, followed by
a 7×7×16 → 32 linear projection. The decoder projects 32 → 7×7×16, then uses two
nearest-neighbor ×2 upsampling stages with 3×3 convolutions (16, then 8 channels),
and a final 3×3 RGB convolution with sigmoid output. Grayscale tasks repeat their
single channel three times; averaging MSE over channels preserves their original
metric scale. All frames remain at 28×28 resolution.

| Dynamics module | Configuration |
|---|---|
| MLP | Last four representations concatenated; width 32; two residual blocks, expansion 2 |
| Transformer | Width 32; two causal attention blocks; four heads; feedforward expansion 2; sinusoidal positions |
| Mamba | Width 32; two Mamba-1 style blocks; expansion 2; state size 8; causal convolution width 4; input-dependent Δ, B, C |

The Mamba implementation is a portable JAX reference following the selective SSM
in [Gu & Dao (2023)](https://arxiv.org/abs/2312.00752), using an associative scan.
It uses LayerNorm in the common block framework and has no fused GPU kernels.
Tests compare its parallel recurrence against the serial recurrence. Transformer
attention follows [Vaswani et al. (2017)](https://arxiv.org/abs/1706.03762).
All three output a residual update to the last representation. Parameters are
matched in width/depth, not exact count. This is deterministic conditional future
frame generation, with no sampling or stochastic latent posterior.
