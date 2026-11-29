"""JIT-compiled native JAX generation with an explicit PRNG key."""

import argparse

import jax

from dynamical_mnist import Dynamics, load_mnist
from dynamical_mnist.jax import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="~/.cache/dynamical-mnist")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--platform", default=None, help="Optional installed JAX platform, e.g. cpu")
    args = parser.parse_args()
    images, labels = load_mnist(args.root, train=False, download=args.download)
    config = Dynamics(system="sinusoid", frequencies=(.5, .5), phases=(1.5707963267948966, 0.),
                      embed_3d=True, layout="rgb", frames=32,
                      class_rotations="uniform", rotation_seed=2026)
    device = jax.devices(args.platform)[0]
    make_batch = jax.jit(lambda x, y, key: generate(x, y, config, key=key))
    key, batch_key = jax.random.split(jax.random.key(7))
    batch = make_batch(jax.device_put(images[:8], device), jax.device_put(labels[:8], device),
                       jax.device_put(batch_key, device))
    batch.frames.block_until_ready()
    print("frames:", batch.frames.shape, "labels:", batch.labels.shape)
    print("2D canonical states / 3D observations / gains:", batch.states.shape, batch.observations.shape, batch.gains.shape)
    print("installed devices:", jax.devices(), "selected:", device)
    # Split `key` again for a new draw; reuse `batch_key` to reproduce this draw.
    one_hot = jax.nn.one_hot(batch.labels, 10)  # [batch, classes], static in time
    print("one-hot labels:", one_hot.shape)


if __name__ == "__main__":
    main()
