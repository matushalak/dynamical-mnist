"""A deterministic Dataset + DataLoader batch, ready for a sequence model."""

import argparse

import torch
from torch.utils.data import DataLoader

from dynamical_mnist import Dynamics, load_mnist
from dynamical_mnist.torch import DynamicalMNIST, generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="~/.cache/dynamical-mnist")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", default="cpu", help="Explicit Torch device, e.g. cpu, cuda, or mps")
    args = parser.parse_args()
    images, labels = load_mnist(args.root, train=False, download=args.download)
    config = Dynamics(system="sinusoid", frequencies=(.5, .5), phases=(1.5707963267948966, 0.),
                      embed_3d=True, layout="rgb", frames=32,
                      class_rotations="uniform", rotation_seed=2026)
    dataset = DynamicalMNIST(images[:32], labels[:32], config, seed=7)
    loader = DataLoader(
        dataset, batch_size=8, shuffle=True,
        generator=torch.Generator().manual_seed(7), num_workers=0,
    )
    batch = next(iter(loader))
    device = torch.device(args.device)
    frames = batch["frames"].to(device)       # [batch, time, channel, height, width]
    targets = batch["label"].to(device)       # [batch], constant across time
    per_frame_targets = targets[:, None].expand(-1, frames.shape[1])
    context, future = frames[:, :-1], frames[:, 1:]
    print("frames:", tuple(frames.shape), "labels:", tuple(per_frame_targets.shape))
    print("next-frame context/targets:", tuple(context.shape), tuple(future.shape))
    print("2D canonical states / 3D observations / gains:", tuple(batch["states"].shape),
          tuple(batch["observations"].shape), tuple(batch["gains"].shape))
    # Direct generation runs tensor operations on the supplied tensor device.
    direct = generate(torch.as_tensor(images[:8], device=device),
                      torch.as_tensor(labels[:8], device=device), config, seed=7)
    print("direct native generation:", tuple(direct.frames.shape), direct.frames.device)


if __name__ == "__main__":
    main()
