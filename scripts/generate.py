"""Generate a small reproducible NPZ batch; downloading requires --download."""

import argparse
import json
from pathlib import Path

import numpy as np

from dynamical_mnist import Dynamics, generate, load_mnist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="~/.cache/dynamical-mnist")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--system", choices=["sinusoid", "rossler", "lorenz", "vanderpol",
                                            "fitzhugh_nagumo", "torus", "local", "hierarchical"], default="lorenz")
    parser.add_argument("--layout", choices=["global", "halves", "thirds", "rgb", "patches"], default="global")
    parser.add_argument("--frequencies", type=float, nargs="+", default=None,
                        help="Sinusoid frequencies; default .5,.75,1 or .5,.75 with --embed-3d")
    parser.add_argument("--embed-3d", action="store_true", help="Embed a canonical 2D system in 3D observation space")
    parser.add_argument("--preset", choices=["periodic", "period2", "period4", "chaotic"])
    parser.add_argument("--config", type=Path,
                        help="Dynamics JSON (e.g. config.to_dict()); replaces all dynamics flags")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("sequences.npz"))
    args = parser.parse_args()
    if not 1 <= args.samples <= 10_000:
        parser.error("--samples must be between 1 and 10000 for the test split")
    images, labels = load_mnist(args.root, train=False, download=args.download)
    if args.config is not None:
        settings = json.loads(args.config.read_text())
        if not isinstance(settings, dict):
            parser.error("--config must contain a JSON object of Dynamics settings")
        config = Dynamics(**settings)
    else:
        frequencies = args.frequencies if args.frequencies is not None else ([.5, .75] if args.embed_3d else [.5, .75, 1.])
        config = Dynamics(system=args.system, frames=args.frames, layout=args.layout,
                          frequencies=tuple(frequencies), preset=args.preset, embed_3d=args.embed_3d)
    batch = generate(images[:args.samples], labels[:args.samples], config, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        frames=batch.frames,
        labels=batch.labels,
        times=batch.times,
        states=batch.states,
        observations=batch.observations,
        gains=batch.gains,
        templates=images[:args.samples],
        seed=np.int64(args.seed),
        config=json.dumps(config.to_dict(), sort_keys=True),
    )
    print(f"Saved {args.output}: frames={batch.frames.shape}, states={batch.states.shape}, labels={batch.labels.shape}")


if __name__ == "__main__":
    main()
