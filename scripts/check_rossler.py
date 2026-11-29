"""Optional independent Rössler preset check (requires SciPy).

The finite sequence of maxima supports regime descriptions; it is not a proof
of chaos or a guarantee for arbitrary initial conditions. This high-accuracy
solver is deliberately independent of the package's float32 RK4 integrator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_ivp


def audit(a, duration=4000., burn=2000.):
    def rhs(t, state):
        x, y, z = state
        return [-y-z, x+a*y, .3*x+z*(x-4.9)]

    def maximum(t, state):
        return rhs(t, state)[2]

    maximum.direction = -1
    maximum.terminal = False
    solution = solve_ivp(rhs, (0, duration), [1., 1., 1.], method="DOP853",
                         rtol=1e-10, atol=1e-12, max_step=.2, events=maximum,
                         dense_output=True)
    if not solution.success:
        raise RuntimeError(solution.message)
    event_times = solution.t_events[0]
    maxima = solution.y_events[0][:, 2]
    peaks = maxima[event_times >= burn]
    tail = peaks[-100:]
    if len(tail) <= 16:
        raise ValueError("Retain more than 16 maxima; increase duration or reduce burn-in")
    scale = max(float(np.ptp(peaks)), float(np.mean(np.abs(peaks))), 1e-8)
    lags = {
        str(p): {"max_abs": float(np.max(np.abs(tail[p:]-tail[:-p]))),
                 "rms_relative": float(np.sqrt(np.mean((tail[p:]-tail[:-p])**2))/scale)}
        for p in (1, 2, 4, 8, 16)
    }
    sampled = solution.sol(np.arange(burn, duration, .04)).T
    return {"a": a, "b": .3, "c": 4.9, "retained_maxima": len(peaks),
            "last_16_maxima": tail[-16:].tolist(), "last_100_peak_lag_comparison": lags,
            "peak_gap_mean": float(np.diff(event_times[event_times >= burn]).mean()),
            "sampled_state_min": sampled.min(0).tolist(), "sampled_state_max": sampled.max(0).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("docs/rossler_regimes.json"))
    parser.add_argument("--duration", type=float, default=4000.)
    parser.add_argument("--burn-in", type=float, default=2000.)
    args = parser.parse_args()
    if not 0 <= args.burn_in < args.duration:
        parser.error("Require 0 <= burn-in < duration")
    results = {}
    for name, a in (("periodic", .08), ("period2", .25), ("period4", .275), ("chaotic", .30)):
        results[name] = audit(a, args.duration, args.burn_in)
        print(f"{name}: {results[name]['retained_maxima']} retained maxima", flush=True)
    record = {
        "generator": "scripts/check_rossler.py",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reference": "https://arxiv.org/html/2008.12865v1",
        "equations": ["dx=-y-z", "dy=x+a*y", "dz=b*x+z*(x-c)"],
        "initial_state": [1., 1., 1.], "solver": "SciPy DOP853",
        "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "rtol": 1e-10, "atol": 1e-12, "max_step": .2,
        "total_time": args.duration, "discarded_time": args.burn_in,
        "range_sampling_dt": .04,
        "interpretation": "Finite numerical recurrence evidence, not a chaos proof or universal regime guarantee.",
        "presets": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
