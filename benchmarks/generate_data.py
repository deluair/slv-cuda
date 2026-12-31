#!/usr/bin/env python3
"""Deterministic benchmark workload generator for slv-cuda."""

import json
from pathlib import Path

WORKLOAD = {
    "pde": {
        "spot": 100.0,
        "strike": 100.0,
        "r": 0.035,
        "q": 0.015,
        "v0": 0.04,
        "kappa": 2.0,
        "theta": 0.0484,
        "xi": 0.245,
        "rho": -0.60,
        "expiry": 1.0,
        "nx": 121,
        "nv": 51,
        "nt": 80,
        "rannacher_steps": 2,
    },
    "phoenix": {
        "n_paths": 32768,
        "n_steps": 48,
        "seed": 2026,
        "r": 0.035,
        "aad_smooth_eps": 0.005,
        "obs_times": [0.5, 1.0, 1.5, 2.0],
        "autocall_level": 1.00,
        "coupon_barrier": 0.75,
        "coupon_rate": 0.03,
        "memory_coupon": True,
        "knock_in_barrier": 0.65,
        "put_strike_level": 1.00,
        "notional": 100.0,
        "assets": [
            {"spot": 100.0, "q": 0.015, "v0": 0.040, "kappa": 2.0, "theta": 0.0484, "xi": 0.245, "rho": -0.60},
            {"spot": 100.0, "q": 0.010, "v0": 0.050, "kappa": 1.8, "theta": 0.0550, "xi": 0.224, "rho": -0.50},
            {"spot": 100.0, "q": 0.020, "v0": 0.036, "kappa": 2.2, "theta": 0.0420, "xi": 0.196, "rho": -0.55},
        ],
        "spot_corr": [
            [1.00, 0.65, 0.45],
            [0.65, 1.00, 0.55],
            [0.45, 0.55, 1.00],
        ],
    },
}


def main() -> None:
    out = Path(__file__).resolve().parent / "workload.json"
    out.write_text(json.dumps(WORKLOAD, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
