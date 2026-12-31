"""Load verified empirical inputs, retaining contemporaneous basket paths."""

import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHAIN = ROOT / "data/spx_2013_06_24_chain.csv"
HISTORY = ROOT / "data/industry.csv"


def load():
    manifest = (ROOT / "data/MANIFEST.md").read_text()
    inputs = {}
    for path in (CHAIN, HISTORY):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open() as f:
            cols = len(f.readline().strip().split(","))
            rows = sum(1 for _ in f)
        assert f"| {rows} | {cols} | {digest} |" in manifest
        inputs[path.name] = {"rows": rows, "columns": cols, "sha256": digest}
    raw = np.loadtxt(HISTORY, delimiter=",", skiprows=1)
    assert np.all(np.diff(raw[:, 0]) > 0)
    returns = np.ascontiguousarray(raw[:, 1:])
    assert np.isfinite(returns).all() and np.all(returns > -1)
    levels = np.ones((returns.shape[1], len(returns) + 1))
    np.cumprod(1 + returns.T, axis=1, out=levels[:, 1:])
    return (
        inputs,
        -np.log1p(returns.ravel()),
        levels,
        raw[:-251, 0].astype(int) // 10000,
    )
