#!/usr/bin/env python3
"""Nine in-process samples per engine. Validate every scenario before saving."""

import argparse
import ctypes as ct
import json
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

for var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[var] = "1"

import numpy as np
import scipy
from generate_data import CHAIN, HISTORY, ROOT, load
from python_ref import check_chain, check_uncertainty, dupire, phoenix

BENCH = ROOT / "benchmarks"
SLV = ROOT / "target/release/slv"
NAMES = ("dupire", "phoenix")
LIMIT = 1e-10


def run(*args):
    return subprocess.check_output(args, text=True, cwd=ROOT).strip()


def measure(fn, args):
    for _ in range(64):
        fn(*args)
    ms = []
    for _ in range(9):
        start = time.perf_counter_ns()
        status = fn(*args)
        ms.append((time.perf_counter_ns() - start) / 1e6)
        assert not status
    return ms


def summarize(samples, values, baseline):
    assert len(samples) == 9 and min(samples) > 0 and np.isfinite(samples).all()
    assert values.shape == baseline.shape and np.isfinite(values).all()
    checksum = float(np.mean(values))
    diff = float(np.max(np.abs(values - baseline)))
    error = abs(checksum - float(np.mean(baseline)))
    assert max(diff, error) <= LIMIT, (diff, error)
    return {
        "samples_ms": samples,
        "median_ms": statistics.median(samples),
        "mean_checksum": checksum,
        "max_abs_diff": diff,
        "checksum_abs_diff": error,
    }


def live(tmp):
    inputs, k, levels, years = load()
    os.environ["RUSTFLAGS"] = "-C target-cpu=native"
    run("cargo", "build", "--release", "--locked")
    flags = [
        "-O3",
        "-mcpu=native"
        if platform.machine() in ("arm64", "aarch64")
        else "-march=native",
        "-ffp-contract=off",
        "-pthread",
        "-Wall",
        "-Wextra",
        "-Werror",
    ]
    lib = tmp / "ref.so"
    run("clang", *flags, "-shared", "-fPIC", BENCH / "c_ref.c", "-lm", "-o", lib)
    c = ct.CDLL(str(lib))
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    c.measure.argtypes = [
        ct.c_int,
        ct.c_size_t,
        ct.c_size_t,
        ct.c_size_t,
        ptr,
        ptr,
        ptr,
        ptr,
    ]
    receipt = json.loads(
        run(
            SLV,
            "--mode",
            "replay",
            "--input",
            CHAIN,
            "--history",
            HISTORY,
            "--dump",
            tmp / "rust",
        )
    )
    market = receipt["market"]
    independent = check_chain(CHAIN, market)
    params = [market[key] for key in ("theta", "slope", "phi", "dphi", "rho")]
    counts = [len(k), levels.shape[0] * (levels.shape[1] - 252)]
    assert counts == [receipt[key] for key in NAMES]
    refs = np.split(np.fromfile(tmp / "rust", dtype="<f8"), [len(k)])
    check_uncertainty(refs[1], years, receipt["cash_inference"])
    kernels = {}
    for i, name in enumerate(NAMES):
        base = refs[i]
        assert base.size == counts[i]
        engines = {"rust": summarize(receipt["times_ms"][i], base, base)}
        out = np.empty_like(base)
        ms = np.zeros(9)
        status = c.measure(
            i,
            *levels.shape,
            receipt["block"],
            k if i == 0 else levels,
            np.array(params),
            out,
            ms,
        )
        assert status == 0
        engines["clang"] = summarize(ms.tolist(), out, base)
        out.fill(np.nan)
        times = (
            measure(dupire, (k, out, *params))
            if i == 0
            else measure(phoenix, (levels, out))
        )
        engines["numpy"] = summarize(times, out, base)
        kernels[name] = {"rows": len(base), "engines": engines}
    rversion = None
    if shutil.which("Rscript"):
        rversion = run("Rscript", "--version")
        times = list(
            map(
                float,
                run(
                    "Rscript",
                    "--vanilla",
                    BENCH / "reference.R",
                    HISTORY,
                    tmp / "R",
                    *map(str, params),
                ).split(),
            )
        )
        values = np.split(np.fromfile(tmp / "R", dtype="<f8"), [len(k)])
        for i, name in enumerate(NAMES):
            kernels[name]["engines"]["R"] = summarize(
                times[9 * i : 9 * i + 9], values[i], refs[i]
            )
    for kernel in kernels.values():
        engines = kernel["engines"]
        for result in engines.values():
            result["rust_speedup"] = result["median_ms"] / engines["rust"]["median_ms"]
    parity = json.loads(run(SLV, "--mode", "parity"))
    assert parity["ssvi_arbitrage_free"] and market["arbitrage_free"]
    assert (
        abs(parity["slv_fp_final_mass"] - 1) < 1e-4
        and parity["slv_dupire_reprice_max_diff"] <= 0.05
    )
    assert parity["cos_fft_max_diff"] <= 1e-6
    slv = json.loads(run(SLV, "--mode", "slv-calibrate", "--input", CHAIN))
    assert (
        slv["expiry"] == market["expiry"]
        and abs(slv["strike"] - market["forward"]) < LIMIT
    )
    assert (
        max(
            abs(slv[k] - slv["ssvi_call"])
            for k in ("fp_cs", "fp_mcs", "fp_hv", "particle_hv")
        )
        < 0.5
    )
    assert slv["peak_mass_correction"] < 0.03
    darwin = platform.system() == "Darwin"
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "inputs": inputs,
        "host": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "cpu": run("sysctl", "-n", "machdep.cpu.brand_string")
            if darwin
            else platform.processor(),
            "logical_cpus": os.cpu_count(),
            "ram_bytes": int(run("sysctl", "-n", "hw.memsize"))
            if darwin
            else os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
        },
        "versions": {
            "rust": run("rustc", "-V"),
            "clang": run("clang", "--version").splitlines()[0],
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "Rscript": rversion,
        },
        "method": {
            "clang_flags": flags,
            "rust": "RUSTFLAGS='-C target-cpu=native' cargo build --release --locked",
            "native_threads": receipt["workers"],
            "array_threads": 1,
            "warmups": 64,
            "runs": 9,
            "absolute_tolerance": LIMIT,
            "checksum": "arithmetic mean of the full binary64 output vector",
            "speedup": "engine median / Rust median",
        },
        "market": market,
        "cash_inference": receipt["cash_inference"],
        "scipy": independent,
        "slv": slv,
        "model_checks": parity,
        "kernels": kernels,
    }


def tables(r):
    m = r["market"]
    p = r["slv"]
    ks = r["kernels"]
    inf = r["cash_inference"]
    lines = [
        "| SPX chain or model output | Value |",
        "|---|---:|",
        f"| Quotes used / total | {m['used']} / {m['rows']} |",
        f"| Zero-bid exclusions | {m['zero_bid']} |",
        f"| Parity forward (index points) | {m['forward']:.6f} |",
        f"| ATM implied volatility | {m['atm_iv']:.6%} |",
        f"| ATM Dupire volatility | {m['atm_local_vol']:.6%} |",
        f"| IV RMSE (percentage points) | {100 * m['iv_rmse']:.6f} |",
        f"| Maximum absolute IV error (percentage points) | {100 * m['max_iv_error']:.6f} |",
        f"| ATM forward call from SSVI (index points) | {p['ssvi_call']:.6f} |",
        f"| Forward calibration, CS / MCS / HV (index points) | {p['fp_cs']:.6f} / {p['fp_mcs']:.6f} / {p['fp_hv']:.6f} |",
        f"| Particle calibration, HV (index points) | {p['particle_hv']:.6f} |",
        f"| Peak absolute mass correction per substep | {p['peak_mass_correction']:.6%} |",
        f"| Cumulative negative mass clipped | {p['clipped_mass']:.8f} |",
        "",
        "| Historical Phoenix cash per unit | Value |",
        "|---|---:|",
        f"| Start dates / start years | {inf['starts']:,} / {inf['start_years']} |",
        f"| Mean including principal | {inf['mean']:.8f} |",
        f"| Bartlett HAC standard error | {inf['hac']:.8f} |",
        f"| Circular block bootstrap standard error | {inf['circular_block_bootstrap']:.8f} |",
        "",
        "## Same-host results",
        "",
        f"{r['host']['cpu']}, {r['host']['arch']}. {r['method']['native_threads']} threads each for Rust and Clang, one for vectorized NumPy. 64 warm-ups and nine timed runs. Speedup divides each median by the Rust median. Errors are relative to Rust in absolute units.",
        "",
        "| Kernel | Rows | Engine | Median ms | Speedup | Mean checksum | Mean error | Max row error |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for name, k in ks.items():
        for eng, x in k["engines"].items():
            assert (
                x["median_ms"] == statistics.median(x["samples_ms"])
                and len(x["samples_ms"]) == 9
            )
            assert (
                x["rust_speedup"] == x["median_ms"] / k["engines"]["rust"]["median_ms"]
            )
            assert max(x["max_abs_diff"], x["checksum_abs_diff"]) <= LIMIT
            lines.append(
                f"| {name.title()} | {k['rows']:,} | {eng} | {x['median_ms']:.6f} | {x['rust_speedup']:.3f}x | {x['mean_checksum']:.16g} | {x['checksum_abs_diff']:.3e} | {x['max_abs_diff']:.3e} |"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, default=BENCH / "results.json")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        r = live(Path(tmp))
    print(tables(r))
    if args.check:
        saved = json.loads(args.out.read_text())
        assert saved["inputs"] == r["inputs"]
        for section in ("market", "slv", "cash_inference"):
            for key, item in r[section].items():
                np.testing.assert_allclose(
                    saved[section][key], item, rtol=1e-8, atol=1e-10
                )
        assert tables(saved) in (ROOT / "README.md").read_text()
        for key in NAMES:
            assert (
                abs(
                    saved["kernels"][key]["engines"]["rust"]["mean_checksum"]
                    - r["kernels"][key]["engines"]["rust"]["mean_checksum"]
                )
                <= LIMIT
            )
    else:
        args.out.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
