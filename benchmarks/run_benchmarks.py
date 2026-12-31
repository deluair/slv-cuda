#!/usr/bin/env python3
"""Benchmark & numerical parity runner for slv-cuda -> benchmarks/results.json."""

import argparse
import importlib.util
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(__file__).resolve().parent


def resolve_numpy_python() -> str:
    if importlib.util.find_spec("numpy") is not None:
        return sys.executable
    res = subprocess.run(
        ["uv", "run", "--with", "numpy", "python3", "-c", "import sys; print(sys.executable)"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip().splitlines()[-1]


def run_timed(cmd: list[str], warmup: int = 1, repeats: int = 5) -> tuple[float, float, str]:
    """Run `cmd` under `/usr/bin/time -l`, returning `(median_ms, peak_rss_mib, last_stdout)`."""
    for _ in range(warmup):
        subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)

    times_ms: list[float] = []
    rss_mibs: list[float] = []
    last_stdout = ""
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = subprocess.run(
            ["/usr/bin/time", "-l", *cmd],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(elapsed_ms)
        last_stdout = res.stdout.strip()
        m = re.search(r"(\d+)\s+maximum resident set size", res.stderr)
        if m:
            rss_mibs.append(int(m.group(1)) / (1024.0 * 1024.0))

    med_ms = statistics.median(times_ms)
    med_rss = statistics.median(rss_mibs) if rss_mibs else 0.0
    return med_ms, med_rss, last_stdout


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run slv-cuda benchmarks and parity checks.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for receipt JSON (defaults to benchmarks/results.json).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run live benchmarks and parity checks without overwriting benchmarks/results.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # 1. Generate deterministic benchmark workload
    subprocess.run([sys.executable, str(BENCH_DIR / "generate_data.py")], cwd=ROOT, check=True)
    wl_path = BENCH_DIR / "workload.json"

    # 2. Build release Rust binary and strict IEEE-754 C reference
    subprocess.run(["cargo", "build", "--release", "--workspace"], cwd=ROOT, check=True)
    rust_bin = ROOT / "target" / "release" / "slv"
    c_bin = BENCH_DIR / "c_ref"
    subprocess.run(
        [
            "clang",
            "-O3",
            "-mcpu=native",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(BENCH_DIR / "c_ref.c"),
            "-lm",
            "-o",
            str(c_bin),
        ],
        cwd=ROOT,
        check=True,
    )

    # 3. Benchmark Multi-Threaded Rust, Single-Threaded C (-O3), and Vectorized NumPy
    #    on identical 2D ADI Craig-Sneyd PDE + 32,768-path x 48-step 3-Asset Phoenix MC + AAD Greeks
    rust_cmd = [
        str(rust_bin),
        "--mode",
        "bench",
        "--paths",
        "32768",
        "--steps",
        "48",
        "--nx",
        "121",
        "--nv",
        "51",
        "--nt",
        "80",
    ]
    c_cmd = [str(c_bin), "32768", "48"]
    py_exe = resolve_numpy_python()
    py_cmd = [py_exe, str(BENCH_DIR / "python_ref.py"), str(wl_path)]

    rust_ms, rust_rss, rust_out = run_timed(rust_cmd, warmup=1, repeats=5)
    c_ms, c_rss, c_out = run_timed(c_cmd, warmup=1, repeats=3)
    py_ms, py_rss, py_out = run_timed(py_cmd, warmup=1, repeats=3)

    # 4. Run analytical closed-form / Heston COS vs FFT / SSVI / SLV parity suite
    parity_proc = subprocess.run(
        [str(rust_bin), "--mode", "parity"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    parity_json = json.loads(parity_proc.stdout.strip())

    rust_json = json.loads(rust_out)
    c_json = json.loads(c_out)
    py_json = json.loads(py_out)

    # 5. Compute parity across Rust vs C IEEE-754 vs NumPy + analytical Heston COS/FFT
    fields = (
        "pde_euro_cs_price",
        "pde_euro_cs_delta",
        "phoenix_price",
        "phoenix_std_error",
        "phoenix_delta0",
        "phoenix_delta1",
        "phoenix_delta2",
        "phoenix_vega0",
        "phoenix_cross_gamma_01",
    )
    diffs: list[tuple[float, float]] = []
    for f in fields:
        rv = float(rust_json[f])
        cv = float(c_json[f])
        pv = float(py_json[f])
        for ref in (cv, pv):
            ad = abs(rv - ref)
            rd = ad / max(abs(ref), 1e-12)
            diffs.append((ad, rd))

    cos_fft_diff = float(parity_json["cos_fft_max_diff"])
    diffs.append((cos_fft_diff, cos_fft_diff / 10.0))

    max_abs_diff = max(d[0] for d in diffs)
    max_rel_diff = max(d[1] for d in diffs)

    results = {
        "repo": "slv-cuda",
        "crate": "slv",
        "domain": "finance",
        "measured_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_host": "m5",
        "threads_rust": int(rust_json["threads"]),
        "engines": {
            "rust_m5": {
                "median_ms": round(rust_ms, 4),
                "scale_ms_median": round(rust_ms, 4),
                "peak_rss_mib": round(rust_rss, 3),
            },
            "c_m5": {
                "median_ms": round(c_ms, 4),
                "scale_ms_median": round(c_ms, 4),
                "peak_rss_mib": round(c_rss, 3),
            },
            "python_m5": {
                "median_ms": round(py_ms, 4),
                "scale_ms_median": round(py_ms, 4),
                "peak_rss_mib": round(py_rss, 3),
            },
        },
        "speedups": {
            "rust_vs_python": round(py_ms / rust_ms, 3),
            "rust_vs_c": round(c_ms / rust_ms, 3),
        },
        "parity": {
            "max_abs_diff": float(f"{max_abs_diff:.3e}"),
            "max_rel_diff": float(f"{max_rel_diff:.3e}"),
            "cos_fft_max_diff": cos_fft_diff,
            "cos_pde_cs_max_diff": float(parity_json["cos_pde_cs_max_diff"]),
            "cos_pde_hv_max_diff": float(parity_json["cos_pde_hv_max_diff"]),
            "bs_pde_diff": float(parity_json["bs_pde_diff"]),
            "barrier_pde_diff": float(parity_json["barrier_pde_diff"]),
            "double_barrier_pde_diff": float(parity_json["double_barrier_pde_diff"]),
            "ssvi_arbitrage_free": bool(parity_json["ssvi_arbitrage_free"]),
            "slv_fp_final_mass": float(parity_json["slv_fp_final_mass"]),
            "slv_dupire_reprice_max_diff": float(parity_json["slv_dupire_reprice_max_diff"]),
        },
    }

    if args.check:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_out = Path(tmpdir) / "results.json"
            tmp_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            assert tmp_out.exists()
        committed = BENCH_DIR / "results.json"
        if not committed.exists():
            raise SystemExit("ERROR: benchmarks/results.json missing during --check")
        committed_data = json.loads(committed.read_text(encoding="utf-8"))
        for eng in ("rust_m5", "c_m5", "python_m5"):
            if committed_data["engines"][eng]["median_ms"] <= 0.0:
                raise SystemExit(f"ERROR: invalid committed timing for {eng}")
        if committed_data["parity"]["max_abs_diff"] > 1e-6:
            raise SystemExit("ERROR: committed parity max_abs_diff exceeds 1e-6")
        if max_abs_diff > 1e-6:
            raise SystemExit(f"ERROR: live parity max_abs_diff {max_abs_diff} exceeds 1e-6")
    else:
        out_path = args.out if args.out is not None else (BENCH_DIR / "results.json")
        out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
