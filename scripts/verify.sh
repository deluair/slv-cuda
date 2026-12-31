#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[1/6] Checking zero hosted CI workflows..."
if [ -d ".github/workflows" ] && [ -n "$(ls -A .github/workflows 2>/dev/null || true)" ]; then
  echo "ERROR: .github/workflows must not exist in local-CI repo" >&2
  exit 1
fi
if [ -x "${HOME}/dotfiles/bin/gh-actions-cost-guard" ]; then
  "${HOME}/dotfiles/bin/gh-actions-cost-guard" .
fi

echo "[2/6] Running zero-leakage and library purity checks..."
python3 - <<'PY'
import pathlib
import re
import sys

root = pathlib.Path(".").resolve()
forbidden = [
    "/" + "Us" + "ers/",
    "/" + "Vol" + "umes/",
    "dul" + "alm4",
    "dul" + "alm5",
    "mac" + "mini",
    "agent" + "box",
    "rat" + "na",
    "mddeluair" + "hossen",
]
email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
skip_dirs = {".git", "target", "__pycache__", ".venv", ".ruff_cache"}

for path in root.rglob("*"):
    if any(part in skip_dirs for part in path.parts):
        continue
    if not path.is_file():
        continue
    if path.name in {"c_ref"} or path.suffix in {".png", ".jpg", ".bin", ".o"}:
        continue
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    rel = path.relative_to(root).as_posix()
    for pat in forbidden:
        if pat in text:
            print(f"LEAKAGE ERROR: found forbidden pattern in {rel}", file=sys.stderr)
            sys.exit(1)
    for m in email_re.finditer(text):
        addr = m.group(0)
        if not addr.endswith("users.noreply.github.com"):
            print(f"LEAKAGE ERROR: unexpected email {addr} in {rel}", file=sys.stderr)
            sys.exit(1)

core_src = root / "crates" / "slv-core" / "src"
bad_tokens = [
    ".un" + "wrap(",
    ".ex" + "pect(",
    "pan" + "ic!(",
    "to" + "do!(",
    "unimple" + "mented!(",
    "unsa" + "fe",
]
for rs in core_src.rglob("*.rs"):
    content = rs.read_text(encoding="utf-8")
    for tok in bad_tokens:
        if tok == "unsa" + "fe" and rs.name == "lib.rs":
            cleaned = content.replace("#![forbid(unsafe_code)]", "")
            if tok in cleaned:
                print(f"PURITY ERROR: '{tok}' found in {rs}", file=sys.stderr)
                sys.exit(1)
        elif tok in content:
            print(f"PURITY ERROR: '{tok}' found in {rs}", file=sys.stderr)
            sys.exit(1)
PY

echo "[3/6] Checking Rust formatting (cargo fmt)..."
cargo fmt --all -- --check

echo "[4/6] Running Rust clippy (-D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[5/6] Running Rust release tests..."
cargo test --workspace --release

echo "[6/6] Running Python lint, benchmarks (--check), and parity assertions..."
uvx ruff check --no-cache benchmarks/
uv run --with numpy python3 benchmarks/run_benchmarks.py --check

python3 - <<'PY'
import json
import pathlib
import sys

res = json.loads(pathlib.Path("benchmarks/results.json").read_text(encoding="utf-8"))
for eng in ("rust_m5", "c_m5", "python_m5"):
    ms = res["engines"][eng]["median_ms"]
    if ms <= 0.0:
        print(f"ERROR: non-positive timing for {eng}: {ms}", file=sys.stderr)
        sys.exit(1)

p = res["parity"]
assert p["max_abs_diff"] <= 1e-6, f"max_abs_diff too large: {p['max_abs_diff']}"
assert p["cos_fft_max_diff"] <= 1e-6, f"cos_fft_max_diff too large: {p['cos_fft_max_diff']}"
assert p["ssvi_arbitrage_free"] is True, "SSVI arbitrage check failed"
assert abs(p["slv_fp_final_mass"] - 1.0) <= 1e-4, f"Fokker-Planck mass drift: {p['slv_fp_final_mass']}"
assert p["slv_dupire_reprice_max_diff"] <= 0.05, f"SLV Dupire reprice diff too large: {p['slv_dupire_reprice_max_diff']}"
print("All verification gates PASSED.")
PY
