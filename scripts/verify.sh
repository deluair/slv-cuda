#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[1/6] Checking zero hosted CI workflows..."
if [ -d ".github/workflows" ] && [ -n "$(ls -A .github/workflows 2>/dev/null || true)" ]; then
  echo "ERROR: .github/workflows must not exist in local-CI repo" >&2
  exit 1
fi
echo "[2/6] Running zero-leakage and library purity checks..."
python3 - <<'PY'
import pathlib
import re
import sys
import subprocess
import fnmatch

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
junk = (".status", ".prompt.txt", ".runner.sh", ".run.log", ".events.jsonl", ".last.md", "*.DONE", "*.log", "*.dta")
def listed(*args):
    return {p for p in subprocess.check_output(["git","ls-files","-z",*args]).decode().split("\0") if p}
tracked = listed()
for name in tracked | listed("--others", "--exclude-standard"):
    path=root/name
    if set(path.parts) & {"target", "__pycache__"} or any(fnmatch.fnmatch(path.name,p) for p in junk):
        sys.exit(f"Tracked or unignored junk: {name}")
    if name.startswith(".github/workflows/") or path.stat().st_size>3_000_000:
        sys.exit(f"Forbidden workflow or oversized file: {name}")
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
export UV_CACHE_DIR="${UV_CACHE_DIR:-${TMPDIR:-/tmp}/slv-uv-cache}"
PYTHON="${SLV_PYTHON:-/tmp/sota-venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then PYTHON="$(command -v python3)"; fi
uvx --python "$PYTHON" ruff check --no-cache benchmarks/
if "$PYTHON" -c 'import numpy, scipy' 2>/dev/null; then
    "$PYTHON" benchmarks/run_benchmarks.py --check
else
    uv run --no-project --python "$PYTHON" --with numpy --with scipy benchmarks/run_benchmarks.py --check
fi
git diff --check
git diff --cached --check
echo "All verification gates passed."
