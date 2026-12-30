#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/7] Checking zero .github/workflows..."
if [[ -d ".github/workflows" ]]; then
    echo "ERROR: .github/workflows must not exist (CI is strictly local)." >&2
    exit 1
fi

echo "[2/7] Emitting build/silicon_lp and verifying binary contract (<=32 KiB, nm -u, codesign)..."
mkdir -p build
PYTHONPATH=. python3 silicon/kernel_lp.py
BIN_SIZE=$(stat -f%z build/silicon_lp)
if (( BIN_SIZE > 32768 )); then
    echo "ERROR: build/silicon_lp is ${BIN_SIZE} bytes (> 32768 bytes)." >&2
    exit 1
fi
NM_OUT=$(nm -u build/silicon_lp)
if [[ -n "$NM_OUT" ]]; then
    echo "ERROR: build/silicon_lp has undefined symbols: $NM_OUT" >&2
    exit 1
fi
codesign -vvv build/silicon_lp >/dev/null 2>&1

echo "[3/7] Compiling Scalar-Reduction C (build/c_lp) and Matched NEON SIMD C (build/c_lp_simd)..."
clang -O3 -mcpu=native -Wall -Wextra -lm baselines/c/lp_bench.c -o build/c_lp
clang -O3 -mcpu=native -Wall -Wextra -lm baselines/c/lp_bench_simd.c -o build/c_lp_simd

echo "[4/7] Running ruff check..."
uvx ruff check silicon/ baselines/python/ benchmarks/ scripts/ tests/

echo "[5/7] Running pytest parity & hygiene suite..."
PYTHONPATH=. uv run --with numpy,statsmodels,pytest pytest -q

echo "[6/7] Verifying data/manifest.json SHA-256 receipts..."
python3 - <<'EOF'
import hashlib
import json
import pathlib
import sys

manifest = json.loads(pathlib.Path("data/manifest.json").read_text(encoding="utf-8"))
for entry in manifest["files"]:
    path = pathlib.Path(entry["file"])
    if not path.is_file():
        print(f"ERROR: Missing manifest file {path}", file=sys.stderr)
        sys.exit(1)
    actual_size = path.stat().st_size
    if actual_size != entry["size_bytes"]:
        print(
            f"ERROR: Size mismatch for {path}: {actual_size} != {entry['size_bytes']}",
            file=sys.stderr,
        )
        sys.exit(1)
    actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_sha != entry["sha256"]:
        print(
            f"ERROR: SHA-256 mismatch for {path}: {actual_sha} != {entry['sha256']}",
            file=sys.stderr,
        )
        sys.exit(1)
print(f"Verified {len(manifest['files'])} dataset manifest SHA-256 receipts.")
EOF

echo "[7/7] Live Fair-C (-O3 -mcpu=native NEON) vs. Raw ARM64 parity & 5-rep timing receipt..."
python3 - <<'EOF'
import statistics
import subprocess
import sys

ds = "data/fred_daily_lp_10k_common.bin"
bins = {"arm64": "build/silicon_lp", "fair_c": "build/c_lp_simd"}

def run_kv(exe: str) -> dict[str, int | float]:
    txt = subprocess.check_output([exe, ds], text=True)
    out: dict[str, int | float] = {}
    for line in txt.strip().splitlines():
        k, v = line.split("=", 1)
        try:
            out[k] = int(v)
        except ValueError:
            out[k] = float(v)
    return out

# Warmup + 5 interleaved repetitions
for exe in bins.values():
    run_kv(exe)

times: dict[str, list[float]] = {k: [] for k in bins}
last: dict[str, dict[str, int | float]] = {}
order = ["arm64", "fair_c"]
for i in range(5):
    seq = order if (i % 2 == 0) else order[::-1]
    for name in seq:
        kv = run_kv(bins[name])
        times[name].append(float(kv["COMPUTE_MS"]))
        last[name] = kv

max_abs = 0.0
max_rel = 0.0
for k, av in last["arm64"].items():
    if k == "COMPUTE_MS" or isinstance(av, int):
        continue
    bv = float(last["fair_c"][k])
    ad = abs(float(av) - bv)
    rd = ad / max(abs(bv), 1e-15)
    max_abs = max(max_abs, ad)
    max_rel = max(max_rel, rd)

if max_abs >= 1e-13 or max_rel >= 1e-13:
    print(f"ERROR: Fair-C parity drift: max_abs={max_abs:.3e}, max_rel={max_rel:.3e}", file=sys.stderr)
    sys.exit(1)

arm_ms = statistics.median(times["arm64"])
fc_ms = statistics.median(times["fair_c"])
ratio = fc_ms / arm_ms
print(
    f"Live Fair-C receipt (daily_10k_H48_common, 5 interleaved reps): "
    f"arm64={arm_ms:.3f}ms, fair_c_neon={fc_ms:.3f}ms, fair_c/arm64={ratio:.3f}x, "
    f"max_abs={max_abs:.3e}, max_rel={max_rel:.3e}"
)
EOF

echo "ALL 7 GATES PASSED."
