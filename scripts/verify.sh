#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/6] Checking zero .github/workflows..."
if [[ -d ".github/workflows" ]]; then
    echo "ERROR: .github/workflows must not exist (CI is strictly local)." >&2
    exit 1
fi

echo "[2/6] Emitting build/silicon_lp and verifying binary contract (<=32 KiB, nm -u, codesign)..."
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

echo "[3/6] Compiling Scalar-Reduction C (build/c_lp) and Matched NEON SIMD C (build/c_lp_simd)..."
clang -O3 -mcpu=native -Wall -Wextra -lm baselines/c/lp_bench.c -o build/c_lp
clang -O3 -mcpu=native -Wall -Wextra -lm baselines/c/lp_bench_simd.c -o build/c_lp_simd

echo "[4/6] Running ruff check..."
uvx ruff check silicon/ baselines/python/ benchmarks/ scripts/ tests/

echo "[5/6] Running pytest parity & hygiene suite..."
PYTHONPATH=. uv run --with numpy,statsmodels,pytest pytest -q

echo "[6/6] Verifying data/manifest.json SHA-256 receipts..."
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

echo "ALL 6 GATES PASSED."
