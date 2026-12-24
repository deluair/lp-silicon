"""Binary size, code signature, zero-symbol linkage, NEON density, path-leak & manifest checks."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARY = REPO_ROOT / "build" / "silicon_lp"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
MAX_BINARY_BYTES = 32768  # 32 KiB hard ceiling
ALLOWED_DYLIB = "/usr/lib/libSystem.B.dylib"


def test_binary_size_within_32kib() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    size = BINARY.stat().st_size
    assert size <= MAX_BINARY_BYTES, f"Binary too large: {size} > {MAX_BINARY_BYTES} bytes"


def test_binary_codesign_valid() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    proc = subprocess.run(["codesign", "-vvv", str(BINARY)], capture_output=True, text=True)
    assert proc.returncode == 0, f"codesign -vvv failed: {proc.stderr.strip()}"


def test_binary_zero_undefined_symbols() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    proc = subprocess.run(["nm", "-u", str(BINARY)], capture_output=True, text=True)
    assert proc.returncode == 0, f"nm -u failed (rc={proc.returncode}): {proc.stderr!r}"
    # Standalone raw Mach-O has no external undefined symbols
    assert proc.stdout.strip() == "", f"Unexpected undefined symbols: {proc.stdout!r}"


def test_binary_zero_third_party_libraries() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    proc = subprocess.run(["otool", "-L", str(BINARY)], capture_output=True, text=True, check=True)
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    deps = [line.split(" (", 1)[0] for line in lines[1:]]
    assert deps == [ALLOWED_DYLIB], f"Unexpected linked libraries: {deps}"


def test_binary_disassembly_hygiene_and_neon_usage() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    proc = subprocess.run(["otool", "-tv", str(BINARY)], capture_output=True, text=True, check=True)
    insns = [
        line.split("\t", 1)[1]
        for line in proc.stdout.splitlines()
        if re.match(r"^[0-9a-fA-F]{16}\t", line)
    ]
    # Zero invalid opcodes
    bad = [x for x in insns if re.search(r"\.(long|word)\b|<unknown>|\budf\b|\?\?\?", x, re.I)]
    assert bad == [], f"Invalid instructions in binary: {bad}"

    # Verify zero accidental `mov x*, sp` (XZR/SP encoding trap): only intentional stack frames
    mov_sp = [x for x in insns if re.match(r"^mov\tx\d+, sp$", x)]
    allowed_sp_regs = {"mov\tx28, sp", "mov\tx14, sp", "mov\tx1, sp"}
    unexpected_sp = [x for x in mov_sp if x not in allowed_sp_regs]
    assert unexpected_sp == [], f"Accidental XZR->SP mov instructions detected: {unexpected_sp}"

    # Confirm genuine 128-bit NEON SIMD vectorization
    neon_count = sum(1 for x in insns if re.search(r"\.(2d|16b)|q\d+", x))
    assert neon_count >= 40, f"Expected >= 40 NEON instructions, found {neon_count}"


def test_no_github_workflows_directory() -> None:
    assert not (REPO_ROOT / ".github" / "workflows").exists()


def test_no_local_path_or_personal_email_leaks_in_tracked_files() -> None:
    leak_re = re.compile(r"(/Users/[a-zA-Z0-9_.-]+|/home/[a-zA-Z0-9_.-]+|/Volumes/[a-zA-Z0-9_.-]+)")
    personal_email_re = re.compile(
        r"[A-Za-z0-9._%+-]+@(gmail\.com|yahoo\.com|hotmail\.com|outlook\.com|icloud\.com|utk\.edu|vols\.utk\.edu)",
        re.IGNORECASE,
    )
    scan_dirs = ["silicon", "baselines", "benchmarks", "scripts", "tests", "data"]
    files = list(REPO_ROOT.glob("*.md")) + list(REPO_ROOT.glob("*.toml"))
    for d in scan_dirs:
        p = REPO_ROOT / d
        if p.is_dir():
            files.extend(
                x
                for x in p.rglob("*")
                if x.is_file()
                and "raw" not in x.parts
                and x.suffix in {".py", ".c", ".h", ".sh", ".md", ".toml", ".json"}
            )
    path_leaks = []
    email_leaks = []
    for f in files:
        if not f.is_file() or f.name == "test_binary_hygiene.py":
            continue
        txt = f.read_text(encoding="utf-8", errors="replace")
        rel = str(f.relative_to(REPO_ROOT))
        if leak_re.search(txt):
            path_leaks.append(rel)
        if personal_email_re.search(txt):
            email_leaks.append(rel)
    assert path_leaks == [], f"Local absolute path leak detected in: {path_leaks}"
    assert email_leaks == [], f"Personal email leak detected in: {email_leaks}"


def test_manifest_sha256_receipts_and_raw_provenance() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    assert len(files) >= 9, "Manifest has too few dataset entries"
    for entry in files:
        target = REPO_ROOT / entry["file"]
        assert target.is_file(), f"Missing manifest file: {target}"
        assert target.stat().st_size == entry["size_bytes"]
        assert hashlib.sha256(target.read_bytes()).hexdigest() == entry["sha256"]

    raw_csvs = manifest.get("source", {}).get("raw_csvs", {})
    assert len(raw_csvs) == 10, f"Expected 10 raw FRED CSV receipts, found {len(raw_csvs)}"
    for series, meta in raw_csvs.items():
        assert len(meta.get("sha256", "")) == 64, f"Missing SHA-256 for raw CSV {series}"
        assert meta.get("downloaded_utc"), f"Missing downloaded_utc for raw CSV {series}"
    assert manifest.get("source", {}).get("data_notes"), "Missing data_notes disclosure in manifest"
