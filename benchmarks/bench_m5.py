"""Local Apple Silicon 4-way interleaved benchmark:
  1. Raw ARM64 + NEON (`build/silicon_lp`, zero libc)
  2. Matched 2-Accumulator NEON SIMD C `-O3` (`build/c_lp_simd`)
  3. Scalar-Reduction C `-O3` (`build/c_lp`)
  4. Python `statsmodels` + NumPy (`baselines/python/lp_statsmodels.py`)

Uses warmup + round-robin interleaved runs (>= 11 measured runs on every native workload)
to eliminate thermal/frequency ordering bias. Writes `benchmarks/results_m5.json`.
"""

from __future__ import annotations

import json
import pathlib
import re
import statistics
import subprocess
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def parse_kv(txt: str) -> dict[str, int | float]:
    out: dict[str, int | float] = {}
    for line in txt.strip().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = float(v)
    return out


def measure_rss_mib(cmd: list[str]) -> float:
    proc = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, check=True)
    m = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
    return (int(m.group(1)) / (1024 * 1024)) if m else 0.0


def bench_interleaved_native(
    cmds: dict[str, list[str]],
    runs: int,
    warmup: int = 2,
) -> dict[str, dict]:
    """Run warmup then round-robin interleaved timing across native binaries."""
    names = list(cmds.keys())
    for _ in range(warmup):
        for name in names:
            subprocess.check_output(cmds[name], text=True)

    e2e: dict[str, list[float]] = {n: [] for n in names}
    comp: dict[str, list[float]] = {n: [] for n in names}
    for i in range(runs):
        # Rotate execution order every iteration to remove any ordering/thermal bias
        offset = i % len(names)
        order = names[offset:] + names[:offset]
        for name in order:
            t0 = time.perf_counter()
            txt = subprocess.check_output(cmds[name], text=True)
            e2e[name].append((time.perf_counter() - t0) * 1e3)
            kv = parse_kv(txt)
            comp[name].append(float(kv["COMPUTE_MS"]))

    out: dict[str, dict] = {}
    for name in names:
        q = statistics.quantiles(comp[name], n=4) if runs >= 4 else [0.0, 0.0, 0.0]
        out[name] = {
            "e2e_median_ms": statistics.median(e2e[name]),
            "compute_median_ms": statistics.median(comp[name]),
            "compute_iqr_ms": q[2] - q[0],
            "peak_rss_mib": measure_rss_mib(cmds[name]),
            "runs": runs,
            "warmup": warmup,
        }
    return out


def bench_python(cmd: list[str], runs: int, warmup: int = 1) -> dict:
    for _ in range(warmup):
        subprocess.check_output(cmd, text=True)
    e2e: list[float] = []
    comp: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        txt = subprocess.check_output(cmd, text=True)
        e2e.append((time.perf_counter() - t0) * 1e3)
        kv = parse_kv(txt)
        comp.append(float(kv["COMPUTE_MS"]))
    return {
        "e2e_median_ms": statistics.median(e2e),
        "compute_median_ms": statistics.median(comp),
        "peak_rss_mib": measure_rss_mib(cmd),
        "runs": runs,
        "warmup": warmup,
    }


def main() -> None:
    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    sil = str(REPO_ROOT / "build" / "silicon_lp")
    c_simd = str(REPO_ROOT / "build" / "c_lp_simd")
    c_scalar = str(REPO_ROOT / "build" / "c_lp")
    py_script = str(REPO_ROOT / "baselines" / "python" / "lp_statsmodels.py")
    py_exe = sys.executable

    workloads = [
        ("quarterly_lp_gdp", "data/fred_macro_lp_gdp.bin", 25, 11),
        ("quarterly_lp_common", "data/fred_macro_lp_common.bin", 25, 11),
        ("quarterly_lp_lagaug", "data/fred_macro_lp_lagaug.bin", 25, 11),
        ("quarterly_lp_iv", "data/fred_macro_lpiv.bin", 25, 11),
        ("quarterly_lp_boot_1000", "data/fred_macro_lp_boot.bin", 15, 7),
        ("daily_10k_H48_incremental", "data/fred_daily_lp_10k.bin", 15, 7),
        ("daily_10k_H48_common", "data/fred_daily_lp_10k_common.bin", 15, 7),
        ("daily_10k_boot_1000", "data/fred_daily_lp_boot.bin", 11, 5),
    ]

    results: dict[str, dict] = {}
    for name, rel_ds, n_native, n_py in workloads:
        ds = str(REPO_ROOT / rel_ds)
        native = bench_interleaved_native(
            {
                "silicon": [sil, ds],
                "c_simd": [c_simd, ds],
                "c_o3": [c_scalar, ds],
            },
            runs=n_native,
            warmup=2,
        )
        entry: dict[str, object] = {
            "dataset": rel_ds,
            **native,
            "statsmodels": bench_python([py_exe, py_script, ds], runs=n_py, warmup=1),
        }
        results[name] = entry
        sm = entry["statsmodels"]
        assert isinstance(sm, dict)
        s_n = native["silicon"]
        cs_n = native["c_simd"]
        c_n = native["c_o3"]
        print(
            f"{name:26s} | "
            f"sil={s_n['compute_median_ms']:7.3f}ms ({s_n['e2e_median_ms']:6.2f}) | "
            f"simdC={cs_n['compute_median_ms']:7.3f}ms ({cs_n['e2e_median_ms']:6.2f}) | "
            f"scalC={c_n['compute_median_ms']:7.3f}ms ({c_n['e2e_median_ms']:6.2f}) | "
            f"py={sm['compute_median_ms']:7.2f}ms ({sm['e2e_median_ms']:6.1f})"
        )

    out = {
        "host": cpu,
        "protocol": {
            "interleaved_native": True,
            "warmup_native": 2,
            "warmup_python": 1,
            "timer_boundary": "compute-only excludes mmap/calloc/free across silicon, c_simd, and c_o3",
        },
        "workloads": results,
    }
    out_path = REPO_ROOT / "benchmarks" / "results_m5.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
