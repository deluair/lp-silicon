"""Local Apple Silicon 3-way benchmark (Raw ARM64 vs clang -O3 vs Python statsmodels).

Measures BOTH compute-only (internal timer) and end-to-end process latency plus peak RSS.
Writes benchmarks/results_m5.json.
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


def bench_cmd(cmd: list[str], runs: int) -> dict:
    e2e: list[float] = []
    comp: list[float] = []
    last: dict[str, int | float] = {}
    for _ in range(runs):
        t0 = time.perf_counter()
        txt = subprocess.check_output(cmd, text=True)
        e2e.append((time.perf_counter() - t0) * 1e3)
        last = parse_kv(txt)
        comp.append(float(last["COMPUTE_MS"]))
    rss = measure_rss_mib(cmd)
    return {
        "e2e_median_ms": statistics.median(e2e),
        "compute_median_ms": statistics.median(comp),
        "peak_rss_mib": rss,
        "runs": runs,
    }


def main() -> None:
    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    sil = str(REPO_ROOT / "build" / "silicon_lp")
    cbin = str(REPO_ROOT / "build" / "c_lp")
    py_script = str(REPO_ROOT / "baselines" / "python" / "lp_statsmodels.py")
    py_exe = sys.executable

    workloads = [
        ("quarterly_lp_gdp", "data/fred_macro_lp_gdp.bin", 25, 10),
        ("quarterly_lp_common", "data/fred_macro_lp_common.bin", 25, 10),
        ("quarterly_lp_lagaug", "data/fred_macro_lp_lagaug.bin", 25, 10),
        ("quarterly_lp_iv", "data/fred_macro_lpiv.bin", 25, 10),
        ("quarterly_lp_boot_1000", "data/fred_macro_lp_boot.bin", 15, 5),
        ("daily_10k_H48_incremental", "data/fred_daily_lp_10k.bin", 15, 5),
        ("daily_10k_H48_common", "data/fred_daily_lp_10k_common.bin", 15, 5),
        ("daily_10k_boot_1000", "data/fred_daily_lp_boot.bin", 5, 0),
    ]

    results: dict[str, dict] = {}
    for name, rel_ds, n_native, n_py in workloads:
        ds = str(REPO_ROOT / rel_ds)
        entry: dict[str, dict] = {
            "dataset": rel_ds,
            "silicon": bench_cmd([sil, ds], n_native),
            "c_o3": bench_cmd([cbin, ds], n_native),
        }
        if n_py > 0:
            entry["statsmodels"] = bench_cmd([py_exe, py_script, ds], n_py)
        results[name] = entry
        sm_str = (
            f"sm={entry['statsmodels']['compute_median_ms']:.2f}ms "
            f"(e2e {entry['statsmodels']['e2e_median_ms']:.1f}ms)"
            if "statsmodels" in entry
            else "sm=n/a"
        )
        print(
            f"{name:28s} | sil={entry['silicon']['compute_median_ms']:7.3f}ms "
            f"(e2e {entry['silicon']['e2e_median_ms']:6.2f}ms, {entry['silicon']['peak_rss_mib']:.2f} MiB) | "
            f"c={entry['c_o3']['compute_median_ms']:7.3f}ms "
            f"(e2e {entry['c_o3']['e2e_median_ms']:6.2f}ms) | {sm_str}"
        )

    out = {
        "host": cpu,
        "workloads": results,
    }
    out_path = REPO_ROOT / "benchmarks" / "results_m5.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
