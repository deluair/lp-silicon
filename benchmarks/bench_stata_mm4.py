"""Head-to-head live oracle & benchmark against actual StataNow SE 19.5 (lpirf & ivlpirf).

Intended to run on an Apple Silicon macOS host with StataNow/SE installed
(`/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se`).
Measures both compute-only and end-to-end timings across:
  - Raw ARM64 `silicon_lp`
  - Matched `clang -O3 -mcpu=native` `c_lp`
  - Actual StataNow/SE 19.5 `lpirf` and `ivlpirf`
and extracts 17-digit parity receipts across all horizons.
"""

from __future__ import annotations

import json
import pathlib
import re
import statistics
import subprocess
import sys
import time

STATA = "/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se"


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


def bench_bin(exe: pathlib.Path, data_file: pathlib.Path, runs: int = 20) -> dict:
    e2e: list[float] = []
    comp: list[float] = []
    last_out: dict[str, int | float] = {}
    for _ in range(runs):
        t0 = time.perf_counter()
        txt = subprocess.check_output([str(exe), str(data_file)], text=True)
        dt_ms = (time.perf_counter() - t0) * 1e3
        last_out = parse_kv(txt)
        e2e.append(dt_ms)
        comp.append(float(last_out["COMPUTE_MS"]))
    return {
        "e2e_median_ms": statistics.median(e2e),
        "compute_median_ms": statistics.median(comp),
        "runs": runs,
        "output": last_out,
    }


def bench_stata(root: pathlib.Path, name: str, do_body: str, runs: int = 5) -> dict:
    do_f = root / f"bench_{name}.do"
    do_f.write_text(do_body, encoding="utf-8")
    e2e: list[float] = []
    comp: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        subprocess.run([STATA, "-b", "do", str(do_f)], cwd=root, check=True)
        e2e.append((time.perf_counter() - t0) * 1e3)
        ltxt = (root / f"bench_{name}.log").read_text(encoding="utf-8", errors="replace")
        m = re.search(r"BENCH_T=\s*([0-9.eE+-]+)", ltxt)
        if m:
            comp.append(float(m.group(1)) * 1e3)
    return {
        "e2e_median_ms": statistics.median(e2e),
        "compute_median_ms": statistics.median(comp) if comp else None,
        "runs": runs,
    }


def main() -> None:
    root = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path.cwd()

    # Compile c_lp and c_lp_simd natively on this host if sources are present
    c_src = root / "lp_bench.c"
    c_bin = root / "c_lp"
    if c_src.is_file():
        subprocess.run(
            ["clang", "-O3", "-mcpu=native", "-lm", str(c_src), "-o", str(c_bin)],
            check=True,
        )
    c_simd_src = root / "lp_bench_simd.c"
    c_simd_bin = root / "c_lp_simd"
    if c_simd_src.is_file():
        subprocess.run(
            ["clang", "-O3", "-mcpu=native", "-lm", str(c_simd_src), "-o", str(c_simd_bin)],
            check=True,
        )

    oracle_do = root / "oracle.do"
    oracle_do.write_text(
        """clear all
set more off
set type double

* 1. LP-OLS Common Sample (h=0..20, p=4, HAC L=8)
use fred_macro_quarterly.dta, clear
tsset t
lpirf dgdp, exog(ffr L(1/4).ffr L(1/4).inf L(1/4).unrate) lags(1/4) step(21) vce(hac nwest 8)
display "ORACLE_LP_N=" e(N)
matrix b = e(b)
matrix V = e(V)
forvalues h = 0/20 {
    local col = 21 + `h' + 1
    scalar bh = b[1, `col']
    scalar seh = sqrt(V[`col', `col'])
    display "LP_H_" `h' "_BETA=" %24.17g bh
    display "LP_H_" `h' "_SE=" %24.17g seh
}

* 2. Montiel Olea-Plagborg-Moller (2021) Lag-Augmented EHW (p+1=5, adjust, robust)
lpirf dgdp, exog(ffr L(1/5).ffr L(1/5).inf L(1/5).unrate) lags(1/4) adjust step(21) vce(robust)
display "ORACLE_LA_N=" e(N)
matrix b = e(b)
matrix V = e(V)
forvalues h = 0/20 {
    local col = 21 + `h' + 1
    scalar bh = b[1, `col']
    scalar seh = sqrt(V[`col', `col'])
    display "LA_H_" `h' "_BETA=" %24.17g bh
    display "LA_H_" `h' "_SE=" %24.17g seh
}

* 3. Stock-Watson (2018) LP-IV (endogenous ffr = tb3ms, p=4, step=20, HAC L=8)
* Note: ivlpirf uses iterative gmm; tighten convergence tolerances to 1e-14 for exact FP64 oracle
ivlpirf dgdp, endogenous(ffr = tb3ms) lags(1/4) exog(L(1/4).inf L(1/4).unrate) step(20) ///
    vce(hac nwest 8) conv_ptol(1e-14) conv_vtol(1e-14)
display "ORACLE_IV_N=" e(N)
matrix b = e(b)
matrix V = e(V)
forvalues h = 0/20 {
    local col = `h' + 1
    scalar bh = b[1, `col']
    scalar seh = sqrt(V[`col', `col'])
    display "IV_H_" `h' "_BETA=" %24.17g bh
    display "IV_H_" `h' "_SE=" %24.17g seh
}

* 4. High-Frequency Daily Scale (12,621 obs, H=48, p=4, HAC L=12)
use fred_daily_10k.dta, clear
tsset t
lpirf dgs10, exog(dgs2 L(1/4).dgs2 L(1/4).dff L(1/4).ret_nq) lags(1/4) step(49) vce(hac nwest 12)
display "ORACLE_DAILY_N=" e(N)
matrix b = e(b)
matrix V = e(V)
forvalues h = 0/48 {
    local col = 49 + `h' + 1
    scalar bh = b[1, `col']
    scalar seh = sqrt(V[`col', `col'])
    display "DAILY_H_" `h' "_BETA=" %24.17g bh
    display "DAILY_H_" `h' "_SE=" %24.17g seh
}
""",
        encoding="utf-8",
    )

    subprocess.run([STATA, "-b", "do", str(oracle_do)], cwd=root, check=True)
    log_txt = (root / "oracle.log").read_text(encoding="utf-8", errors="replace")

    stata_vals: dict[str, int | float] = {}
    for line in log_txt.splitlines():
        m = re.match(r"^([A-Z0-9_]+)=\s*([-+0-9.eE]+)\s*$", line.strip())
        if m:
            k, v = m.group(1), m.group(2)
            try:
                stata_vals[k] = int(v)
            except ValueError:
                stata_vals[k] = float(v)

    st_q_lp = bench_stata(
        root,
        "q_lp",
        """clear all
set more off
use fred_macro_quarterly.dta, clear
tsset t
timer clear 1
timer on 1
quietly lpirf dgdp, exog(ffr L(1/4).ffr L(1/4).inf L(1/4).unrate) lags(1/4) step(21) vce(hac nwest 8)
timer off 1
quietly timer list 1
display "BENCH_T=" %24.17g r(t1)
""",
        runs=5,
    )

    st_q_iv = bench_stata(
        root,
        "q_iv",
        """clear all
set more off
use fred_macro_quarterly.dta, clear
tsset t
timer clear 1
timer on 1
quietly ivlpirf dgdp, endogenous(ffr = tb3ms) lags(1/4) ///
    exog(L(1/4).inf L(1/4).unrate) step(20) vce(hac nwest 8)
timer off 1
quietly timer list 1
display "BENCH_T=" %24.17g r(t1)
""",
        runs=5,
    )

    st_daily = bench_stata(
        root,
        "daily_lp",
        """clear all
set more off
use fred_daily_10k.dta, clear
tsset t
timer clear 1
timer on 1
quietly lpirf dgs10, exog(dgs2 L(1/4).dgs2 L(1/4).dff L(1/4).ret_nq) lags(1/4) step(49) vce(hac nwest 12)
timer off 1
quietly timer list 1
display "BENCH_T=" %24.17g r(t1)
""",
        runs=5,
    )

    sil_bin = root / "silicon_lp"
    sil_q_lp = bench_bin(sil_bin, root / "fred_macro_lp_common.bin", runs=20)
    sil_q_la = bench_bin(sil_bin, root / "fred_macro_lp_lagaug.bin", runs=20)
    sil_q_iv = bench_bin(sil_bin, root / "fred_macro_lpiv.bin", runs=20)
    sil_daily = bench_bin(sil_bin, root / "fred_daily_lp_10k_common.bin", runs=15)
    sil_daily_inc = bench_bin(sil_bin, root / "fred_daily_lp_10k.bin", runs=15)

    c_q_lp = bench_bin(c_bin, root / "fred_macro_lp_common.bin", runs=20)
    c_q_iv = bench_bin(c_bin, root / "fred_macro_lpiv.bin", runs=20)
    c_daily = bench_bin(c_bin, root / "fred_daily_lp_10k_common.bin", runs=15)
    c_daily_inc = bench_bin(c_bin, root / "fred_daily_lp_10k.bin", runs=15)

    def max_parity_err(prefix: str, H: int, sil_out: dict) -> dict:
        max_beta_rel = 0.0
        max_se_rel = 0.0
        rows = []
        for h in range(H + 1):
            sb = float(stata_vals[f"{prefix}_H_{h}_BETA"])
            ss = float(stata_vals[f"{prefix}_H_{h}_SE"])
            kb = float(sil_out[f"H_{h}_BETA"])
            ks = float(sil_out[f"H_{h}_SE_HAC"])
            rb = abs(kb - sb) / max(abs(sb), 1e-15)
            rs = abs(ks - ss) / max(abs(ss), 1e-15)
            max_beta_rel = max(max_beta_rel, rb)
            max_se_rel = max(max_se_rel, rs)
            rows.append(
                {
                    "h": h,
                    "stata_beta": sb,
                    "silicon_beta": kb,
                    "beta_rel_err": rb,
                    "stata_se": ss,
                    "silicon_se": ks,
                    "se_rel_err": rs,
                }
            )
        return {
            "max_beta_rel_err": max_beta_rel,
            "max_se_rel_err": max_se_rel,
            "horizons": rows,
        }

    parity = {
        "quarterly_lp_ols_common": max_parity_err("LP", 20, sil_q_lp["output"]),
        "quarterly_lp_lag_augmented": max_parity_err("LA", 20, sil_q_la["output"]),
        "quarterly_lp_iv": max_parity_err("IV", 20, sil_q_iv["output"]),
        "daily_10k_lp_ols_common": max_parity_err("DAILY", 48, sil_daily["output"]),
    }

    cpu_brand = subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
    ).strip()
    mem_gb = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) // (
        1024**3
    )
    ver_do = root / "stata_ver.do"
    ver_do.write_text("about\nwhich lpirf\nwhich ivlpirf\n", encoding="utf-8")
    subprocess.run([STATA, "-b", "do", str(ver_do)], cwd=root, check=True)
    ver_log = (root / "stata_ver.log").read_text(encoding="utf-8", errors="replace")
    m_st = re.search(r"(StataNow[^\n]+|Stata/\w+\s+[0-9.]+)", ver_log)
    m_lp = re.search(r"lpirf\.ado[^\n]*\n\*\!\s*version\s+([0-9.]+)", ver_log)
    m_iv = re.search(r"ivlpirf\.ado[^\n]*\n\*\!\s*version\s+([0-9.]+)", ver_log)
    stata_ver_str = m_st.group(1).strip() if m_st else "Stata/SE"
    if m_lp or m_iv:
        lp_v = m_lp.group(1) if m_lp else "?"
        iv_v = m_iv.group(1) if m_iv else "?"
        stata_ver_str = f"{stata_ver_str} (lpirf {lp_v}, ivlpirf {iv_v})"

    res = {
        "host": f"{cpu_brand} (macOS arm64, {mem_gb} GB RAM)",
        "stata_version": stata_ver_str,
        "benchmarks": {
            "quarterly_lp_common": {
                "silicon_e2e_ms": sil_q_lp["e2e_median_ms"],
                "silicon_compute_ms": sil_q_lp["compute_median_ms"],
                "c_e2e_ms": c_q_lp["e2e_median_ms"],
                "c_compute_ms": c_q_lp["compute_median_ms"],
                "stata_batch_ms": st_q_lp["e2e_median_ms"],
                "stata_compute_ms": st_q_lp["compute_median_ms"],
            },
            "quarterly_lp_iv": {
                "silicon_e2e_ms": sil_q_iv["e2e_median_ms"],
                "silicon_compute_ms": sil_q_iv["compute_median_ms"],
                "c_e2e_ms": c_q_iv["e2e_median_ms"],
                "c_compute_ms": c_q_iv["compute_median_ms"],
                "stata_batch_ms": st_q_iv["e2e_median_ms"],
                "stata_compute_ms": st_q_iv["compute_median_ms"],
            },
            "daily_10k_H48_common": {
                "silicon_e2e_ms": sil_daily["e2e_median_ms"],
                "silicon_compute_ms": sil_daily["compute_median_ms"],
                "c_e2e_ms": c_daily["e2e_median_ms"],
                "c_compute_ms": c_daily["compute_median_ms"],
                "stata_batch_ms": st_daily["e2e_median_ms"],
                "stata_compute_ms": st_daily["compute_median_ms"],
            },
            "daily_10k_H48_incremental": {
                "silicon_e2e_ms": sil_daily_inc["e2e_median_ms"],
                "silicon_compute_ms": sil_daily_inc["compute_median_ms"],
                "c_e2e_ms": c_daily_inc["e2e_median_ms"],
                "c_compute_ms": c_daily_inc["compute_median_ms"],
            },
        },
        "parity": parity,
    }
    out_json = root / "results_stata_mm4.json"
    out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print("PARITY SUMMARY vs ACTUAL STATANOW SE 19.5:")
    for name, p in parity.items():
        print(
            f"  {name:30s}: max_beta_rel={p['max_beta_rel_err']:.3e}  "
            f"max_se_rel={p['max_se_rel_err']:.3e}"
        )
    print("\nTIMING SUMMARY ON APPLE M4:")
    for name, b in res["benchmarks"].items():
        print(f"  {name}: {json.dumps(b)}")


if __name__ == "__main__":
    main()
