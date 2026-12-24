"""Generate publication-grade IRF + 4-way latency figure: assets/benchmark_lp.png.

Panel A (Top-Left): Real US Real GDP Growth (400*dln GDPC1) LP Impulse Response to +100 bp
                    Federal Funds innovation (1959Q1-2026Q3, h=0..20) with 68% & 90% HAC bands
Panel B (Top-Right): Real US CPI Inflation (400*dln CPIAUCSL) LP Impulse Response to +100 bp
                     Federal Funds innovation (1959Q1-2026Q3, h=0..20) with 68% & 90% HAC bands
Panel C (Bottom, full width): Same-Machine Latency Comparison (Log Scale, ms):
                              Raw ARM64 (16.24 KiB) vs Matched clang -O3 vs Python statsmodels
                              vs Actual StataNow/SE 19.5 (lpirf & ivlpirf) across real FRED workloads.
"""

from __future__ import annotations

import json
import pathlib
import subprocess

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SILICON_BIN = REPO_ROOT / "build" / "silicon_lp"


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


def extract_irf(bin_path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    res = parse_kv(subprocess.check_output([str(SILICON_BIN), str(bin_path)], text=True))
    H = int(res["H"])
    h = np.arange(H + 1)
    beta = np.array([float(res[f"H_{i}_BETA"]) for i in range(H + 1)])
    se = np.array([float(res[f"H_{i}_SE_HAC"]) for i in range(H + 1)])
    return h, beta, se


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
        }
    )

    h_gdp, b_gdp, se_gdp = extract_irf(REPO_ROOT / "data" / "fred_macro_lp_gdp.bin")
    h_cpi, b_cpi, se_cpi = extract_irf(REPO_ROOT / "data" / "fred_macro_lp_cpi.bin")

    m4 = json.loads((REPO_ROOT / "benchmarks" / "results_stata_mm4.json").read_text(encoding="utf-8"))
    m5 = json.loads((REPO_ROOT / "benchmarks" / "results_m5.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(13.5, 8.8), dpi=220, facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.24)

    # Palette
    c_sil = "#0F6B5E"   # Deep emerald teal (Raw ARM64 Silicon)
    c_c = "#C78B2B"     # Warm amber gold (Matched clang -O3)
    c_py = "#475569"    # Slate gray (Python statsmodels)
    c_st = "#B84A39"    # Terracotta crimson (Actual StataNow SE 19.5)
    c_cpi = "#1D4ED8"   # Deep royal blue for CPI response

    # ---------------- Panel A: Real GDP Growth IRF ----------------
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axhline(0.0, color="#0F172A", linewidth=1.0, zorder=1)
    ax1.fill_between(
        h_gdp, b_gdp - 1.6449 * se_gdp, b_gdp + 1.6449 * se_gdp,
        color=c_sil, alpha=0.16, label="90% Newey-West HAC Band"
    )
    ax1.fill_between(
        h_gdp, b_gdp - 1.0 * se_gdp, b_gdp + 1.0 * se_gdp,
        color=c_sil, alpha=0.32, label="68% Newey-West HAC Band"
    )
    ax1.plot(
        h_gdp, b_gdp, color=c_sil, linewidth=2.2, marker="o", markersize=4.0, label="LP-OLS Point Estimate"
    )
    ax1.set_title(
        "A. Real US GDP Growth Response to +100 bp Fed Funds\n"
        "(FRED GDPC1, 1959Q1–2026Q3, p=4 lags, HAC L=8)",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax1.set_xlabel("Horizon h (Quarters)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Annualized Real GDP Growth (pp)", fontsize=9.5, fontweight="bold")
    ax1.set_xticks(range(0, 21, 4))
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ---------------- Panel B: CPI Inflation IRF ----------------
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axhline(0.0, color="#0F172A", linewidth=1.0, zorder=1)
    ax2.fill_between(
        h_cpi, b_cpi - 1.6449 * se_cpi, b_cpi + 1.6449 * se_cpi,
        color=c_cpi, alpha=0.15, label="90% Newey-West HAC Band"
    )
    ax2.fill_between(
        h_cpi, b_cpi - 1.0 * se_cpi, b_cpi + 1.0 * se_cpi,
        color=c_cpi, alpha=0.30, label="68% Newey-West HAC Band"
    )
    ax2.plot(
        h_cpi, b_cpi, color=c_cpi, linewidth=2.2, marker="s", markersize=4.0, label="LP-OLS Point Estimate"
    )
    ax2.set_title(
        "B. Real US CPI Inflation Response to +100 bp Fed Funds\n"
        "(FRED CPIAUCSL, 1959Q1–2026Q3, p=4 lags, HAC L=8)",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax2.set_xlabel("Horizon h (Quarters)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Annualized CPI Inflation (pp)", fontsize=9.5, fontweight="bold")
    ax2.set_xticks(range(0, 21, 4))
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # ---------------- Panel C: 4-Way Compute Latency Comparison (Log Scale) ----------------
    ax3 = fig.add_subplot(gs[1, :])

    q_lp_m4 = m4["benchmarks"]["quarterly_lp_common"]
    q_iv_m4 = m4["benchmarks"]["quarterly_lp_iv"]
    d_lp_m4 = m4["benchmarks"]["daily_10k_H48_common"]
    q_lp_m5 = m5["workloads"]["quarterly_lp_common"]
    q_iv_m5 = m5["workloads"]["quarterly_lp_iv"]
    d_lp_m5 = m5["workloads"]["daily_10k_H48_common"]
    q_bt_m5 = m5["workloads"]["quarterly_lp_boot_1000"]

    labels = [
        "Quarterly FRED LP-OLS\n(T=267, H=20, K=18, L=8)\nCompute-Only",
        "Quarterly FRED LP-IV\n(T=267, H=20, K=18, L=8)\nCompute-Only",
        "Daily FRED Scale Panel\n(T=12,617, H=48, K=18, L=12)\nCompute-Only",
        "1,000-Draw Moving-Block\nBootstrap (21,000 LPs)\nApple M5 Compute-Only",
    ]
    sil_vals = [
        q_lp_m4["silicon_compute_ms"],
        q_iv_m4["silicon_compute_ms"],
        d_lp_m4["silicon_compute_ms"],
        q_bt_m5["silicon"]["compute_median_ms"],
    ]
    c_vals = [
        q_lp_m4["c_compute_ms"],
        q_iv_m4["c_compute_ms"],
        d_lp_m4["c_compute_ms"],
        q_bt_m5["c_o3"]["compute_median_ms"],
    ]
    py_vals = [
        q_lp_m5["statsmodels"]["compute_median_ms"],
        q_iv_m5["statsmodels"]["compute_median_ms"],
        d_lp_m5["statsmodels"]["compute_median_ms"],
        q_bt_m5["statsmodels"]["compute_median_ms"],
    ]
    st_vals = [
        q_lp_m4["stata_compute_ms"],
        q_iv_m4["stata_compute_ms"],
        d_lp_m4["stata_compute_ms"],
        np.nan,
    ]

    x = np.arange(len(labels))
    w = 0.19

    b1 = ax3.bar(
        x - 1.5 * w, sil_vals, width=w, color=c_sil, label="Raw ARM64+NEON silicon_lp (16.24 KiB, zero libc)"
    )
    b2 = ax3.bar(
        x - 0.5 * w, c_vals, width=w, color=c_c, label="Matched clang -O3 -mcpu=native (same algorithm)"
    )
    b3 = ax3.bar(x + 0.5 * w, py_vals, width=w, color=c_py, label="Python statsmodels (M5 compute-only)")
    b4 = ax3.bar(
        x[:3] + 1.5 * w,
        st_vals[:3],
        width=w,
        color=c_st,
        label="Actual StataNow/SE 19.5 lpirf / ivlpirf (M4 compute-only)",
    )

    ax3.set_yscale("log")
    ax3.set_ylim(0.03, 45000)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=9.0, fontweight="bold")
    ax3.set_ylabel("Compute-Only Latency (ms, log scale — lower is faster)", fontsize=9.5, fontweight="bold")
    ax3.set_title(
        "C. Compute-Only Latency Across Real FRED Workloads "
        "(16.24 KiB Raw ARM64 vs. Matched C -O3 vs. statsmodels vs. StataNow/SE 19.5)",
        fontsize=10.2,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax3.grid(True, axis="y", which="major", alpha=0.65)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    def _annotate(bars, fmt_fn, y_mult=1.18):
        for bar in bars:
            val = bar.get_height()
            if np.isfinite(val) and val > 0:
                ax3.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val * y_mult,
                    fmt_fn(val),
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                    color="#0F172A",
                )

    def _fmt_ms(v: float) -> str:
        if v < 1.0:
            return f"{v:.3f}ms"
        if v < 100.0:
            return f"{v:.2f}ms"
        return f"{v:,.0f}ms"

    _annotate(b1, _fmt_ms, 1.18)
    _annotate(b2, _fmt_ms, 1.18)
    _annotate(b3, _fmt_ms, 1.18)
    _annotate(b4, _fmt_ms, 1.18)

    # Speedup callout above Daily Scale bar
    sp_daily_st = d_lp_m4["stata_compute_ms"] / d_lp_m4["silicon_compute_ms"]
    sp_daily_c = d_lp_m4["c_compute_ms"] / d_lp_m4["silicon_compute_ms"]
    ax3.annotate(
        f"{sp_daily_st:.0f}x faster than StataNow lpirf\n{sp_daily_c:.2f}x faster than clang -O3",
        xy=(2 - 1.5 * w, d_lp_m4["silicon_compute_ms"] * 2.55),
        xytext=(2 - 1.5 * w, 1300.0),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color=c_sil,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ECFDF5", "edgecolor": c_sil, "linewidth": 1.0},
        arrowprops={"arrowstyle": "->", "color": c_sil, "linewidth": 1.2},
    )

    ax3.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=8.3)

    fig.suptitle(
        "lp-silicon: Jorda (2005) Local Projections & Stock-Watson (2018) LP-IV "
        "in 16.24 KiB Raw ARM64 + NEON",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        y=0.975,
    )
    fig.subplots_adjust(top=0.90, bottom=0.10, left=0.07, right=0.98)

    out_path = REPO_ROOT / "assets" / "benchmark_lp.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
