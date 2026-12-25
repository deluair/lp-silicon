"""Generate publication-grade 2x2 IRF + same-machine latency figure: assets/benchmark_lp.png.

Panel A (Top-Left): Real US Real GDP Growth (400*dln GDPC1) reduced-form LP-OLS response to
                    +100 bp Federal Funds innovation (1959Q1-2026Q3, h=0..20, non-causal)
Panel B (Top-Right): Real US CPI Inflation (400*dln CPIAUCSL) reduced-form LP-OLS response to
                     +100 bp Federal Funds innovation (1959Q1-2026Q3, h=0..20, non-causal)
Panel C (Bottom-Left): Same-Machine Apple M5 Max 4-Way Compute Latency (Log Scale, ms):
                       Raw ARM64 vs. Matched 2-Accumulator NEON SIMD C vs. Scalar-Reduction C
                       vs. Python statsmodels / NumPy (all from benchmarks/results_m5.json)
Panel D (Bottom-Right): Same-Machine Apple M4 3-Way Compute Latency (Log Scale, ms):
                        Raw ARM64 vs. Scalar-Reduction C vs. Actual StataNow/SE 19.5
                        lpirf / ivlpirf (all from benchmarks/results_stata_mm4.json)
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


def _fmt_ms(v: float) -> str:
    if v < 0.1:
        return f"{v:.3f}"
    if v < 1.0:
        return f"{v:.2f}"
    if v < 100.0:
        return f"{v:.1f}"
    return f"{v:,.0f}"


def _annotate(ax: plt.Axes, bars, y_mult: float = 1.18, fontsize: float = 7.0) -> None:
    for bar in bars:
        val = bar.get_height()
        if np.isfinite(val) and val > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val * y_mult,
                _fmt_ms(val),
                ha="center",
                va="bottom",
                fontsize=fontsize,
                fontweight="bold",
                color="#0F172A",
            )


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

    bin_kib = SILICON_BIN.stat().st_size / 1024.0
    h_gdp, b_gdp, se_gdp = extract_irf(REPO_ROOT / "data" / "fred_macro_lp_gdp.bin")
    h_cpi, b_cpi, se_cpi = extract_irf(REPO_ROOT / "data" / "fred_macro_lp_cpi.bin")

    m4 = json.loads((REPO_ROOT / "benchmarks" / "results_stata_mm4.json").read_text(encoding="utf-8"))
    m5 = json.loads((REPO_ROOT / "benchmarks" / "results_m5.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(14.4, 9.2), dpi=220, facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], hspace=0.40, wspace=0.22)

    # Palette
    c_sil = "#0F6B5E"   # Deep emerald teal (Raw ARM64 Silicon)
    c_simd = "#0284C7"  # Crisp ocean blue (Matched 2-Acc NEON SIMD C)
    c_c = "#C78B2B"     # Warm amber gold (Scalar-Reduction C -O3)
    c_py = "#475569"    # Slate gray (Python statsmodels / NumPy)
    c_st = "#B84A39"    # Terracotta crimson (Actual StataNow SE 19.5)
    c_cpi = "#1D4ED8"   # Deep royal blue for CPI response

    # ---------------- Panel A: Real GDP Growth IRF ----------------
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axhline(0.0, color="#0F172A", linewidth=1.0, zorder=1)
    ax1.fill_between(
        h_gdp,
        b_gdp - 1.6449 * se_gdp,
        b_gdp + 1.6449 * se_gdp,
        color=c_sil,
        alpha=0.16,
        label="90% Newey-West HAC Band",
    )
    ax1.fill_between(
        h_gdp,
        b_gdp - 1.0 * se_gdp,
        b_gdp + 1.0 * se_gdp,
        color=c_sil,
        alpha=0.32,
        label="68% Newey-West HAC Band",
    )
    ax1.plot(
        h_gdp,
        b_gdp,
        color=c_sil,
        linewidth=2.2,
        marker="o",
        markersize=4.0,
        label="LP-OLS Point Estimate",
    )
    ax1.set_title(
        "A. US Real GDP Growth: Reduced-Form LP-OLS (+100 bp Fed Funds)\n"
        "(FRED GDPC1, 1959Q1–2026Q3, p=4 lags, HAC L=8; descriptive, non-causal)",
        fontsize=9.8,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax1.set_xlabel("Horizon h (Quarters)", fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("Annualized Real GDP Growth (pp)", fontsize=9.2, fontweight="bold")
    ax1.set_xticks(range(0, 21, 4))
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ---------------- Panel B: CPI Inflation IRF ----------------
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axhline(0.0, color="#0F172A", linewidth=1.0, zorder=1)
    ax2.fill_between(
        h_cpi,
        b_cpi - 1.6449 * se_cpi,
        b_cpi + 1.6449 * se_cpi,
        color=c_cpi,
        alpha=0.15,
        label="90% Newey-West HAC Band",
    )
    ax2.fill_between(
        h_cpi,
        b_cpi - 1.0 * se_cpi,
        b_cpi + 1.0 * se_cpi,
        color=c_cpi,
        alpha=0.30,
        label="68% Newey-West HAC Band",
    )
    ax2.plot(
        h_cpi,
        b_cpi,
        color=c_cpi,
        linewidth=2.2,
        marker="s",
        markersize=4.0,
        label="LP-OLS Point Estimate",
    )
    ax2.set_title(
        "B. US CPI Inflation: Reduced-Form LP-OLS (+100 bp Fed Funds)\n"
        "(FRED CPIAUCSL, 1959Q1–2026Q3, p=4 lags, HAC L=8; descriptive, non-causal)",
        fontsize=9.8,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax2.set_xlabel("Horizon h (Quarters)", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("Annualized CPI Inflation (pp)", fontsize=9.2, fontweight="bold")
    ax2.set_xticks(range(0, 21, 4))
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # ---------------- Panel C: Same-Machine Apple M5 4-Way Comparison ----------------
    ax3 = fig.add_subplot(gs[1, 0])
    w5 = m5["workloads"]
    m5_keys = [
        ("Quarterly LP-OLS\n(T=267, H=20)", "quarterly_lp_common"),
        ("Quarterly LP-IV\n(T=267, H=20)", "quarterly_lp_iv"),
        ("Daily Scale H=48\n(T=12,617, L=12)", "daily_10k_H48_common"),
        ("1k-Draw Boot\n(21,000 LPs)", "quarterly_lp_boot_1000"),
    ]
    x3 = np.arange(len(m5_keys))
    bw3 = 0.20

    m5_sil = [w5[k]["silicon"]["compute_median_ms"] for _, k in m5_keys]
    m5_simd = [w5[k]["c_simd"]["compute_median_ms"] for _, k in m5_keys]
    m5_scal = [w5[k]["c_o3"]["compute_median_ms"] for _, k in m5_keys]
    m5_py = [w5[k]["statsmodels"]["compute_median_ms"] for _, k in m5_keys]

    b3_1 = ax3.bar(x3 - 1.5 * bw3, m5_sil, width=bw3, color=c_sil, label=f"Raw ARM64 ({bin_kib:.2f} KiB)")
    b3_2 = ax3.bar(x3 - 0.5 * bw3, m5_simd, width=bw3, color=c_simd, label="SIMD C (2-Acc NEON)")
    b3_3 = ax3.bar(x3 + 0.5 * bw3, m5_scal, width=bw3, color=c_c, label="Scalar-Reduction C -O3")
    b3_4 = ax3.bar(x3 + 1.5 * bw3, m5_py, width=bw3, color=c_py, label="Python statsmodels/NumPy")

    m5_host = m5.get("host", "Apple Silicon")
    daily_common = w5["daily_10k_H48_common"]
    simd_ratio = daily_common["c_simd"]["compute_median_ms"] / daily_common["silicon"]["compute_median_ms"]
    scal_ratio = daily_common["c_o3"]["compute_median_ms"] / daily_common["silicon"]["compute_median_ms"]

    ax3.set_yscale("log")
    ax3.set_ylim(0.014, 2400)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([lbl for lbl, _ in m5_keys], fontsize=8.3, fontweight="bold")
    ax3.set_ylabel("Compute-Only Latency (ms, log scale)", fontsize=9.0, fontweight="bold")
    ax3.set_title(
        f"C. Same-Machine {m5_host} (Interleaved, Compute-Only, ms)\n"
        f"Matched Fair SIMD C Edges Raw ARM64 ({simd_ratio:.2f}× Daily) vs. Scalar C ({scal_ratio:.2f}×)",
        fontsize=9.5,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax3.grid(True, axis="y", which="major", alpha=0.65)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    for bars in (b3_1, b3_2, b3_3, b3_4):
        _annotate(ax3, bars, y_mult=1.24, fontsize=6.3)
    ax3.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.5)

    # ---------------- Panel D: Same-Machine Apple M4 vs Actual StataNow/SE 19.5 ----------------
    ax4 = fig.add_subplot(gs[1, 1])
    b4_data = m4["benchmarks"]
    m4_keys = [
        ("Quarterly LP-OLS\n(T=267, H=20)", "quarterly_lp_common"),
        ("Quarterly LP-IV\n(T=267, H=20)", "quarterly_lp_iv"),
        ("Daily Scale H=48\n(T=12,617, L=12)", "daily_10k_H48_common"),
    ]
    x4 = np.arange(len(m4_keys))
    bw4 = 0.25

    m4_sil = [b4_data[k]["silicon_compute_ms"] for _, k in m4_keys]
    m4_scal = [b4_data[k]["c_compute_ms"] for _, k in m4_keys]
    m4_st = [b4_data[k]["stata_compute_ms"] for _, k in m4_keys]

    b4_1 = ax4.bar(x4 - bw4, m4_sil, width=bw4, color=c_sil, label=f"Raw ARM64 ({bin_kib:.2f} KiB)")
    b4_2 = ax4.bar(x4, m4_scal, width=bw4, color=c_c, label="Scalar-Reduction C -O3")
    b4_3 = ax4.bar(x4 + bw4, m4_st, width=bw4, color=c_st, label="StataNow/SE 19.5 (lpirf/ivlpirf)")

    ax4.set_yscale("log")
    ax4.set_ylim(0.02, 55000)
    ax4.set_xticks(x4)
    ax4.set_xticklabels([lbl for lbl, _ in m4_keys], fontsize=8.5, fontweight="bold")
    ax4.set_ylabel("Compute-Only Latency (ms, log scale)", fontsize=9.0, fontweight="bold")
    ax4.set_title(
        "D. Same-Machine Apple M4 vs. Actual StataNow/SE 19.5 (Compute-Only, ms)\n"
        "940× Faster on Daily H=48 | 1,290×–6,234× Faster on Quarterly",
        fontsize=9.5,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax4.grid(True, axis="y", which="major", alpha=0.65)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    for bars in (b4_1, b4_2, b4_3):
        _annotate(ax4, bars, y_mult=1.22, fontsize=7.3)
    ax4.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.8)

    fig.suptitle(
        f"lp-silicon: Jorda (2005) Local Projections & Stock-Watson (2018) LP-IV "
        f"in {bin_kib:.2f} KiB Raw ARM64 + NEON",
        fontsize=12.2,
        fontweight="bold",
        color="#0F172A",
        y=0.975,
    )
    fig.subplots_adjust(top=0.90, bottom=0.09, left=0.06, right=0.98)

    out_path = REPO_ROOT / "assets" / "benchmark_lp.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
