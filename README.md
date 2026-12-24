<div align="center">

# lp-silicon

**Jordà (2005) Local Projections & Stock–Watson (2018) LP-IV in Pure Raw ARM64 + NEON Machine Code — Zero Compiler, Zero `libc`, Zero `libm`, `16.24 KiB`**

[![Architecture](https://img.shields.io/badge/ISA-Apple%20Silicon%20ARM64%20%2B%20NEON-0F6B5E?style=flat-square)](#5-inside-the-16631-byte-binary-mach-o--live-neon-disassembly)
[![Binary Size](https://img.shields.io/badge/Executable-16.24%20KiB%20(1%2C508%20instrs)-C78B2B?style=flat-square)](#5-inside-the-16631-byte-binary-mach-o--live-neon-disassembly)
[![Parity Class A](https://img.shields.io/badge/StataNow%2019.5%20Parity-Class%20A%20(%3C%201e--12)-1E2924?style=flat-square)](#3-17-digit-verification-against-actual-statanowse-195-lpirf--ivlpirf)
[![Speedup](https://img.shields.io/badge/vs.%20StataNow%20lpirf-940%C3%97%20Compute%20%7C%20751%C3%97%20E2E-B84A39?style=flat-square)](#1-headline-benchmarks-actual-statanowse-195-vs-matched-c--o3-vs-raw-arm64)
[![License: MIT](https://img.shields.io/badge/License-MIT-4C6A78?style=flat-square)](LICENSE)

![lp-silicon](assets/header.jpg)

</div>

**`lp-silicon` emits a complete, standalone `16,631-byte` (`16.24 KiB`) macOS Apple Silicon Mach-O executable directly from Python stdlib—zero `clang`, zero `as`, zero `ld`, zero `codesign`, zero `libc`, zero `libm` (`nm -u` is empty)—implementing:**

- **Jordà (2005) Local Projections (`LP-OLS`)** across arbitrary horizons $h = 0, \dots, H$ with both **horizon-specific incremental rank-1 $X'X$ downdates** and **common-sample Stata `lpirf` parity mode**.
- **Stock & Watson (2018) External-Instrument Local Projections (`LP-IV`)** via exact-identified 2SLS $(Z_h' X_h)^{-1} Z_h' y_{+h}$ plus HAC-robust first-stage effective $F$-statistic.
- **Newey–West Bartlett HAC standard errors** via an exact **Projected Influence-Score** algebraic reduction ($O(L N)$ instead of $O(L N K^2)$) vectorized with 4-wide unrolled 128-bit NEON (`ldp q` + `fmla.2d`), with explicit bandwidth $L$ (fixed or horizon-adaptive $L_h = h$) and finite-sample $N/(N-K)$ (`dfk`) controls.
- **Montiel Olea & Plagborg-Møller (2021) lag-augmented inference** ($p+1$ lags with $L = 0$ Eicker–Huber–White robust SEs, matching Stata `lpirf ..., adjust vce(robust)`).
- **Moving-Block Bootstrap** via $O(1)$ sliding-window **Block-Gram Sufficient Statistics** and a deterministic XorShift64* PRNG (`1,000` replications × `21` horizons = `21,000` local projections in `5.89 ms` on Apple M5).
- **17-significant-digit IEEE-754 FP64 output** (`[-]D.DDDDDDDDDDDDDDDDe±DD`) and Apple Silicon hardware cycle-counter compute timing (`MRS CNTVCT_EL0` / `CNTFRQ_EL0`), all via direct XNU kernel traps (`svc #0x80`).

![Real US Macro IRF and 4-Way Compute Latency Benchmark](assets/benchmark_lp.png)

---

## Contents

1. [Headline Benchmarks: Actual StataNow/SE 19.5 vs. Matched C `-O3` vs. Raw ARM64](#1-headline-benchmarks-actual-statanowse-195-vs-matched-c--o3-vs-raw-arm64)
2. [Algorithmic Architecture & Why Raw NEON Beats Strict-IEEE `clang -O3`](#2-algorithmic-architecture--why-raw-neon-beats-strict-ieee-clang--o3)
3. [17-Digit Verification Against Actual StataNow/SE 19.5 `lpirf` & `ivlpirf`](#3-17-digit-verification-against-actual-statanowse-195-lpirf--ivlpirf)
4. [Apple M5 Full Workload Matrix (Compute-Only, End-to-End, Peak RSS)](#4-apple-m5-full-workload-matrix-compute-only-end-to-end-peak-rss)
5. [Inside the `16,631-Byte` Binary: Mach-O & Live NEON Disassembly](#5-inside-the-16631-byte-binary-mach-o--live-neon-disassembly)
6. [Primary-Source Public FRED Datasets & SHA-256 Receipts](#6-primary-source-public-fred-datasets--sha-256-receipts)
7. [Honest Scope, Not Supported, and Where `lp-silicon` Loses](#7-honest-scope-not-supported-and-where-lp-silicon-loses)
8. [Reproduce Everything Locally](#8-reproduce-everything-locally)

---

## 1. Headline Benchmarks: Actual StataNow/SE 19.5 vs. Matched C `-O3` vs. Raw ARM64

All numbers below are measured head-to-head on the **exact same Apple M4 (`macOS arm64`, 16 GB RAM)** against **StataNow/SE 19.5** (`lpirf 1.0.2`, `ivlpirf 1.0.2`) and a **matched-algorithm `clang -O3 -mcpu=native` C baseline** (`baselines/c/lp_bench.c` implementing the exact same incremental $Z'X$ downdate, projected influence-score HAC, and block-Gram bootstrap). Compute-only and end-to-end latencies are reported separately (`benchmarks/results_stata_mm4.json`).

| Real FRED Workload (Same Apple M4 Host) | Metric | Raw ARM64 `silicon_lp` (`16.24 KiB`) | Matched `clang -O3` `c_lp` (Same Algo) | Actual StataNow/SE 19.5 (`lpirf` / `ivlpirf`) | Speedup vs. `clang -O3` | Speedup vs. StataNow/SE |
|---|---|---:|---:|---:|---:|---:|
| **A. Daily FRED Scale Panel (`H = 48`)**<br>`T = 12,617` trading days · `K = 18` · HAC `L = 12` (Common Sample) | Compute-Only<br>End-to-End | **7.18 ms**<br>**9.16 ms** | 13.94 ms<br>15.88 ms | 6,751.0 ms<br>6,875.6 ms | **1.94×**<br>**1.73×** | **940×**<br>**751×** |
| **B. Daily FRED Scale Panel (`H = 48`)**<br>`T = 12,617` · `K = 18` · HAC `L = 12` (Incremental Rank-1 Downdate) | Compute-Only<br>End-to-End | **9.29 ms**<br>**11.32 ms** | 16.23 ms<br>18.09 ms | —<br>— | **1.75×**<br>**1.60×** | — |
| **C. Quarterly FRED US Macro LP-OLS (`H = 20`)**<br>`T = 267` quarters (`1959Q1–2026Q3`) · `K = 18` · HAC `L = 8` | Compute-Only<br>End-to-End | **0.061 ms**<br>1.70 ms | 0.078 ms<br>**1.68 ms** | 79.0 ms<br>125.5 ms | **1.28×**<br>0.99× *(tie)* | **1,290×**<br>**73.7×** |
| **D. Quarterly FRED US Macro LP-IV (`H = 20`)**<br>`T = 267` · `K = 18` · HAC `L = 8` (`ivlpirf`) | Compute-Only<br>End-to-End | **0.088 ms**<br>**1.68 ms** | 0.115 ms<br>1.68 ms | 550.0 ms<br>625.1 ms | **1.30×**<br>1.00× *(tie)* | **6,234×**<br>**373×** |

> **Why compute-only vs. end-to-end both matter:** On tiny quarterly series (`T = 267`), OS `execve` startup (`~1.6 ms`) dwarfs `0.061 ms` of arithmetic, so `silicon_lp` and `c_lp` tie end-to-end (`1.70 ms` vs. `1.68 ms`) while beating StataNow/SE batch by `73.7×–373×`. Once the workload grows to `12,617` real daily observations across `49` horizons (`H = 48`), raw ARM64 finishes in **`7.18 ms` compute (`9.16 ms` E2E)**—**`1.94×` faster than matched `clang -O3`** and **`940×` faster than StataNow/SE `lpirf` compute-only (`6,751 ms`)**.

---

## 2. Algorithmic Architecture & Why Raw NEON Beats Strict-IEEE `clang -O3`

```mermaid
flowchart LR
    A["C2SLP001 Binary<br/>(y, X, optional z)"] -->|"XNU svc #0x80<br/>open + lseek + mmap"| B["Stage 1: Initial Z'X<br/>4-Wide NEON fmla.2d<br/>(+ LP-IV First-Stage F)"]
    B --> C["Stage 2: Horizon Loop h=0..H<br/>O(K^2) Rank-1 Downdate<br/>or Shared Common Inverse"]
    C --> D["Stage 3: Projected Score<br/>w_proj = r0' Z, psi = w_proj * u<br/>O(L*N) NEON Bartlett HAC"]
    D --> E["Stage 4 (Optional):<br/>Block-Gram Sufficient Stats<br/>Moving-Block Bootstrap"]
    E --> F["Stage 5: Zero-libc<br/>17-Digit FP64 stdout<br/>+ CNTVCT_EL0 Timer"]
```

Three design decisions drive both accuracy and throughput:

1. **Unified LP-OLS & Exact-Identified LP-IV Kernel:** For exact-identified LP-IV (1 endogenous shock $s_t$, 1 external instrument $z_t$, $K-1$ exogenous controls $W_t$), $Z = [z_t, W_t]$ and $X = [s_t, W_t]$ are both $N_h \times K$, so 2SLS simplifies algebraically to $\hat{\delta}_h = (Z_h' X_h)^{-1} Z_h' y_{+h}$ with structural residuals $\hat{u}_{t+h} = y_{t+h} - X_h \hat{\delta}_h$ and IV scores $g_{t,h} = z_t \hat{u}_{t+h}$. Setting $Z = X$ recovers LP-OLS identically with zero duplicated code paths.
2. **Incremental Rank-1 $Z'X$ Downdate (or Shared Common Inverse):**
   - Under **horizon-specific samples** ($N_h = T - h$, standard Jordà 2005 / `statsmodels`), moving from $h-1$ to $h$ drops only row $T - h$:
     $$(Z'X)_h = (Z'X)_{h-1} - z_{T-h} x_{T-h}'$$
     turning an $O(N_h K^2)$ rebuild per horizon into an $O(K^2)$ update.
   - Under **common samples** ($N_h = T - H$, exact Stata `lpirf`/`ivlpirf` convention), $(Z'X)^{-1}$ and $w_{\text{proj}}$ are computed **once** at $h = 0$ and reused across all $H+1$ horizons.
3. **Exact Projected Influence-Score Newey–West Bartlett HAC:**
   Let $r_0' = e_0' (Z_h' X_h)^{-1}$ be row 0 of the inverse Gram matrix and $\psi_{t,h} = (r_0' z_t)\hat{u}_{t+h}$. Then:
   $$e_0' (Z_h' X_h)^{-1} \hat{\Omega}_{h,L} (X_h' Z_h)^{-1} e_0 = \sum_{t=0}^{N_h-1} \psi_{t,h}^2 + 2 \sum_{\ell=1}^{L_h} \left(1 - \frac{\ell}{L_h + 1}\right) \sum_{t=\ell}^{N_h-1} \psi_{t,h} \psi_{t-\ell,h}$$
   This is an **exact algebraic identity** (not an approximation) that cuts HAC work from $O(L N K^2)$ to $O(L N)$—a $K^2 = 324\times$ reduction at $K = 18$—and maps every lag $\ell = 1 \dots L_h$ onto a single 4-wide NEON dot product.
4. **Why Raw ARM64 Beats Strict-IEEE `clang -O3 -mcpu=native` by `1.75×–1.94×`:**
   Because our C baseline compiles **without** `-ffast-math` (to preserve strict IEEE-754 parity), `clang -O3` cannot re-associate sequential scalar FP64 accumulations (`s += a[i] * b[i]`) across SIMD lanes and remains bound by the 3–4 cycle scalar `fmadd` latency chain. `silicon_lp` explicitly unrolls dual 128-bit NEON accumulators (`v0`, `v1`, 4 FP64 lanes per loop iteration via `ldp q` + `fmla.2d`), saturating Apple Silicon's FP64 FMA pipes while keeping relative error `< 1e-12` on quarterly macro series and `< 5.6e-10` across 12,617 daily rows.

---

## 3. 17-Digit Verification Against Actual StataNow/SE 19.5 `lpirf` & `ivlpirf`

**Parity Class Declaration:**
- **Class A (Closed-Form Linear Estimators — LP-OLS, Lag-Augmented EHW, Exact-Identified LP-IV):** Verified `< 1e-11` relative error across all 21 quarterly horizons (`< 1e-9` across all 49 horizons on the 12,617-row daily panel) against live **StataNow/SE 19.5**, **`statsmodels 0.15.0`**, and **`clang -O3`**.
- **Class C (Moving-Block Bootstrap, `B = 1,000` draws):** Verified `< 1.3e-11` relative error against `statsmodels` and `clang -O3` under shared deterministic XorShift64* block draws.

### Summary Across All 4 Live StataNow/SE 19.5 Oracles (`benchmarks/results_stata_mm4.json`)

| Specification (Real Primary-Source FRED Data) | StataNow/SE 19.5 Command | Horizons | Max `beta_h` Rel. Error | Max `se_h` Rel. Error | Parity Class |
|---|---|---:|---:|---:|---|
| **1. Quarterly Macro LP-OLS** (`fred_macro_lp_common.bin`) | `lpirf dgdp, exog(ffr L(1/4).ffr L(1/4).inf L(1/4).unrate) lags(1/4) step(21) vce(hac nwest 8)` | `h = 0..20` (`21`) | **`4.96e-13`** | **`3.04e-13`** | **Class A** |
| **2. Lag-Augmented Inference** (`fred_macro_lp_lagaug.bin`) | `lpirf dgdp, exog(ffr L(1/5).ffr L(1/5).inf L(1/5).unrate) lags(1/4) adjust step(21) vce(robust)` | `h = 0..20` (`21`) | **`7.48e-13`** | **`5.53e-13`** | **Class A** |
| **3. Stock–Watson LP-IV** (`fred_macro_lpiv.bin`) | `set type double; ivlpirf dgdp, endogenous(ffr = tb3ms) lags(1/4) exog(L(1/4).inf L(1/4).unrate) step(20) vce(hac nwest 8)` | `h = 0..20` (`21`) | **`4.68e-13`** | **`9.70e-14`** | **Class A** |
| **4. High-Freq Daily Scale** (`fred_daily_lp_10k_common.bin`) | `lpirf dgs10, exog(dgs2 L(1/4).dgs2 L(1/4).dff L(1/4).ret_nq) lags(1/4) step(49) vce(hac nwest 12)` | `h = 0..48` (`49`) | **`4.34e-11`** | **`5.54e-10`** | **Class A** |

> **Audit Discovery in StataNow/SE 19.5 `ivlpirf.ado`:** Under Stata's default `set type float`, `ivlpirf` constructs intermediate `tempvar` vectors inside `gmm` in 32-bit `float`, causing up to `4.10e-7` relative drift in point estimates (`1.76e-8` in SEs). Running `set type double` before `ivlpirf` restores full IEEE-754 binary64 precision—bringing agreement with `silicon_lp`, `c_lp`, and Python 2SLS down to **`4.68e-13`** (`beta`) and **`9.70e-14`** (`se_hac`), including **`4.26e-16`** (2 ULPs) at `h = 1`!

### Selected Horizon Verification Table: Quarterly FRED LP-OLS (`h = 0..20`)

| Horizon `h` | StataNow/SE `lpirf` `beta_h` | Raw ARM64 `silicon_lp` `beta_h` | Rel. Err (`beta`) | StataNow/SE `se_hac` | Raw ARM64 `se_hac` | Rel. Err (`se`) |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `+1.184996499828` | `+1.184996499828` | `3.00e-14` | `0.356082351809` | `0.356082351809` | `6.78e-14` |
| `1` | `+0.459352820028` | `+0.459352820028` | `8.18e-14` | `0.244350506804` | `0.244350506804` | `1.52e-13` |
| `2` | `-0.776549131551` | `-0.776549131551` | `1.59e-14` | `0.372587831012` | `0.372587831012` | `9.03e-14` |
| `4` | `-0.425971440229` | `-0.425971440229` | `4.39e-14` | `0.267472118666` | `0.267472118666` | `1.13e-13` |
| `8` | `-0.605079030424` | `-0.605079030424` | `2.35e-14` | `0.220204684034` | `0.220204684034` | `2.72e-13` |
| `12` | `+0.067123523315` | `+0.067123523315` | `6.16e-14` | `0.269681745746` | `0.269681745746` | `1.77e-13` |
| `16` | `+0.594633890553` | `+0.594633890553` | `1.42e-14` | `0.257798407642` | `0.257798407642` | `8.74e-14` |
| `20` | `+0.159456234205` | `+0.159456234205` | `8.18e-15` | `0.194827757239` | `0.194827757239` | `9.62e-14` |

---

## 4. Apple M5 Full Workload Matrix (Compute-Only, End-to-End, Peak RSS)

Measured locally on **Apple M5 (24 GB RAM)** (`benchmarks/results_m5.json`), reporting internal compute-only latency, full process end-to-end latency, and peak RSS (`/usr/bin/time -l`):

| Workload | `silicon_lp` Compute / E2E (RSS) | Matched `clang -O3` Compute / E2E | Python `statsmodels` Compute / E2E | Compute Speedup vs. `statsmodels` |
|---|---:|---:|---:|---:|
| **Quarterly GDP LP-OLS (Incremental)** (`T=267, H=20`) | **0.126 ms** / 2.10 ms (`1.44 MiB`) | 0.159 ms / 1.92 ms | 4.09 ms / 687.4 ms | **32.5×** *(327× E2E)* |
| **Quarterly GDP LP-OLS (Common)** (`T=267, H=20`) | **0.063 ms** / 1.93 ms (`1.44 MiB`) | 0.080 ms / 1.87 ms | 4.05 ms / 602.4 ms | **64.3×** *(312× E2E)* |
| **Quarterly Lag-Augmented EHW** (`T=266, K=22, L=0`) | **0.061 ms** / 1.87 ms (`1.42 MiB`) | 0.077 ms / 1.77 ms | 3.79 ms / 598.7 ms | **62.1×** *(320× E2E)* |
| **Quarterly Stock–Watson LP-IV** (`T=267, K=18, F=119.5`) | **0.080 ms** / 1.88 ms (`1.44 MiB`) | 0.105 ms / 1.82 ms | 1.47 ms / 597.9 ms | **18.4×** *(318× E2E)* |
| **Quarterly 1,000-Draw Moving-Block Bootstrap** (`21,000` LPs) | **5.89 ms** / 8.66 ms (`2.73 MiB`) | 6.74 ms / 8.69 ms | 38.06 ms / 642.9 ms | **6.46×** *(74.2× E2E)* |
| **Daily Scale `H=48` Incremental** (`T=12,617, L=12`) | **8.56 ms** / 10.82 ms (`3.52 MiB`) | 15.40 ms / 17.47 ms | 138.90 ms / 760.6 ms | **16.2×** *(70.3× E2E)* |
| **Daily Scale `H=48` Common** (`T=12,617, L=12`) | **7.30 ms** / 9.53 ms (`3.52 MiB`) | 13.12 ms / 15.19 ms | 135.67 ms / 734.9 ms | **18.6×** *(77.1× E2E)* |
| **Daily 1,000-Draw Moving-Block Bootstrap** (`T=12,617, 21k` LPs) | 226.55 ms / 229.46 ms (`70.89 MiB`) | **224.33 ms** / 227.31 ms | — *(naive ~minutes)* | *0.99× vs C (tie)* |

---

## 5. Inside the `16,631-Byte` Binary: Mach-O & Live NEON Disassembly

- **Total signed Mach-O size:** `16,631 bytes` (`16.24 KiB`, half the `32 KiB` ceiling)
- **Raw instruction count:** `1,508` 32-bit AArch64 words (`6,032 B` `__text`, `256 B` `__const` rodata)
- **128-bit NEON SIMD instructions:** `54` (`ldp q`, `stp q`, `fmla.2d`, `fmls.2d`, `fmul.2d`, `fadd.2d`, `faddp.2d`, `dup.2d`, `eor.16b`)
- **Undefined external symbols (`nm -u build/silicon_lp`):** `no symbols` (zero `libc`, zero `libm`)
- **Code signature (`codesign -vvv build/silicon_lp`):** `valid on disk / satisfies its Designated Requirement` (inline SHA-256 `LC_CODE_SIGNATURE`)

Live `otool -tv build/silicon_lp` excerpt from the 4-wide unrolled NEON FP64 dot-product kernel (`_dot_f64_neon`) driving both $Z'X$ and every Bartlett HAC lag $\ell$:

```asm
0000000100002310    eor.16b v1, v1, v1
0000000100002314    cmp     x2, #0x4
0000000100002318    b.lo    0x100002334
000000010000231c    ldp     q2, q3, [x0], #0x20    ; 4x FP64 load from a[]
0000000100002320    ldp     q4, q5, [x1], #0x20    ; 4x FP64 load from b[]
0000000100002324    fmla.2d v0, v2, v4             ; acc0 += a[0..1] * b[0..1]
0000000100002328    fmla.2d v1, v3, v5             ; acc1 += a[2..3] * b[2..3]
000000010000232c    sub     x2, x2, #0x4
0000000100002330    b       0x100002314
0000000100002334    fadd.2d v0, v0, v1
...
0000000100002350    faddp.2d d0, v0                ; horizontal 2D -> scalar FP64
```

### `C2SLP001` Binary ABI (64-Byte Header + 16-Byte-Aligned FP64 Columns)

| Offset | Field (`uint64_t` LE) | Description |
|---:|---|---|
| `0` | `magic` | `"C2SLP001"` |
| `8` | `T` | Total post-lag observations (`T_stride = (T + 1) & ~1`) |
| `16` | `K` | Regressors (`1 <= K <= 32`; col 0 = impulse $s_t$, cols `1..K-1` = controls + const) |
| `24` | `H` | Maximum horizon (computes $h = 0, \dots, H$) |
| `32` | `hac_lag` | Newey–West Bartlett lag $L$ (`0` = EHW HC0/HC1 for lag-augmented inference) |
| `40` | `flags` | Bit 0: `COMMON_SAMPLE` · Bit 1: `DFK` (`N/(N-K)`) · Bit 2: `LPIV` · Bit 3: `HAC_HORIZON` ($L_h = h$) |
| `48` | `n_boot` | Moving-block bootstrap replications (`0` = disabled) |
| `56` | `boot_block` | Moving-block length $b$ |

Followed by column-major FP64 arrays padded to `T_stride`: `y[T_stride]`, `X[0..K-1][T_stride]`, and (when `FLAG_LPIV` is set) `z[T_stride]`.

---

## 6. Primary-Source Public FRED Datasets & SHA-256 Receipts

All datasets are downloaded directly from the Federal Reserve Bank of St. Louis's public CSV endpoint (`https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES>`, `$0.00`, zero API keys) by `scripts/build_data.py` and verified against SHA-256 receipts in `data/manifest.json`:

- **Quarterly US Macro Panel (`1959Q1–2026Q3`, `271` quarters):** `GDPC1` (Real GDP), `CPIAUCSL` (CPI), `FEDFUNDS` (Federal Funds Rate), `UNRATE` (Unemployment Rate), `TB3MS` (3-Month T-Bill). Annualized real GDP growth (`400 * Δln GDPC1`) and CPI inflation (`400 * Δln CPIAUCSL`) yield well-conditioned design matrices ($\kappa(X'X) \approx 9.8 \times 10^3$).
- **High-Frequency Daily US Macro-Financial Panel (`1976-06-02` to `2026-12-22`, `12,621` trading days):** `DGS10` (10Y Treasury), `DGS2` (2Y Treasury), `DFF` (Daily Effective Fed Funds), `DTB3` (3M T-Bill), `NASDAQCOM` (NASDAQ Composite daily log return).

> **Identification Disclosure:** In `fred_macro_lpiv.bin`, instrumenting `FEDFUNDS` with contemporaneous `TB3MS` (`FS_FSTAT = 119.53`) is strictly a **numerical LP-IV parity benchmark** against StataNow `ivlpirf` and Python 2SLS—**not** a claim that 3-month Treasury yields identify exogenous monetary policy shocks.

---

## 7. Honest Scope, Not Supported, and Where `lp-silicon` Loses

- **Not Supported:**
  - Over-identified LP-IV (multiple instruments $m > 1$ / two-step GMM) — current kernel handles exact-identified single-instrument LP-IV (`1` endogenous shock, `1` external instrument).
  - Panel fixed-effects local projections, Driscoll–Kraay spatial-HAC SEs, or simultaneous sup-t confidence bands (Montiel Olea & Plagborg-Møller 2019).
  - Automatic data-driven bandwidth selection (Andrews 1991 / Newey–West 1994 plug-in) or pre-whitened VAR-HAC; bandwidth $L$ is an explicit contract input.
  - Design matrices with $K > 32$ regressors or severely ill-conditioned raw trending levels ($\kappa(X'X) > 10^{10}$ without differencing or QR/SVD).
  - Missing-value (`NaN`) masking inside the kernel; series alignment and lag packing happen on the host (`scripts/build_data.py`).
- **Where `lp-silicon` Loses or Ties:**
  - **Tiny end-to-end runs (`T = 267`):** Process launch dominates (`~1.7 ms`), so `silicon_lp` and matched `clang -O3` tie (`0.99×–1.00×`).
  - **Memory-bandwidth-bound large bootstrap (`daily_10k_boot_1000`, `70.9 MiB` working set):** Streaming 12,600 precomputed block-Gram matrices from unified RAM saturates memory bandwidth, so `silicon_lp` (`226.6 ms`) and `clang -O3` (`224.3 ms`) tie within `1%` (`0.99×`).
  - **Dense large-$K$ regimes ($K \gg 32$):** Apple Accelerate / SME2 BLAS will outperform single-threaded NEON once $K^3$ matrix inversion dominates.

---

## 8. Reproduce Everything Locally

```bash
# 1. Run all 6 local verification gates (build silicon_lp, compile c_lp, ruff, pytest, SHA-256 manifest):
bash scripts/verify.sh

# 2. Run the standalone 16.24 KiB raw ARM64 binary directly on real FRED data:
./build/silicon_lp data/fred_macro_lp_gdp.bin
./build/silicon_lp data/fred_macro_lpiv.bin
./build/silicon_lp data/fred_daily_lp_10k.bin

# 3. Rebuild fresh FRED datasets from public CSVs (optional — binaries + manifest already included):
uv run --with numpy,pandas python3 scripts/build_data.py

# 4. Run full 3-way local Apple Silicon benchmark & regenerate assets/benchmark_lp.png:
uv run --with numpy,statsmodels python3 benchmarks/bench_m5.py
uv run --with numpy,matplotlib python3 benchmarks/plot_benchmark.py
```

---

## References

- Jordà, Ò. (2005). Estimation and inference of impulse responses by local projections. *American Economic Review*, 95(1), 161–182.
- Stock, J. H., & Watson, M. W. (2018). Identification and estimation of dynamic causal effects in macroeconomics using external instruments. *The Economic Journal*, 128(610), 917–948.
- Montiel Olea, J. L., & Plagborg-Møller, M. (2021). Local projection inference is simpler and more robust than you think. *Econometrica*, 89(4), 1789–1823.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
