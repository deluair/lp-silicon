<div align="center">

# lp-silicon

**Jordà (2005) Local Projections & Stock–Watson (2018) LP-IV in Pure Raw ARM64 + NEON Machine Code — Zero Compiler, Zero `libc`, Zero `libm`, `16.24 KiB`**

[![Architecture](https://img.shields.io/badge/ISA-Apple%20Silicon%20ARM64%20%2B%20NEON-0F6B5E?style=flat-square)](#5-inside-the-16631-byte-binary-mach-o--live-neon-disassembly)
[![Binary Size](https://img.shields.io/badge/Executable-16.24%20KiB%20(1%2C588%20instrs)-C78B2B?style=flat-square)](#5-inside-the-16631-byte-binary-mach-o--live-neon-disassembly)
[![Parity Class A](https://img.shields.io/badge/StataNow%2019.5%20Parity-Class%20A%20(%E2%89%A41e--11%20Q%20%7C%20%E2%89%A45.5e--10%20D)-1E2924?style=flat-square)](#3-17-digit-verification-against-actual-statanowse-195-lpirf--ivlpirf)
[![Speedup](https://img.shields.io/badge/vs.%20StataNow%20lpirf-940%C3%97%20Compute%20%7C%20751%C3%97%20E2E-B84A39?style=flat-square)](#1-headline-benchmarks-actual-statanowse-195-vs-scalar-reduction-c--o3-vs-raw-arm64)
[![License: MIT](https://img.shields.io/badge/License-MIT-4C6A78?style=flat-square)](LICENSE)

![lp-silicon](assets/header.jpg)

</div>

**`lp-silicon` emits a complete, standalone `16,631-byte` (`16.24 KiB`) macOS Apple Silicon Mach-O executable directly from Python stdlib—zero `clang`, zero `as`, zero `ld`, zero `codesign`, zero `libc`, zero `libm` (`nm -u` is empty)—implementing:**

- **Jordà (2005) Local Projections (`LP-OLS`)** across arbitrary horizons $h = 0, \dots, H$ with both **horizon-specific incremental rank-1 $X'X$ downdates** and **common-sample Stata `lpirf` parity mode**.
- **Stock & Watson (2018) External-Instrument Local Projections (`LP-IV`)** via exact-identified 2SLS $(Z_h' X_h)^{-1} Z_h' y_{+h}$ plus HAC-robust first-stage effective $F$-statistic.
- **Newey–West Bartlett HAC standard errors** via an exact **Projected Influence-Score** algebraic reduction ($O(L N)$ instead of $O(L N K^2)$) vectorized with two 2-lane 128-bit NEON vector accumulators (`ldp q` + `fmla.2d`, 4 FP64 lanes per loop iteration), with explicit bandwidth $L$ (fixed or horizon-adaptive $L_h = h$) and finite-sample $N/(N-K)$ (`dfk`) controls.
- **Montiel Olea & Plagborg-Møller (2021) lag-augmented inference** ($p+1$ lags with $L = 0$ Eicker–Huber–White robust SEs, matching Stata `lpirf ..., adjust vce(robust)`).
- **Moving-Block Bootstrap** via $O(1)$ sliding-window **Block-Gram Sufficient Statistics** and a deterministic XorShift64* PRNG (`1,000` replications × `21` horizons = `21,000` local projections in `5.17 ms` on Apple M5 Max, counting only valid non-singular draws `BOOT_VALID`).
- **Hardened zero-`libc` runtime**: overflow-safe header/payload validation, non-finite input rejection (`NaN`/`±Inf`), checked `mmap` syscalls, non-finite-safe 17-digit FP64 output (`nan`/`inf`/`-inf` handled cleanly without hangs), and Apple Silicon hardware cycle-counter compute timing (`MRS CNTVCT_EL0` / `CNTFRQ_EL0`), all via direct XNU kernel traps (`svc #0x80`).

![Real US Macro IRF and Same-Machine Latency Benchmarks](assets/benchmark_lp.png)

---

## Contents

1. [Headline Benchmarks: Actual StataNow/SE 19.5 vs. Scalar-Reduction C `-O3` vs. Raw ARM64](#1-headline-benchmarks-actual-statanowse-195-vs-scalar-reduction-c--o3-vs-raw-arm64)
2. [Algorithmic Architecture: Reassociated NEON vs. Scalar-Reduction C vs. Matched SIMD C](#2-algorithmic-architecture-reassociated-neon-vs-scalar-reduction-c-vs-matched-simd-c)
3. [17-Digit Verification Against Actual StataNow/SE 19.5 `lpirf` & `ivlpirf`](#3-17-digit-verification-against-actual-statanowse-195-lpirf--ivlpirf)
4. [Apple M5 Max Interleaved 4-Way Matrix & Live Fair-C Audit (Raw ARM64 vs. SIMD C vs. Scalar C vs. Python)](#4-apple-m5-max-interleaved-4-way-matrix--live-fair-c-audit-raw-arm64-vs-simd-c-vs-scalar-c-vs-python)
5. [Inside the `16,631-Byte` Binary: Mach-O & Live NEON Disassembly](#5-inside-the-16631-byte-binary-mach-o--live-neon-disassembly)
6. [Primary-Source Public FRED Datasets, Data Gaps & SHA-256 Provenance](#6-primary-source-public-fred-datasets-data-gaps--sha-256-provenance)
7. [Honest Scope, Econometric & Numerical Caveats, and Where `lp-silicon` Loses](#7-honest-scope-econometric--numerical-caveats-and-where-lp-silicon-loses)
8. [Reproduce Everything Locally](#8-reproduce-everything-locally)

---

## 1. Headline Benchmarks: Actual StataNow/SE 19.5 vs. Scalar-Reduction C `-O3` vs. Raw ARM64

All numbers in this table were measured head-to-head on the **exact same Apple M4 (`macOS arm64`, 16 GB RAM)** against **StataNow/SE 19.5** (`lpirf 1.0.2`, `ivlpirf 1.0.2`) and the **Scalar-Reduction C `-O3 -mcpu=native` baseline** (`baselines/c/lp_bench.c`, same high-level algorithms but strict left-to-right scalar accumulation). Compute-only and end-to-end latencies are reported separately (`benchmarks/results_stata_mm4.json`). For the live **Apple M5 Max Fair-C audit** against **Matched 2-Accumulator NEON SIMD C (`baselines/c/lp_bench_simd.c`, `-O3 -mcpu=native`, strict IEEE-754)**—where matched NEON-C edges raw ARM64 across all 8 workloads (`0.97×` daily, `0.58×–0.90×` quarterly)—see [Section 4](#4-apple-m5-max-interleaved-4-way-matrix--live-fair-c-audit-raw-arm64-vs-simd-c-vs-scalar-c-vs-python).

| Real FRED Workload (Same Apple M4 Host) | Metric | Raw ARM64 `silicon_lp` (`16.24 KiB`) | Scalar-Reduction `clang -O3` `c_lp` | Actual StataNow/SE 19.5 (`lpirf` / `ivlpirf`) | vs. Scalar-Reduction C | vs. StataNow/SE |
|---|---|---:|---:|---:|---:|---:|
| **A. Daily FRED Scale Panel (`H = 48`)**<br>`T = 12,617` trading days · `K = 18` · HAC `L = 12` (Common Sample) | Compute-Only<br>End-to-End | **7.18 ms**<br>**9.16 ms** | 13.94 ms<br>15.88 ms | 6,751.0 ms<br>6,875.6 ms | **1.94×**<br>**1.73×** | **940×**<br>**751×** |
| **B. Daily FRED Scale Panel (`H = 48`)**<br>`T = 12,617` · `K = 18` · HAC `L = 12` (Incremental Rank-1 Downdate) | Compute-Only<br>End-to-End | **9.29 ms**<br>**11.32 ms** | 16.23 ms<br>18.09 ms | —<br>— | **1.75×**<br>**1.60×** | — |
| **C. Quarterly FRED US Macro LP-OLS (`H = 20`)**<br>`T = 267` quarters (`1959Q1–2026Q3`) · `K = 18` · HAC `L = 8` | Compute-Only<br>End-to-End | **0.061 ms**<br>1.70 ms | 0.078 ms<br>**1.68 ms** | 79.0 ms<br>125.5 ms | **1.28×**<br>0.99× *(tie)* | **1,290×**<br>**73.7×** |
| **D. Quarterly FRED US Macro LP-IV (`H = 20`)**<br>`T = 267` · `K = 18` · HAC `L = 8` (`ivlpirf`) | Compute-Only<br>End-to-End | **0.088 ms**<br>**1.68 ms** | 0.115 ms<br>1.68 ms | 550.0 ms<br>625.1 ms | **1.30×**<br>1.00× *(tie)* | **6,234×**<br>**373×** |

> **Compute-only vs. end-to-end:** On small quarterly series (`T = 267`), macOS `execve` launch (`~1.7 ms`) dominates `0.061 ms` of math, so native binaries cluster around `1.7 ms` E2E while beating StataNow/SE batch by `73.7×–373×`. At daily scale (`T = 12,617`, `H = 48`), raw ARM64 finishes in **`7.18 ms` compute (`9.16 ms` E2E)**—**`940×` faster than StataNow/SE `lpirf` compute-only (`6,751 ms`)**.

---

## 2. Algorithmic Architecture: Reassociated NEON vs. Scalar-Reduction C vs. Matched SIMD C

```mermaid
flowchart LR
    A["C2SLP001 Binary<br/>(y, X, optional z)"] -->|"XNU svc #0x80<br/>open + lseek + mmap<br/>+ bounds & finiteness check"| B["Stage 1: Initial Z'X<br/>2-Acc NEON fmla.2d<br/>(+ LP-IV First-Stage F)"]
    B --> C["Stage 2: Horizon Loop h=0..H<br/>O(K^2) Rank-1 Downdate<br/>or Shared Common Inverse"]
    C --> D["Stage 3: Projected Score<br/>w_proj = r0' Z, psi = w_proj * u<br/>O(L*N) NEON Bartlett HAC"]
    D --> E["Stage 4 (Optional):<br/>Block-Gram Sufficient Stats<br/>Moving-Block Bootstrap"]
    E --> F["Stage 5: Zero-libc<br/>17-Digit FP64 stdout<br/>+ CNTVCT_EL0 Timer"]
```

Four architectural facts govern accuracy and speed:

1. **Unified LP-OLS & Exact-Identified LP-IV Kernel:** For exact-identified LP-IV (1 endogenous shock $s_t$, 1 external instrument $z_t$, $K-1$ exogenous controls $W_t$), $Z = [z_t, W_t]$ and $X = [s_t, W_t]$ are both $N_h \times K$, so 2SLS simplifies algebraically to $\hat{\delta}_h = (Z_h' X_h)^{-1} Z_h' y_{+h}$ with structural residuals $\hat{u}_{t+h} = y_{t+h} - X_h \hat{\delta}_h$ and IV scores $g_{t,h} = z_t \hat{u}_{t+h}$. Setting $Z = X$ recovers LP-OLS identically.
2. **Incremental Rank-1 $Z'X$ Downdate (or Shared Common Inverse):**
   - Under **horizon-specific samples** ($N_h = T - h$, standard Jordà 2005 / `statsmodels`), moving from $h-1$ to $h$ drops only row $T - h$:
     $$(Z'X)_h = (Z'X)_{h-1} - z_{T-h} x_{T-h}'$$
     turning an $O(N_h K^2)$ rebuild per horizon into an $O(K^2)$ update.
   - Under **common samples** ($N_h = T - H$, exact Stata `lpirf`/`ivlpirf` convention), $(Z'X)^{-1}$ and $w_{\text{proj}}$ are computed **once** at $h = 0$ and reused across all $H+1$ horizons.
3. **Exact Projected Influence-Score Newey–West Bartlett HAC:**
   Let $r_0' = e_0' (Z_h' X_h)^{-1}$ be row 0 of the inverse Gram matrix and $\psi_{t,h} = (r_0' z_t)\hat{u}_{t+h}$. Then:
   $$e_0' (Z_h' X_h)^{-1} \hat{\Omega}_{h,L} (X_h' Z_h)^{-1} e_0 = \sum_{t=0}^{N_h-1} \psi_{t,h}^2 + 2 \sum_{\ell=1}^{L_h} \left(1 - \frac{\ell}{L_h + 1}\right) \sum_{t=\ell}^{N_h-1} \psi_{t,h} \psi_{t-\ell,h}$$
   This is an **exact algebraic identity** cutting HAC work from $O(L N K^2)$ to $O(L N)$ ($324\times$ fewer operations at $K = 18$), mapping every lag $\ell = 1 \dots L_h$ onto a single dot product.
4. **Why Raw ARM64 Beats Scalar-Reduction C (`lp_bench.c`) by `1.76×–1.94×`—and Loses Slightly to Matched Fair NEON-C (`lp_bench_simd.c`):**
   - Disassembly of `build/c_lp` (`clang -O3 -mcpu=native`, strict IEEE-754 without `-ffast-math`) shows that Clang cannot reassociate left-to-right `s += a[i] * b[i]` reductions in `dot_f64`, emitting serial scalar `fmadd` chains.
   - `silicon_lp` breaks that ordered reduction dependency by accumulating into **two independent 2-lane 128-bit NEON vector registers** (`v0`, `v1` = 4 FP64 lanes per pass via `ldp q` + `fmla.2d`), reducing at the end via `fadd.2d` + `faddp.2d`.
   - When C is given the exact same two NEON accumulators via `<arm_neon.h>` in **`baselines/c/lp_bench_simd.c`** (`clang -O3 -mcpu=native`, strict IEEE-754, zero `-ffast-math`), **`c_lp_simd` edges `silicon_lp` on daily scale (`6.325 ms` vs. `6.545 ms`, `0.97×` on Apple M5 Max) and beats it on quarterly problems (`0.036–0.092 ms` vs. `0.057–0.119 ms`, `0.58×–0.77×`) via compiler inlining**, while matching `silicon_lp` to `<= 2.19e-16` (1–2 ULPs). The `1.76×–1.94×` gap against `lp_bench.c` is therefore strictly an **ordered-reduction / reassociation gap**, not an inherent advantage of hand-emitted assembly over vectorized C.

---

## 3. 17-Digit Verification Against Actual StataNow/SE 19.5 `lpirf` & `ivlpirf`

**Parity Class Declaration:**
- **Class A (Closed-Form Linear Estimators — LP-OLS, Lag-Augmented EHW, Exact-Identified LP-IV):**
  - Quarterly panels (`h = 0..20`): verified `<= 7.5e-13` against captured **StataNow/SE 19.5**, `<= 1.5e-12` against **`statsmodels`**, `<= 9.9e-12` against **Scalar-Reduction C**, and `<= 2.2e-16` against **SIMD C** (test gate `< 1e-11`).
  - Daily 12,617-row panel (`h = 0..48`): verified `<= 4.34e-11` (`beta`) / `<= 5.54e-10` (`se_hac`) against **StataNow/SE 19.5**, `<= 3.04e-10` against **`statsmodels`**, `<= 4.51e-10` against **Scalar-Reduction C**, and `<= 2.2e-16` against **SIMD C** (test gate `< 1e-9`).
- **Class C (Moving-Block Bootstrap, `B = 1,000` draws, shared XorShift64* PRNG):** verified `<= 1.30e-11` quarterly and `<= 7.89e-10` daily against Python NumPy (`<= 7.00e-14` against SIMD C).

### Summary Across All 4 Captured StataNow/SE 19.5 Oracles (`benchmarks/results_stata_mm4.json`)

| Specification (Real Primary-Source FRED Data) | StataNow/SE 19.5 Parity Oracle Command | Horizons | Max `beta_h` Rel. Error | Max `se_h` Rel. Error | Parity Class |
|---|---|---:|---:|---:|---|
| **1. Quarterly Macro LP-OLS** (`fred_macro_lp_common.bin`) | `lpirf dgdp, exog(ffr L(1/4).ffr L(1/4).inf L(1/4).unrate) lags(1/4) step(21) vce(hac nwest 8)` | `h = 0..20` (`21`) | **`4.96e-13`** | **`3.04e-13`** | **Class A** |
| **2. Lag-Augmented Inference** (`fred_macro_lp_lagaug.bin`) | `lpirf dgdp, exog(ffr L(1/5).ffr L(1/5).inf L(1/5).unrate) lags(1/4) adjust step(21) vce(robust)` | `h = 0..20` (`21`) | **`7.48e-13`** | **`5.53e-13`** | **Class A** |
| **3. Stock–Watson LP-IV** (`fred_macro_lpiv.bin`) | `set type double; ivlpirf dgdp, endogenous(ffr = tb3ms) lags(1/4) exog(L(1/4).inf L(1/4).unrate) step(20) vce(hac nwest 8) conv_ptol(1e-14) conv_vtol(1e-14)` | `h = 0..20` (`21`) | **`4.68e-13`** | **`9.70e-14`** | **Class A** |
| **4. High-Freq Daily Scale** (`fred_daily_lp_10k_common.bin`) | `lpirf dgs10, exog(dgs2 L(1/4).dgs2 L(1/4).dff L(1/4).ret_nq) lags(1/4) step(49) vce(hac nwest 12)` | `h = 0..48` (`49`) | **`4.34e-11`** | **`5.54e-10`** | **Class A** |

> **Stata `ivlpirf` Parity vs. Timing Recipe Disclosure:** Because Stata's `ivlpirf` delegates to iterative `gmm` and defaults to 32-bit `float` intermediate variables under `set type float`, the full-precision parity oracle (`benchmarks/bench_stata_mm4.py`) sets **both** `set type double` **and** `conv_ptol(1e-14) conv_vtol(1e-14)`. By contrast, the timed Stata `ivlpirf` benchmark in Section 1 runs under Stata's default `type` and default `gmm` convergence tolerances, so speed and tightened-tolerance parity come from separate invocations.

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

## 4. Apple M5 Max Interleaved 4-Way Matrix & Live Fair-C Audit (Raw ARM64 vs. SIMD C vs. Scalar C vs. Python)

Measured live on **Apple M5 Max (36 GB unified memory, Apple clang 21.0.0 `-O3 -mcpu=native`, strict IEEE-754 — zero `-ffast-math`)** (`benchmarks/results_m5.json`) using **round-robin interleaved runs with warmup** (`25` runs quarterly non-bootstrap, `15` runs quarterly bootstrap & daily `H=48`, `11` runs daily bootstrap; `2` warmups per native engine) and **identical compute timer boundaries** (excluding `mmap`/`calloc`/`free` across all three native binaries). Python (`baselines/python/lp_statsmodels.py`) uses `statsmodels.OLS` for LP-OLS / first-stage and custom NumPy for LP-IV and moving-block bootstrap.

| Workload | Raw ARM64 `silicon_lp`<br>Compute / E2E (RSS) | Fair NEON-C `c_lp_simd`<br>Compute / E2E | Scalar-Red. C `c_lp`<br>Compute / E2E | Python `statsmodels`/NumPy<br>Compute / E2E | Live Fair-C / ARM64 Ratio<br>(`c_lp_simd` · `c_lp` · `py`) | FP64 Parity (`silicon_lp` vs. `c_lp_simd`)<br>`max_abs` / `max_rel` |
|---|---:|---:|---:|---:|---:|---:|
| **Quarterly GDP LP-OLS (Incremental)** (`T=267, H=20`) | 0.119 ms / 2.76 ms (`1.61 MiB`) | **0.092 ms** / **2.41 ms** | 0.180 ms / 2.51 ms | 3.80 ms / 644.6 ms | **0.77×** · 1.52× · 32.0× *(234× E2E)* | `5.55e-17` / `1.89e-16` |
| **Quarterly GDP LP-OLS (Common)** (`T=267, H=20`) | 0.057 ms / 2.15 ms (`1.61 MiB`) | **0.036 ms** / **2.06 ms** | 0.074 ms / 2.17 ms | 3.78 ms / 637.3 ms | **0.62×** · 1.29× · 66.0× *(297× E2E)* | `1.11e-16` / `1.52e-16` |
| **Quarterly Lag-Augmented EHW** (`T=266, K=22, L=0`) | 0.057 ms / 2.02 ms (`1.61 MiB`) | **0.037 ms** / **1.92 ms** | 0.075 ms / 2.04 ms | 3.82 ms / 623.1 ms | **0.64×** · 1.30× · 66.7× *(308× E2E)* | `1.11e-16` / `2.19e-16` |
| **Quarterly Stock–Watson LP-IV** (`T=267, K=18, F=119.5`) | 0.080 ms / 2.10 ms (`1.61 MiB`) | **0.046 ms** / **2.09 ms** | 0.105 ms / 2.18 ms | 1.40 ms / 605.6 ms | **0.58×** · 1.32× · 17.4× *(288× E2E)* | `1.11e-16` / `1.96e-16` |
| **Quarterly 1,000-Draw Bootstrap** (`21,000` LPs, `240/247` obs) | 5.173 ms / 7.37 ms (`2.91 MiB`) | **4.672 ms** / **6.92 ms** | 7.132 ms / 9.22 ms | 38.93 ms / 653.4 ms | **0.90×** · 1.38× · 7.5× *(88.7× E2E)* | `1.11e-16` / `1.99e-16` |
| **Daily Scale `H=48` Incremental** (`T=12,617, L=12`) | 8.335 ms / 10.96 ms (`3.69 MiB`) | **8.091 ms** / **10.64 ms** | 14.669 ms / 17.13 ms | 137.80 ms / 788.2 ms | **0.97×** · 1.76× · 16.5× *(71.9× E2E)* | `1.11e-16` / `2.14e-16` |
| **Daily Scale `H=48` Common** *(Primary)* (`T=12,617, L=12`) | 6.545 ms / 9.57 ms (`3.69 MiB`) | **6.325 ms** / **9.10 ms** | 12.587 ms / 15.37 ms | 138.23 ms / 828.6 ms | **0.97×** *(0.966×)* · 1.92× · 21.1× *(86.6× E2E)* | `1.11e-16` / `2.16e-16` |
| **Daily 1,000-Draw Bootstrap** (`12,580/12,597` obs, `21k` LPs) | 227.11 ms / 230.69 ms (`71.06 MiB`) | **217.90 ms** / **221.51 ms** | 224.07 ms / 228.47 ms | 737.73 ms / 1,400.5 ms | **0.96×** · 0.99× · 3.2× *(6.1× E2E)* | `1.55e-15` / `7.00e-14` |

> **Honest Apple M5 Max Fair-C Audit Takeaways:**
> - **Fair NEON-C (`c_lp_simd`) wins all 8 workloads (compute & E2E):** `baselines/c/lp_bench_simd.c` is already a genuinely fair, strict IEEE-754 `-O3 -mcpu=native` baseline matching `silicon_lp`'s exact 2-accumulator NEON (`float64x2_t`) reduction tree to 1–2 ULPs (`max_abs <= 1.11e-16`, `max_rel <= 2.19e-16` on all non-daily-boot workloads). Live on Apple M5 Max it edges `silicon_lp` on daily `H=48` (`6.325 ms` vs. `6.545 ms`, **`0.966×`**; `8.091 ms` vs. `8.335 ms`, **`0.971×`**) and beats it comfortably on quarterly workloads (`0.58×–0.90×` compute) because Clang inlines small-`K` `dot_f64_neon` and `axpy_f64_neon` calls rather than issuing `bl` subroutine calls.
> - **Root-cause note on why the prior summary cited `1.94×`:** The previous headline/summary verdict cited `c_lp` (`baselines/c/lp_bench.c`, `13.94 ms` M4 / `12.587 ms` M5 Max, `1.92×–1.94×`), whose plain scalar reduction loop cannot be reassociated by Clang under strict IEEE-754 without explicit NEON accumulators. Comparing against the repo's matched Fair NEON-C baseline (`c_lp_simd`) brings the honest live M5 Max ratio from `1.94×` to **`0.966×` (`0.97×`)**.
> - **Daily 1,000-draw bootstrap:** Across 11 interleaved M5 Max runs (`71.1 MiB` RSS, tight IQR `3.97–16.10 ms`), all three native binaries cluster within ~4% (`217.9–227.1 ms`), with `c_lp_simd` fastest (`0.96×`) and `3.2×` faster compute (`6.1×` E2E) than Python NumPy (`737.7 ms` compute / `1,400.5 ms` E2E).

---

## 5. Inside the `16,631-Byte` Binary: Mach-O & Live NEON Disassembly

- **Total signed Mach-O size:** `16,631 bytes` (`16.24 KiB`, half the `32 KiB` ceiling)
- **Raw instruction count:** `1,588` 32-bit AArch64 words (`6,352 B` `__text`, `288 B` `__const` rodata)
- **128-bit NEON SIMD instructions:** `53` (`ldp q`, `stp q`, `fmla.2d`, `fmls.2d`, `fmul.2d`, `fadd.2d`, `faddp.2d`, `dup.2d`, `eor.16b`)
- **Undefined external symbols (`nm -u build/silicon_lp`, `rc=0`):** `no symbols` (zero `libc`, zero `libm`)
- **Code signature (`codesign -vvv build/silicon_lp`):** `valid on disk / satisfies its Designated Requirement` (inline SHA-256 `LC_CODE_SIGNATURE`)
- **Runtime safety guards:** overflow-safe header/payload validation (exit `4`), checked `open`/`lseek`/`mmap` including anonymous workspace `mmap` (exits `2`/`3`), non-finite input rejection scanning all columns before compute (exit `6`), singular matrix exit (`5`), `NaN`-preserving variance clamp (`b.pl`), non-finite-safe FP64 printer (`nan`/`inf`/`-inf`), and valid-draw bootstrap counting (`BOOT_VALID`).

Live `otool -tv build/silicon_lp` excerpt from the dual-accumulator 128-bit NEON FP64 dot-product kernel (`_dot_f64_neon`):

```asm
0000000100002460    cmp     x2, #0x4
0000000100002464    b.lo    0x100002480
0000000100002468    ldp     q2, q3, [x0], #0x20    ; 4x FP64 load from a[]
000000010000246c    ldp     q4, q5, [x1], #0x20    ; 4x FP64 load from b[]
0000000100002470    fmla.2d v0, v2, v4             ; acc0 += a[0..1] * b[0..1]
0000000100002474    fmla.2d v1, v3, v5             ; acc1 += a[2..3] * b[2..3]
0000000100002478    sub     x2, x2, #0x4
000000010000247c    b       0x100002460
0000000100002480    fadd.2d v0, v0, v1
...
000000010000249c    faddp.2d d0, v0                ; horizontal 2D -> scalar FP64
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

## 6. Primary-Source Public FRED Datasets, Data Gaps & SHA-256 Provenance

All datasets are built from the Federal Reserve Bank of St. Louis's public CSV endpoint (`https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES>`, `$0.00`, zero API keys) by `scripts/build_data.py` and verified against SHA-256 receipts in `data/manifest.json`:

- **Quarterly US Macro Panel (`1959Q1–2026Q3`, `271` quarters):** `GDPC1` (Real GDP), `CPIAUCSL` (CPI), `FEDFUNDS` (Federal Funds Rate), `UNRATE` (Unemployment Rate), `TB3MS` (3-Month T-Bill). Annualized real GDP growth (`400 * Δln GDPC1`) and CPI inflation (`400 * Δln CPIAUCSL`) yield well-conditioned design matrices ($\kappa(X'X) \approx 9.8 \times 10^3$).
- **High-Frequency Daily US Macro-Financial Panel (`1976-06-02` to `2026-12-22`, `12,621` trading days):** `DGS10` (10Y Treasury), `DGS2` (2Y Treasury), `DFF` (Daily Effective Fed Funds), `DTB3` (3M T-Bill), `NASDAQCOM` (NASDAQ Composite daily log return).

**Required Data & Econometric Disclosures:**
- **October 2025 FRED Missing Observations:** In the downloaded `2026-12-24` FRED vintage, `CPIAUCSL` and `UNRATE` have blank (missing) entries for `2025-10-01`. `scripts/build_data.py` drops blanks prior to `.resample("QS").mean()`, so **`2025Q4` averages the two non-blank months (`2025-11` and `2025-12`) for `CPIAUCSL` and `UNRATE`**, while `FEDFUNDS` and `TB3MS` average all three months.
- **Raw CSV Cache & Revision Provenance:** Raw CSVs under `data/raw/` are gitignored; their exact SHA-256 hashes, byte sizes, download timestamps (`2026-12-24T05:56:11Z`–`13Z`), and missing-date counts are recorded in `data/manifest.json` (`source.raw_csvs`). Rebuilding from the cached CSVs reproduces all 9 `.bin` files byte-for-byte; a fresh download without the cache may differ if FRED revises historical observations.
- **Whole-Block Moving-Block Bootstrap Sample Length:** Moving-block bootstrap always operates on the common sample $N_c = T - H$ using $\lfloor N_c / b \rfloor$ whole blocks: **`240` of `247`** quarterly positions (`30 × 8`, `fred_macro_lp_boot.bin`) and **`12,580` of `12,597`** daily positions (`629 × 20`, `fred_daily_lp_boot.bin`).
- **Non-Causal / Descriptive Identification Disclosure:** Panels A and B plot **descriptive reduced-form LP-OLS** projections of real GDP growth and CPI inflation onto `FEDFUNDS` (not identified exogenous monetary policy shocks). Likewise, `fred_macro_lpiv.bin` instruments `FEDFUNDS` with contemporaneous `TB3MS` (`FS_FSTAT = 119.53`) strictly as a **numerical LP-IV parity benchmark** against StataNow `ivlpirf` and Python 2SLS—not a causal identification claim.

---

## 7. Honest Scope, Econometric & Numerical Caveats, and Where `lp-silicon` Loses

- **Not Supported:**
  - Over-identified LP-IV (multiple instruments $m > 1$ / two-step GMM) — current kernel handles exact-identified single-instrument LP-IV (`1` endogenous shock, `1` external instrument).
  - Panel fixed-effects local projections, Driscoll–Kraay spatial-HAC SEs, or simultaneous sup-t confidence bands (Montiel Olea & Plagborg-Møller 2019).
  - Automatic data-driven bandwidth selection (Andrews 1991 / Newey–West 1994 plug-in) or pre-whitened VAR-HAC; bandwidth $L$ is an explicit contract input.
  - Design matrices with $K > 32$ regressors (rejected with exit `4`) or severely ill-conditioned raw trending levels ($\kappa(X'X) > 10^{10}$ without differencing or QR/SVD).
  - In-kernel missing-value (`NaN`) masking; non-finite input values are rejected cleanly with exit `6` before computation.
- **Econometric & Numerical Caveats:**
  - **Fixed bandwidth $L = 8$ and block length $b = 8$ vs. horizons $H = 20$:** In standard Jordà (2005) LP regressions, forecast-error overlap induces MA($h-1$) autocorrelation. The benchmark fixtures use fixed $L = 8$ (matching Stata's `vce(hac nwest 8)`) and block length $b = 8$, which truncate autocorrelation beyond lag 8 when $h > 8$; pass `FLAG_HAC_HORIZON` ($L_h = h$) or lag-augmented `FLAG_COMMON_SAMPLE` with $L = 0$ (Montiel Olea & Plagborg-Møller 2021) when longer-horizon autocorrelation is a concern.
  - **First-stage $F$ diagnostic:** Computed once on the initial sample $N_0$ using fixed `hac_lag`. When first-stage residual variance is exact zero (e.g., perfectly predictive instrument $z = s$), `FS_FSTAT` evaluates to IEEE-754 `+inf` (or `nan` for `0/0`).
  - **Absolute pivot threshold (`1e-15`):** Gauss–Jordan inversion uses an absolute pivot threshold of `1e-15` (same in `silicon_lp`, `c_lp`, and `c_lp_simd`), which depends on variable scale; inputs should be reasonably scaled (e.g., percentage points / `O(1)`).
  - **17-digit formatter rounding:** `_print_f64_17` normalizes magnitudes via repeated `1e16` and `10.0` scaling rather than Ryu/Dragonbox; values agree to 15–16+ significant digits, though the final printed digit is not guaranteed correctly rounded to 0.5 ULP.
  - **Python baseline composition:** `baselines/python/lp_statsmodels.py` uses `statsmodels.OLS` for LP-OLS and LP-IV first stage, and custom NumPy (`np.linalg.inv` / `np.linalg.solve`) for 2SLS LP-IV and moving-block bootstrap.
- **Where `lp-silicon` Loses or Ties:**
  - **Equivalently vectorized Fair NEON-C (`c_lp_simd`):** Edges `silicon_lp` on daily `H=48` (`0.97×` compute / `0.95×–0.97×` E2E on Apple M5 Max) and beats `silicon_lp` on quarterly non-bootstrap (`0.58×–0.77×` compute) and quarterly bootstrap (`0.90×`) because Clang inlines small-`K` NEON loops.
  - **Small quarterly end-to-end runs on Apple M5 Max:** Process startup (`~1.9–2.8 ms`) dominates, and `c_lp_simd` finishes faster end-to-end on all 4 quarterly non-bootstrap workloads (`1.92–2.41 ms` vs. `2.02–2.76 ms`).
  - **Large daily bootstrap (`daily_10k_boot_1000`, `71.1 MiB`):** All three native binaries cluster within ~4% (`217.9–227.1 ms` median, IQR `4.0–16.1 ms` on M5 Max), with `c_lp_simd` fastest (`0.96×`).

---

## 8. Reproduce Everything Locally

```bash
# 1. Run all 7 local verification gates (emit silicon_lp, compile c_lp & c_lp_simd, ruff, pytest, SHA-256 manifest, live Fair-C parity & 5-rep receipt):
bash scripts/verify.sh

# 2. Run the standalone 16.24 KiB raw ARM64 binary directly on real FRED data:
./build/silicon_lp data/fred_macro_lp_gdp.bin
./build/silicon_lp data/fred_macro_lpiv.bin
./build/silicon_lp data/fred_daily_lp_10k.bin

# 3. Rebuild FRED datasets & manifest from cached/public CSVs (optional — binaries + manifest already included):
uv run --with numpy,pandas python3 scripts/build_data.py

# 4. Run full interleaved 4-way local Apple Silicon benchmark & regenerate assets/benchmark_lp.png:
uv run --with numpy,statsmodels python3 benchmarks/bench_m5.py
uv run --with numpy,matplotlib python3 benchmarks/plot_benchmark.py
```

---

## References

- Jordà, Ò. (2005). Estimation and inference of impulse responses by local projections. *American Economic Review*, 95(1), 161–182.
- Stock, J. H., & Watson, M. W. (2018). Identification and estimation of dynamic causal effects in macroeconomics using external instruments. *The Economic Journal*, 128(610), 917–948.
- Montiel Olea, J. L., & Plagborg-Møller, M. (2021). Local projection inference is simpler and more robust than you think. *Econometrica*, 89(4), 1789–1823.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (lp-silicon — Live Apple M5 Max Fair-C Audit):** **Pragmatic choice in production is Rust / C with explicit NEON intrinsics (`0.97×` vs. Fair Matched `-O3 -mcpu=native` NEON-C `c_lp_simd`).** On the primary Daily FRED `H=48` common-sample workload (`T=12,617`, `K=18`, HAC `L=12`), Fair Matched 2-Accumulator NEON-C (`baselines/c/lp_bench_simd.c`, strict IEEE-754, zero `-ffast-math`) runs in **`6.325 ms`** vs. **`6.545 ms`** for Raw ARM64 (**`0.966×`**, Fair-C wins by `3.4%`, FP64 parity `max_abs = 1.11e-16` / `max_rel = 2.16e-16`), and beats Raw ARM64 across all 8 workloads (`0.58×–0.97×` compute). The `1.92×` (M5 Max) / `1.94×` (M4) speedup over scalar-reduction `-O3 -mcpu=native` C (`lp_bench.c`, `12.587 ms` M5 Max / `13.94 ms` M4) comes strictly from IEEE-754 forbidding Clang from reassociating left-to-right scalar dot reductions without explicit NEON accumulators; both native NEON binaries beat StataNow/SE 19.5 `lpirf` by `940×` (`6,234×` LP-IV) on M4.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Fair Matched NEON-C (`-O3 -mcpu=native`, `lp_bench_simd.c`) | Scalar-Reduction C (`-O3 -mcpu=native`, `lp_bench.c`) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`Daily FRED LP-OLS Common, T=12,617, H=48, HAC L=12`, Apple M5 Max) | **`6.545 ms`** (`1.00×`) *(M4: `7.18 ms`)* | **`6.325 ms`** (**`0.97×`**, Fair-C wins; parity `max_abs=1.11e-16`, `max_rel=2.16e-16`) | `12.587 ms` (`1.92×`, M5 Max) *(M4: `13.94 ms`, `1.94×`)* | `138.23 ms` Python `statsmodels` (`21.1×`, M5 Max); `6,751.0 ms` StataNow/SE 19.5 `lpirf` (`940×`, M4) |
| **Binary Footprint & Imports** | **`16,631 B`**, `53` NEON/Q ops, **`0` libc/libm imports** | `34,312 B` (`clang`/LLVM + `<arm_neon.h>`; same backend as `rustc`) | `34,248 B` (`clang`/LLVM, `libm`) | Runtime + packages (`160+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64` via SIMD abstraction), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.
