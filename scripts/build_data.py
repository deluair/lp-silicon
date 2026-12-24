"""Download real primary-source FRED macroeconomic & financial series and emit C2SLP001 binaries.

Zero API keys, $0.00 cost: uses FRED's public CSV endpoint
(`https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES>`).

Outputs:
  - data/fred_macro_lp_gdp.bin       : US Quarterly Real GDP Growth LP-OLS (h=0..20, horizon-specific)
  - data/fred_macro_lp_cpi.bin       : US Quarterly CPI Inflation LP-OLS (h=0..20, horizon-specific)
  - data/fred_macro_lp_common.bin    : US Quarterly Real GDP Growth LP-OLS (Stata lpirf common-sample)
  - data/fred_macro_lp_lagaug.bin    : Montiel Olea-Plagborg-Moller (2021) lag-augmented EHW (p+1, L=0)
  - data/fred_macro_lpiv.bin         : Stock-Watson (2018) LP-IV numerical parity fixture (Stata ivlpirf)
  - data/fred_macro_lp_boot.bin      : US Quarterly Real GDP Growth LP-OLS + 1,000 moving-block bootstrap
  - data/fred_daily_lp_10k.bin       : High-Frequency FRED Daily Scale Panel (~12.6k obs, H=48, HAC L=12)
  - data/fred_daily_lp_10k_common.bin: High-Frequency FRED Daily Common-Sample Panel (Stata lpirf H=48)
  - data/fred_daily_lp_boot.bin      : High-Frequency FRED Daily 1,000-Draw Moving-Block Bootstrap (H=20)
  - data/fred_macro_quarterly.dta    : FP64 Stata dataset for live StataNow SE lpirf / ivlpirf oracle
  - data/fred_daily_10k.dta          : FP64 Stata dataset for live StataNow SE scale benchmark
  - data/manifest.json               : SHA-256 receipts, FRED URLs, vintage dates, and dimensions
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import pathlib
import struct
import subprocess

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

MAGIC_BYTES = b"C2SLP001"
FLAG_COMMON_SAMPLE = 1
FLAG_DFK = 2
FLAG_LPIV = 4
FLAG_HAC_HORIZON = 8

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"

QUARTERLY_SERIES = ["GDPC1", "CPIAUCSL", "FEDFUNDS", "UNRATE", "TB3MS"]
DAILY_SERIES = ["DFF", "DGS10", "DGS2", "DTB3", "NASDAQCOM"]


def fetch_fred_series(series_id: str) -> tuple[pd.Series, dict]:
    """Download public FRED CSV (cached in data/raw/<series>.csv) and return (Series, metadata)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RAW_DIR / f"{series_id}.csv"
    url = FRED_URL.format(series=series_id)
    if cache_path.is_file() and cache_path.stat().st_size > 100:
        raw_bytes = cache_path.read_bytes()
    else:
        subprocess.run(
            ["curl", "-sSL", "--retry", "3", "--max-time", "30", url, "-o", str(cache_path)],
            check=True,
        )
        raw_bytes = cache_path.read_bytes()
    mtime_utc = dt.datetime.fromtimestamp(cache_path.stat().st_mtime, tz=dt.UTC).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    df = pd.read_csv(io.BytesIO(raw_bytes))
    date_col = df.columns[0]
    val_col = df.columns[1]
    raw_dates = df[date_col].astype(str)
    vals = pd.to_numeric(df[val_col], errors="coerce")
    miss_dates = raw_dates[vals.isna()].tolist()
    df[date_col] = pd.to_datetime(df[date_col])
    df[val_col] = vals
    s = df.set_index(date_col)[val_col].dropna().sort_index()
    s.name = series_id
    meta: dict = {
        "url": url,
        "cached_file": f"data/raw/{series_id}.csv",
        "size_bytes": len(raw_bytes),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "downloaded_utc": mtime_utc,
        "first_obs": s.index[0].strftime("%Y-%m-%d"),
        "last_obs": s.index[-1].strftime("%Y-%m-%d"),
        "valid_obs": int(len(s)),
        "missing_obs": int(len(miss_dates)),
    }
    if 0 < len(miss_dates) <= 10:
        meta["missing_dates"] = miss_dates
    return s, meta


def write_c2slp001(
    path: pathlib.Path,
    y: np.ndarray,
    X: np.ndarray,
    H: int,
    hac_lag: int,
    flags: int,
    z: np.ndarray | None = None,
    n_boot: int = 0,
    boot_block: int = 8,
) -> dict:
    """Write column-major 16-byte-padded C2SLP001 binary file."""
    y = np.ascontiguousarray(y, dtype=np.float64)
    X = np.ascontiguousarray(X, dtype=np.float64)
    T, K = X.shape
    assert y.shape == (T,), f"y shape {y.shape} != ({T},)"
    assert 1 <= K <= 32, f"K={K} out of supported range 1..32"
    assert H < T and (T - H) > K, f"Invalid H={H} for T={T}, K={K}"

    is_lpiv = bool(flags & FLAG_LPIV)
    if is_lpiv:
        assert z is not None and z.shape == (T,), "LP-IV requires z of shape (T,)"
        z = np.ascontiguousarray(z, dtype=np.float64)

    T_stride = (T + 1) & ~1  # pad to even double count = 16-byte NEON alignment

    def _pad(col: np.ndarray) -> bytes:
        buf = np.zeros(T_stride, dtype=np.float64)
        buf[:T] = col
        return buf.tobytes()

    header = struct.pack(
        "<8sQQQQQQQ",
        MAGIC_BYTES,
        T,
        K,
        H,
        hac_lag,
        flags,
        n_boot,
        boot_block,
    )
    chunks = [header, _pad(y)]
    for j in range(K):
        chunks.append(_pad(X[:, j]))
    if is_lpiv and z is not None:
        chunks.append(_pad(z))

    payload = b"".join(chunks)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    rel_str = str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)
    return {
        "file": rel_str,
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "T": T,
        "T_stride": T_stride,
        "K": K,
        "H": H,
        "hac_lag": hac_lag,
        "flags": flags,
        "n_boot": n_boot,
        "boot_block": boot_block,
    }


def build_lag_matrix(
    df: pd.DataFrame,
    y_col: str,
    shock_col: str,
    ctrl_cols: list[str],
    p_lags: int,
    z_col: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, pd.DatetimeIndex]:
    """Build (y, X, z) arrays after dropping p_lags burn-in rows.

    Column ordering matches Stata `lpirf` / `ivlpirf` directly:
      col 0: shock_col (contemporaneous s_t)
      cols 1..p: L1..Lp of y_col
      cols p+1..2p: L1..Lp of shock_col
      next blocks: L1..Lp of each control in ctrl_cols
      last col: constant 1.0
    """
    n_raw = len(df)
    T = n_raw - p_lags
    y_all = df[y_col].to_numpy(dtype=np.float64)
    s_all = df[shock_col].to_numpy(dtype=np.float64)

    cols: list[np.ndarray] = [s_all[p_lags:]]
    for lag in range(1, p_lags + 1):
        cols.append(y_all[p_lags - lag : n_raw - lag])
    for lag in range(1, p_lags + 1):
        cols.append(s_all[p_lags - lag : n_raw - lag])
    for cname in ctrl_cols:
        arr = df[cname].to_numpy(dtype=np.float64)
        for lag in range(1, p_lags + 1):
            cols.append(arr[p_lags - lag : n_raw - lag])
    cols.append(np.ones(T, dtype=np.float64))

    X = np.column_stack(cols)
    y = y_all[p_lags:]
    z = df[z_col].to_numpy(dtype=np.float64)[p_lags:] if z_col is not None else None
    dates = df.index[p_lags:]
    return y, X, z, dates


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fetched_at = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    print("Fetching real FRED quarterly macro series...")
    raw_csv_meta: dict[str, dict] = {}
    q_raw: dict[str, pd.Series] = {}
    for s in QUARTERLY_SERIES:
        q_raw[s], raw_csv_meta[s] = fetch_fred_series(s)
    q_frame = pd.DataFrame(
        {
            "gdpc1": q_raw["GDPC1"].resample("QS").mean(),
            "cpiaucsl": q_raw["CPIAUCSL"].resample("QS").mean(),
            "ffr": q_raw["FEDFUNDS"].resample("QS").mean(),
            "unrate": q_raw["UNRATE"].resample("QS").mean(),
            "tb3ms": q_raw["TB3MS"].resample("QS").mean(),
        }
    ).dropna()
    # Annualized quarterly real GDP growth (%) and annualized quarterly CPI inflation (%)
    q_frame["dgdp"] = 400.0 * np.log(q_frame["gdpc1"]).diff()
    q_frame["inf"] = 400.0 * np.log(q_frame["cpiaucsl"]).diff()
    q_frame = q_frame.loc["1959-01-01":].dropna().copy()

    print(
        f"Quarterly FRED macro panel: {len(q_frame)} quarters "
        f"({q_frame.index[0].strftime('%Y-%m-%d')} to {q_frame.index[-1].strftime('%Y-%m-%d')})"
    )

    # Save exact FP64 Stata .dta for live mm4 StataNow SE lpirf & ivlpirf oracle
    q_dta = pd.DataFrame(
        {
            "t": np.arange(1, len(q_frame) + 1, dtype=np.int32),
            "dgdp": q_frame["dgdp"].to_numpy(dtype=np.float64),
            "inf": q_frame["inf"].to_numpy(dtype=np.float64),
            "ffr": q_frame["ffr"].to_numpy(dtype=np.float64),
            "unrate": q_frame["unrate"].to_numpy(dtype=np.float64),
            "tb3ms": q_frame["tb3ms"].to_numpy(dtype=np.float64),
        }
    )
    q_dta.to_stata(DATA_DIR / "fred_macro_quarterly.dta", write_index=False, version=118)

    manifest_files: list[dict] = []

    # 1A. Real US Real GDP Growth response to Fed Funds (h=0..20, p=4 lags, horizon-specific, HAC L=8)
    y_gdp, X_gdp, z_tb, _ = build_lag_matrix(
        q_frame, "dgdp", "ffr", ["inf", "unrate"], p_lags=4, z_col="tb3ms"
    )
    e = write_c2slp001(
        DATA_DIR / "fred_macro_lp_gdp.bin",
        y_gdp,
        X_gdp,
        H=20,
        hac_lag=8,
        flags=0,
    )
    e["description"] = (
        "US Quarterly FRED Macro LP-OLS: Annualized Real GDP Growth (400*dln GDPC1) response to FEDFUNDS, "
        "p=4 lags, h=0..20, horizon-specific sample (incremental X'X downdate), Newey-West HAC L=8"
    )
    manifest_files.append(e)

    # 1B. Real US CPI Inflation response to Fed Funds (h=0..20, p=4 lags, horizon-specific, HAC L=8)
    y_inf, X_inf, _, _ = build_lag_matrix(
        q_frame, "inf", "ffr", ["dgdp", "unrate"], p_lags=4
    )
    e = write_c2slp001(
        DATA_DIR / "fred_macro_lp_cpi.bin",
        y_inf,
        X_inf,
        H=20,
        hac_lag=8,
        flags=0,
    )
    e["description"] = (
        "US Quarterly FRED Macro LP-OLS: Annualized CPI Inflation (400*dln CPIAUCSL) response to FEDFUNDS, "
        "p=4 lags, h=0..20, horizon-specific sample, Newey-West HAC L=8"
    )
    manifest_files.append(e)

    # 1C. Common-sample exact StataNow SE lpirf oracle (dgdp on ffr, h=0..20, HAC L=8)
    e = write_c2slp001(
        DATA_DIR / "fred_macro_lp_common.bin",
        y_gdp,
        X_gdp,
        H=20,
        hac_lag=8,
        flags=FLAG_COMMON_SAMPLE,
    )
    e["description"] = (
        "US Quarterly FRED Macro LP-OLS common-sample oracle matching StataNow SE lpirf "
        "(p=4 lags, h=0..20, Newey-West HAC L=8, asymptotic)"
    )
    manifest_files.append(e)

    # 1D. Montiel Olea & Plagborg-Moller (2021) lag-augmented inference (p+1=5 lags, L=0 EHW robust)
    y_la, X_la, _, _ = build_lag_matrix(
        q_frame, "dgdp", "ffr", ["inf", "unrate"], p_lags=5
    )
    e = write_c2slp001(
        DATA_DIR / "fred_macro_lp_lagaug.bin",
        y_la,
        X_la,
        H=20,
        hac_lag=0,
        flags=FLAG_COMMON_SAMPLE,
    )
    e["description"] = (
        "Montiel Olea-Plagborg-Moller (2021) lag-augmented LP-OLS (p+1=5 lags, L=0 EHW robust) "
        "matching StataNow SE lpirf ..., adjust vce(robust)"
    )
    manifest_files.append(e)

    # 1E. Stock-Watson (2018) LP-IV numerical parity fixture (FEDFUNDS instrumented by TB3MS)
    e = write_c2slp001(
        DATA_DIR / "fred_macro_lpiv.bin",
        y_gdp,
        X_gdp,
        H=20,
        hac_lag=8,
        flags=FLAG_COMMON_SAMPLE | FLAG_LPIV,
        z=z_tb,
    )
    e["description"] = (
        "Stock-Watson (2018) LP-IV numerical parity fixture (FEDFUNDS instrumented by TB3MS, "
        "not a causal identification claim) matching StataNow SE ivlpirf"
    )
    manifest_files.append(e)

    # 1F. Moving-Block Bootstrap (B=1,000 draws, block=8 quarters) on US Quarterly Macro GDP LP
    e = write_c2slp001(
        DATA_DIR / "fred_macro_lp_boot.bin",
        y_gdp,
        X_gdp,
        H=20,
        hac_lag=8,
        flags=FLAG_COMMON_SAMPLE,
        n_boot=1000,
        boot_block=8,
    )
    e["boot_common_n"] = int(len(y_gdp) - 20)
    e["boot_effective_n"] = int(((len(y_gdp) - 20) // 8) * 8)
    e["description"] = (
        "US Quarterly FRED Macro LP-OLS with 1,000-draw Moving-Block Bootstrap "
        "(common sample Nc=247, whole-block length 30x8=240 obs, h=0..20)"
    )
    manifest_files.append(e)

    # 2. High-Frequency Real FRED Daily Macro-Financial Scale Benchmark (~12.6k trading days)
    print("Fetching real FRED daily macro-financial series...")
    d_raw: dict[str, pd.Series] = {}
    for s in DAILY_SERIES:
        d_raw[s], raw_csv_meta[s] = fetch_fred_series(s)
    d_frame = pd.DataFrame(
        {
            "dff": d_raw["DFF"],
            "dgs10": d_raw["DGS10"],
            "dgs2": d_raw["DGS2"],
            "dtb3": d_raw["DTB3"],
            "nasdaq": d_raw["NASDAQCOM"],
        }
    ).dropna().sort_index()
    d_frame["ret_nq"] = 100.0 * np.log(d_frame["nasdaq"]).diff()
    d_frame = d_frame.dropna().copy()

    print(
        f"Daily FRED macro-financial panel: {len(d_frame)} trading days "
        f"({d_frame.index[0].strftime('%Y-%m-%d')} to {d_frame.index[-1].strftime('%Y-%m-%d')})"
    )

    d_dta = pd.DataFrame(
        {
            "t": np.arange(1, len(d_frame) + 1, dtype=np.int32),
            "dgs10": d_frame["dgs10"].to_numpy(dtype=np.float64),
            "dgs2": d_frame["dgs2"].to_numpy(dtype=np.float64),
            "dff": d_frame["dff"].to_numpy(dtype=np.float64),
            "ret_nq": d_frame["ret_nq"].to_numpy(dtype=np.float64),
        }
    )
    d_dta.to_stata(DATA_DIR / "fred_daily_10k.dta", write_index=False, version=118)

    y_d, X_d, _, _ = build_lag_matrix(
        d_frame, "dgs10", "dgs2", ["dff", "ret_nq"], p_lags=4
    )
    # 2A. H=48 horizons, K=18, HAC L=12, horizon-specific rank-1 downdate
    e = write_c2slp001(
        DATA_DIR / "fred_daily_lp_10k.bin",
        y_d,
        X_d,
        H=48,
        hac_lag=12,
        flags=0,
    )
    e["description"] = (
        f"High-Frequency FRED Daily Scale Panel ({len(y_d)} trading days, 1976-2026): "
        "DGS10 response to DGS2 with 4 lags of DGS10/DGS2/DFF/NASDAQ daily return, H=48 horizons, HAC L=12"
    )
    manifest_files.append(e)

    # 2B. H=48 common-sample for exact StataNow SE lpirf scale benchmark
    e = write_c2slp001(
        DATA_DIR / "fred_daily_lp_10k_common.bin",
        y_d,
        X_d,
        H=48,
        hac_lag=12,
        flags=FLAG_COMMON_SAMPLE,
    )
    e["description"] = (
        f"High-Frequency FRED Daily Scale Panel ({len(y_d)} trading days, common sample) "
        "for exact apples-to-apples StataNow SE lpirf H=48 benchmark"
    )
    manifest_files.append(e)

    # 2C. High-Frequency Daily 1,000-Draw Moving-Block Bootstrap (H=20, block=20 trading days)
    e = write_c2slp001(
        DATA_DIR / "fred_daily_lp_boot.bin",
        y_d,
        X_d,
        H=20,
        hac_lag=12,
        flags=FLAG_COMMON_SAMPLE,
        n_boot=1000,
        boot_block=20,
    )
    e["boot_common_n"] = int(len(y_d) - 20)
    e["boot_effective_n"] = int(((len(y_d) - 20) // 20) * 20)
    e["description"] = (
        f"High-Frequency FRED Daily Panel ({len(y_d)} trading days) with 1,000 Moving-Block Bootstrap "
        f"draws (common sample Nc={len(y_d) - 20}, whole-block length "
        f"{(len(y_d) - 20) // 20}x20={((len(y_d) - 20) // 20) * 20} obs, H=20 horizons = 21,000 regressions)"
    )
    manifest_files.append(e)

    manifest = {
        "schema_version": 2,
        "generated_utc": fetched_at,
        "source": {
            "provider": "Federal Reserve Economic Data (FRED), Federal Reserve Bank of St. Louis",
            "license": "Public data via unauthenticated FRED CSV download endpoint ($0.00)",
            "urls": {
                s: FRED_URL.format(series=s)
                for s in QUARTERLY_SERIES + DAILY_SERIES
            },
            "raw_csvs": raw_csv_meta,
            "quarterly_range": [
                q_frame.index[0].strftime("%Y-%m-%d"),
                q_frame.index[-1].strftime("%Y-%m-%d"),
            ],
            "daily_range": [
                d_frame.index[0].strftime("%Y-%m-%d"),
                d_frame.index[-1].strftime("%Y-%m-%d"),
            ],
            "data_notes": [
                (
                    "In the cached FRED CSV vintage (2026-12-24), CPIAUCSL and UNRATE have blank "
                    "observations for 2025-10-01. Resampling to quarterly means (.resample('QS').mean()) "
                    "therefore averages the two non-blank months (2025-11 and 2025-12) into 2025Q4 for "
                    "CPIAUCSL and UNRATE, while FEDFUNDS and TB3MS average all three months."
                ),
                (
                    "Raw CSVs under data/raw/ are gitignored; their exact SHA-256 hashes and download "
                    "timestamps are recorded in source.raw_csvs. Because FRED revises macroeconomic "
                    "series over time, a fresh download without the cached CSVs may yield different "
                    "binary hashes."
                ),
                (
                    "Moving-block bootstrap always operates on the common sample Nc = T - H using "
                    "floor(Nc / b) whole blocks: 30x8 = 240 resampled observations from Nc = 247 "
                    "quarterly positions (fred_macro_lp_boot.bin) and 629x20 = 12,580 resampled "
                    "observations from Nc = 12,597 daily positions (fred_daily_lp_boot.bin)."
                ),
            ],
        },
        "files": manifest_files,
    }
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(manifest_files)} C2SLP001 binaries and data/manifest.json.")


if __name__ == "__main__":
    main()
