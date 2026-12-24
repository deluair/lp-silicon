"""Parity Class A & C tests: Raw ARM64 vs SIMD C, Scalar C, statsmodels, and StataNow SE 19.5."""

from __future__ import annotations

import json
import math
import pathlib
import struct
import subprocess

import numpy as np
import pytest

from baselines.python.lp_statsmodels import run_statsmodels_lp
from scripts.build_data import (
    FLAG_COMMON_SAMPLE,
    FLAG_DFK,
    FLAG_HAC_HORIZON,
    FLAG_LPIV,
    write_c2slp001,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SILICON_BIN = REPO_ROOT / "build" / "silicon_lp"
C_BIN = REPO_ROOT / "build" / "c_lp"
C_SIMD_BIN = REPO_ROOT / "build" / "c_lp_simd"
STATA_JSON = REPO_ROOT / "benchmarks" / "results_stata_mm4.json"


def _run_native(exe: pathlib.Path, data_path: pathlib.Path) -> dict[str, int | float]:
    txt = subprocess.check_output([str(exe), str(data_path)], text=True, timeout=15)
    out: dict[str, int | float] = {}
    for line in txt.strip().splitlines():
        k, v = line.split("=", 1)
        try:
            out[k] = int(v)
        except ValueError:
            out[k] = float(v)
    return out


def _assert_close_dict(
    actual: dict[str, int | float],
    ref: dict[str, int | float],
    rel_tol: float,
) -> None:
    for k, rv in ref.items():
        if k == "COMPUTE_MS":
            continue
        assert k in actual, f"Missing key {k}"
        av = actual[k]
        if isinstance(rv, int):
            assert av == rv, f"{k}: actual={av} != ref={rv}"
        else:
            af, rf = float(av), float(rv)
            if math.isnan(rf):
                assert math.isnan(af), f"{k}: expected nan, got {af}"
                continue
            if math.isinf(rf):
                assert math.isinf(af) and (af > 0) == (rf > 0), f"{k}: expected {rf}, got {af}"
                continue
            denom = max(abs(rf), 1e-15)
            rel = abs(af - rf) / denom
            assert rel < rel_tol, f"{k}: actual={af:.16e}, ref={rf:.16e}, rel_err={rel:.3e} >= {rel_tol}"


@pytest.mark.parametrize(
    ("rel_path", "tol"),
    [
        ("data/fred_macro_lp_gdp.bin", 1e-11),
        ("data/fred_macro_lp_cpi.bin", 1e-11),
        ("data/fred_macro_lp_common.bin", 1e-11),
        ("data/fred_macro_lp_lagaug.bin", 1e-11),
        ("data/fred_macro_lpiv.bin", 1e-11),
        ("data/fred_macro_lp_boot.bin", 1e-10),
        ("data/fred_daily_lp_10k.bin", 1e-9),
        ("data/fred_daily_lp_10k_common.bin", 1e-9),
        ("data/fred_daily_lp_boot.bin", 1e-8),
    ],
)
def test_silicon_matches_c_simd_c_and_statsmodels(rel_path: str, tol: float) -> None:
    ds = REPO_ROOT / rel_path
    sil = _run_native(SILICON_BIN, ds)
    c_simd_res = _run_native(C_SIMD_BIN, ds)
    c_res = _run_native(C_BIN, ds)
    sm_res = run_statsmodels_lp(ds)
    _assert_close_dict(sil, c_simd_res, tol)
    _assert_close_dict(sil, c_res, tol)
    _assert_close_dict(sil, sm_res, tol)


def test_silicon_matches_captured_statanow_se_oracle() -> None:
    """Verify exact Parity Class A against captured StataNow/SE 19.5 lpirf & ivlpirf receipt."""
    assert STATA_JSON.is_file(), f"Missing Stata oracle receipt: {STATA_JSON}"
    receipt = json.loads(STATA_JSON.read_text(encoding="utf-8"))
    parity = receipt["parity"]

    # Quarterly LP-OLS common sample, Lag-Augmented EHW, and LP-IV: < 1e-11
    for key in ("quarterly_lp_ols_common", "quarterly_lp_lag_augmented", "quarterly_lp_iv"):
        assert parity[key]["max_beta_rel_err"] < 1e-11, f"{key} beta err too large"
        assert parity[key]["max_se_rel_err"] < 1e-11, f"{key} SE err too large"

    # High-frequency 12.6k-row daily H=48 LP-OLS: < 1e-9
    assert parity["daily_10k_lp_ols_common"]["max_beta_rel_err"] < 1e-9
    assert parity["daily_10k_lp_ols_common"]["max_se_rel_err"] < 1e-9

    # Cross-verify live silicon_lp binary against stored Stata numbers directly, checking completeness
    checks = [
        ("data/fred_macro_lp_common.bin", "quarterly_lp_ols_common", 20, 1e-11),
        ("data/fred_macro_lp_lagaug.bin", "quarterly_lp_lag_augmented", 20, 1e-11),
        ("data/fred_macro_lpiv.bin", "quarterly_lp_iv", 20, 1e-11),
        ("data/fred_daily_lp_10k_common.bin", "daily_10k_lp_ols_common", 48, 1e-9),
    ]
    for rel_ds, key, expected_h, tol in checks:
        sil = _run_native(SILICON_BIN, REPO_ROOT / rel_ds)
        rows = parity[key]["horizons"]
        assert [row["h"] for row in rows] == list(range(expected_h + 1)), (
            f"{key} missing horizons in Stata receipt"
        )
        for row in rows:
            h = row["h"]
            sb, ss = row["stata_beta"], row["stata_se"]
            rb = abs(float(sil[f"H_{h}_BETA"]) - sb) / max(abs(sb), 1e-15)
            rs = abs(float(sil[f"H_{h}_SE_HAC"]) - ss) / max(abs(ss), 1e-15)
            assert rb < tol, f"{key} h={h} beta rel_err={rb:.3e}"
            assert rs < tol, f"{key} h={h} se rel_err={rs:.3e}"


def test_edge_cases_odd_t_dfk_and_horizon_adaptive_hac(tmp_path: pathlib.Path) -> None:
    """Test unaligned odd T=73, FLAG_DFK small-sample N/(N-K), FLAG_HAC_HORIZON (L_h=h), and LP-IV."""
    rng = np.random.default_rng(20261224)
    T, H = 73, 6
    z = rng.standard_normal(T)
    s = 0.75 * z + 0.5 * rng.standard_normal(T)
    w1 = rng.standard_normal(T)
    w2 = rng.standard_normal(T)
    X = np.column_stack([s, w1, w2, np.ones(T)])
    y = 0.8 * s - 0.3 * w1 + 0.2 * w2 + rng.standard_normal(T)

    # 1. LP-OLS with odd T, DFK=1, horizon-adaptive HAC (L_h = h)
    p1 = tmp_path / "odd_dfk_hach.bin"
    write_c2slp001(p1, y, X, H=H, hac_lag=0, flags=FLAG_DFK | FLAG_HAC_HORIZON)
    _assert_close_dict(_run_native(SILICON_BIN, p1), run_statsmodels_lp(p1), 1e-12)
    _assert_close_dict(_run_native(SILICON_BIN, p1), _run_native(C_SIMD_BIN, p1), 1e-12)
    _assert_close_dict(_run_native(SILICON_BIN, p1), _run_native(C_BIN, p1), 1e-12)

    # 2. LP-IV with odd T, DFK=1, horizon-specific downdate (FLAG_COMMON_SAMPLE=0)
    p2 = tmp_path / "odd_lpiv_dfk.bin"
    write_c2slp001(p2, y, X, H=H, hac_lag=3, flags=FLAG_DFK | FLAG_LPIV, z=z)
    _assert_close_dict(_run_native(SILICON_BIN, p2), run_statsmodels_lp(p2), 1e-12)
    _assert_close_dict(_run_native(SILICON_BIN, p2), _run_native(C_SIMD_BIN, p2), 1e-12)
    _assert_close_dict(_run_native(SILICON_BIN, p2), _run_native(C_BIN, p2), 1e-12)

    # 3. LP-IV with common sample + bootstrap
    p3 = tmp_path / "odd_lpiv_boot.bin"
    write_c2slp001(
        p3, y, X, H=H, hac_lag=2, flags=FLAG_COMMON_SAMPLE | FLAG_LPIV, z=z, n_boot=50, boot_block=5
    )
    _assert_close_dict(_run_native(SILICON_BIN, p3), run_statsmodels_lp(p3), 1e-11)
    _assert_close_dict(_run_native(SILICON_BIN, p3), _run_native(C_SIMD_BIN, p3), 1e-11)


def test_perfect_instrument_first_stage_f_emits_inf_not_zero(tmp_path: pathlib.Path) -> None:
    """When z == s (exact zero first-stage residual variance), FS_FSTAT must be +inf (never 0 or hang)."""
    rng = np.random.default_rng(42)
    T, H = 68, 4  # N0 = T - H = 64 (exact power of 2 -> exact orthogonal Z'Z inversion)
    s = np.where(np.arange(T) % 2 == 0, 1.0, -1.0)
    X = np.column_stack([s, np.ones(T)])
    y = 1.5 * s + rng.standard_normal(T)
    p = tmp_path / "perfect_iv.bin"
    write_c2slp001(p, y, X, H=H, hac_lag=2, flags=FLAG_COMMON_SAMPLE | FLAG_LPIV, z=s)

    sm_res = run_statsmodels_lp(p)
    # statsmodels SVD leaves ~1e-16 residual noise (~1e33 F); exact Gauss-Jordan produces +inf
    assert float(sm_res["FS_FSTAT"]) > 1e30 or math.isinf(float(sm_res["FS_FSTAT"]))
    sm_no_fs = {k: v for k, v in sm_res.items() if k != "FS_FSTAT"}
    for exe in (SILICON_BIN, C_SIMD_BIN, C_BIN):
        res = _run_native(exe, p)
        assert math.isinf(float(res["FS_FSTAT"])) and float(res["FS_FSTAT"]) > 0
        _assert_close_dict(res, sm_no_fs, 1e-11)


def test_singular_bootstrap_draws_counted_by_valid_draws_only(tmp_path: pathlib.Path) -> None:
    """When some moving-block draws are singular, mean/SE must divide by n_valid, never full B."""
    rng = np.random.default_rng(7)
    T, H = 40, 2
    s = rng.standard_normal(T)
    # Sparse indicator active only in rows 0..3: full sample is full-rank, but some block draws omit it!
    sparse_dummy = np.zeros(T)
    sparse_dummy[:4] = 1.0
    X = np.column_stack([s, sparse_dummy, np.ones(T)])
    y = 2.0 * s + 0.5 * sparse_dummy + 0.1 * rng.standard_normal(T)

    p = tmp_path / "sparse_boot.bin"
    write_c2slp001(p, y, X, H=H, hac_lag=2, flags=FLAG_COMMON_SAMPLE, n_boot=80, boot_block=6)

    sm_res = run_statsmodels_lp(p)
    n_valid = int(sm_res["BOOT_VALID"])
    assert 0 < n_valid < 80, f"Expected some singular draws, got BOOT_VALID={n_valid}"
    # With true beta_0 ~ 2.0, dividing by full B=80 would shrink mean way below 2.0
    assert abs(float(sm_res["H_0_BOOT_MEAN"]) - 2.0) < 0.15

    for exe in (SILICON_BIN, C_SIMD_BIN, C_BIN):
        res = _run_native(exe, p)
        assert int(res["BOOT_VALID"]) == n_valid
        _assert_close_dict(res, sm_res, 1e-11)


@pytest.mark.parametrize("exe", [SILICON_BIN, C_SIMD_BIN, C_BIN])
def test_invalid_inputs_exit_cleanly_without_crash_or_hang(
    exe: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    # 1. Missing file -> exit code 2
    proc = subprocess.run([str(exe), str(tmp_path / "nope.bin")], capture_output=True, timeout=5)
    assert proc.returncode == 2

    # 2. Bad magic -> exit code 4
    bad_magic = tmp_path / "bad_magic.bin"
    bad_magic.write_bytes(b"NOTVALID" + b"\x00" * 64)
    proc = subprocess.run([str(exe), str(bad_magic)], capture_output=True, timeout=5)
    assert proc.returncode == 4

    # 3. Unsupported K = 33 (> 32) -> exit code 4
    bad_k = tmp_path / "bad_k.bin"
    bad_k.write_bytes(struct.pack("<8sQQQQQQQ", b"C2SLP001", 100, 33, 4, 2, 0, 0, 0))
    proc = subprocess.run([str(exe), str(bad_k)], capture_output=True, timeout=5)
    assert proc.returncode == 4

    # 4. K = 0 -> exit code 4
    zero_k = tmp_path / "zero_k.bin"
    zero_k.write_bytes(struct.pack("<8sQQQQQQQ", b"C2SLP001", 100, 0, 4, 2, 0, 0, 0))
    proc = subprocess.run([str(exe), str(zero_k)], capture_output=True, timeout=5)
    assert proc.returncode == 4

    # 5. Truncated payload (claims T=100, K=4, only 16 bytes of data) -> exit code 4
    trunc = tmp_path / "trunc.bin"
    trunc.write_bytes(struct.pack("<8sQQQQQQQ", b"C2SLP001", 100, 4, 2, 1, 0, 0, 0) + b"\x00" * 16)
    proc = subprocess.run([str(exe), str(trunc)], capture_output=True, timeout=5)
    assert proc.returncode == 4

    # 6. 64-bit wrap-around overflow T = 0xFFFFFFFFFFFFFFFF -> exit code 4 (never SIGSEGV!)
    overflow_t = tmp_path / "overflow_t.bin"
    overflow_t.write_bytes(
        struct.pack("<8sQQQQQQQ", b"C2SLP001", 0xFFFFFFFFFFFFFFFF, 2, 0, 0, 0, 0, 0) + b"\x00" * 128
    )
    proc = subprocess.run([str(exe), str(overflow_t)], capture_output=True, timeout=5)
    assert proc.returncode == 4

    # 7. NaN in y -> exit code 6 (never hangs!)
    rng = np.random.default_rng(123)
    T, H = 30, 2
    X = np.column_stack([rng.standard_normal(T), np.ones(T)])
    y_nan = rng.standard_normal(T)
    y_nan[5] = float("nan")
    p_nan = tmp_path / "nan_y.bin"
    write_c2slp001(p_nan, y_nan, X, H=H, hac_lag=1, flags=0)
    proc = subprocess.run([str(exe), str(p_nan)], capture_output=True, timeout=5)
    assert proc.returncode == 6

    # 8. +Inf in X -> exit code 6 (never hangs!)
    X_inf = X.copy()
    X_inf[3, 0] = float("inf")
    y_ok = rng.standard_normal(T)
    p_inf = tmp_path / "inf_x.bin"
    write_c2slp001(p_inf, y_ok, X_inf, H=H, hac_lag=1, flags=0)
    proc = subprocess.run([str(exe), str(p_inf)], capture_output=True, timeout=5)
    assert proc.returncode == 6

    # 9. Singular design matrix (collinear columns) -> exit code 5
    X_sing = np.column_stack([X[:, 0], X[:, 0] * 2.0, np.ones(T)])
    p_sing = tmp_path / "singular.bin"
    write_c2slp001(p_sing, y_ok, X_sing, H=H, hac_lag=1, flags=0)
    proc = subprocess.run([str(exe), str(p_sing)], capture_output=True, timeout=5)
    assert proc.returncode == 5
