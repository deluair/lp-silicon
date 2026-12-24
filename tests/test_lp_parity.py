"""Parity Class A & C tests: Raw ARM64 vs C -O3, statsmodels, and StataNow SE 19.5 lpirf/ivlpirf."""

from __future__ import annotations

import json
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
STATA_JSON = REPO_ROOT / "benchmarks" / "results_stata_mm4.json"


def _run_native(exe: pathlib.Path, data_path: pathlib.Path) -> dict[str, int | float]:
    txt = subprocess.check_output([str(exe), str(data_path)], text=True)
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
            denom = max(abs(rv), 1e-15)
            rel = abs(av - rv) / denom
            assert rel < rel_tol, f"{k}: actual={av:.16e}, ref={rv:.16e}, rel_err={rel:.3e} >= {rel_tol}"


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
    ],
)
def test_silicon_matches_c_and_statsmodels(rel_path: str, tol: float) -> None:
    ds = REPO_ROOT / rel_path
    sil = _run_native(SILICON_BIN, ds)
    c_res = _run_native(C_BIN, ds)
    sm_res = run_statsmodels_lp(ds)
    _assert_close_dict(sil, c_res, tol)
    _assert_close_dict(sil, sm_res, tol)


def test_silicon_matches_live_statanow_se_oracle() -> None:
    """Verify exact Parity Class A against captured StataNow/SE 19.5 lpirf & ivlpirf oracle."""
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

    # Cross-verify live silicon_lp binary against stored Stata numbers directly
    checks = [
        ("data/fred_macro_lp_common.bin", "quarterly_lp_ols_common", 1e-11),
        ("data/fred_macro_lp_lagaug.bin", "quarterly_lp_lag_augmented", 1e-11),
        ("data/fred_macro_lpiv.bin", "quarterly_lp_iv", 1e-11),
        ("data/fred_daily_lp_10k_common.bin", "daily_10k_lp_ols_common", 1e-9),
    ]
    for rel_ds, key, tol in checks:
        sil = _run_native(SILICON_BIN, REPO_ROOT / rel_ds)
        for row in parity[key]["horizons"]:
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
    _assert_close_dict(_run_native(SILICON_BIN, p1), _run_native(C_BIN, p1), 1e-12)

    # 2. LP-IV with odd T, DFK=1, horizon-specific downdate (FLAG_COMMON_SAMPLE=0)
    p2 = tmp_path / "odd_lpiv_dfk.bin"
    write_c2slp001(p2, y, X, H=H, hac_lag=3, flags=FLAG_DFK | FLAG_LPIV, z=z)
    _assert_close_dict(_run_native(SILICON_BIN, p2), run_statsmodels_lp(p2), 1e-12)
    _assert_close_dict(_run_native(SILICON_BIN, p2), _run_native(C_BIN, p2), 1e-12)

    # 3. LP-IV with common sample + bootstrap
    p3 = tmp_path / "odd_lpiv_boot.bin"
    write_c2slp001(
        p3, y, X, H=H, hac_lag=2, flags=FLAG_COMMON_SAMPLE | FLAG_LPIV, z=z, n_boot=50, boot_block=5
    )
    _assert_close_dict(_run_native(SILICON_BIN, p3), run_statsmodels_lp(p3), 1e-11)


def test_invalid_inputs_exit_cleanly(tmp_path: pathlib.Path) -> None:
    # Bad magic
    bad_magic = tmp_path / "bad_magic.bin"
    bad_magic.write_bytes(b"NOTVALID" + b"\x00" * 64)
    proc = subprocess.run([str(SILICON_BIN), str(bad_magic)], capture_output=True)
    assert proc.returncode != 0

    # Unsupported K = 33 (> 32)
    bad_k = tmp_path / "bad_k.bin"
    bad_k.write_bytes(struct.pack("<8sQQQQQQQ", b"C2SLP001", 100, 33, 4, 2, 0, 0, 0))
    proc = subprocess.run([str(SILICON_BIN), str(bad_k)], capture_output=True)
    assert proc.returncode != 0

    # Missing file
    proc = subprocess.run([str(SILICON_BIN), str(tmp_path / "nope.bin")], capture_output=True)
    assert proc.returncode != 0
