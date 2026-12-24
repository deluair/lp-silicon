"""Python statsmodels reference oracle for lp-silicon (C2SLP001 binary format).

Verifies:
  - Jorda (2005) LP-OLS with statsmodels OLS(..., cov_type='HAC' | 'HC0' | 'HC1')
  - Stock-Watson (2018) LP-IV (exact-identified 2SLS + Newey-West Bartlett HAC)
  - Moving-block bootstrap with identical XorShift64* PRNG draws (Parity Class C)
"""

from __future__ import annotations

import pathlib
import struct
import sys
import time

import numpy as np
import statsmodels.api as sm

FLAG_COMMON_SAMPLE = 1
FLAG_DFK = 2
FLAG_LPIV = 4
FLAG_HAC_HORIZON = 8


def load_c2slp001(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    magic, T, K, H, hac_lag, flags, n_boot, boot_block = struct.unpack_from("<8sQQQQQQQ", raw, 0)
    if magic != b"C2SLP001":
        raise ValueError(f"Invalid magic {magic!r}")
    T_stride = (T + 1) & ~1
    is_lpiv = bool(flags & FLAG_LPIV)
    n_cols = 1 + K + (1 if is_lpiv else 0)
    arr = np.frombuffer(raw, dtype=np.float64, count=n_cols * T_stride, offset=64).reshape(n_cols, T_stride)
    y = arr[0, :T].copy()
    X = arr[1 : 1 + K, :T].T.copy()
    z = arr[1 + K, :T].copy() if is_lpiv else None
    return {
        "T": int(T),
        "K": int(K),
        "H": int(H),
        "hac_lag": int(hac_lag),
        "flags": int(flags),
        "n_boot": int(n_boot),
        "boot_block": int(boot_block),
        "y": y,
        "X": X,
        "z": z,
    }


def _bartlett_hac_var_2sls(
    Z: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    L: int,
    use_dfk: bool,
) -> tuple[np.ndarray, float]:
    N, K = X.shape
    ZX_inv = np.linalg.inv(Z.T @ X)
    beta = ZX_inv @ (Z.T @ y)
    u = y - X @ beta
    G = Z * u[:, None]
    Omega = G.T @ G
    if L > 0:
        L_eff = min(L, N - 1)
        for lag in range(1, L_eff + 1):
            w = 1.0 - lag / (L + 1.0)
            Gl = G[lag:].T @ G[:-lag]
            Omega += w * (Gl + Gl.T)
    V = ZX_inv @ Omega @ ZX_inv.T
    if use_dfk:
        V *= N / (N - K)
    return beta, float(np.sqrt(max(V[0, 0], 0.0)))


def run_statsmodels_lp(path: pathlib.Path) -> dict[str, float | int]:
    d = load_c2slp001(path)
    T, K, H = d["T"], d["K"], d["H"]
    hac_lag, flags = d["hac_lag"], d["flags"]
    n_boot, boot_block = d["n_boot"], d["boot_block"]
    y, X, z = d["y"], d["X"], d["z"]

    common_sample = bool(flags & FLAG_COMMON_SAMPLE)
    use_dfk = bool(flags & FLAG_DFK)
    is_lpiv = bool(flags & FLAG_LPIV)
    hac_horizon = bool(flags & FLAG_HAC_HORIZON)

    t0 = time.perf_counter()

    out: dict[str, float | int] = {
        "T": T,
        "K": K,
        "H": H,
        "HAC_LAG": hac_lag,
        "FLAGS": flags,
        "N_BOOT": n_boot,
    }

    Z = X.copy()
    if is_lpiv:
        assert z is not None
        Z[:, 0] = z
        N0 = (T - H) if common_sample else T
        fs_model = sm.OLS(X[:N0, 0], Z[:N0])
        if hac_lag > 0:
            fs_res = fs_model.fit(cov_type="HAC", cov_kwds={"maxlags": hac_lag, "use_correction": use_dfk})
        else:
            fs_res = fs_model.fit(cov_type="HC1" if use_dfk else "HC0")
        pi0 = float(fs_res.params[0])
        se0 = float(fs_res.bse[0])
        if se0 == 0.0:
            out["FS_FSTAT"] = float("inf") if pi0 != 0.0 else float("nan")
        else:
            out["FS_FSTAT"] = float((pi0 / se0) ** 2)

    for h in range(H + 1):
        Nh = (T - H) if common_sample else (T - h)
        yh = y[h : h + Nh]
        Xh = X[:Nh]
        Lh = h if hac_horizon else hac_lag
        out[f"H_{h}_N"] = Nh
        if not is_lpiv:
            model = sm.OLS(yh, Xh)
            if Lh > 0:
                res = model.fit(cov_type="HAC", cov_kwds={"maxlags": Lh, "use_correction": use_dfk})
            else:
                res = model.fit(cov_type="HC1" if use_dfk else "HC0")
            out[f"H_{h}_BETA"] = float(res.params[0])
            out[f"H_{h}_SE_HAC"] = float(res.bse[0])
        else:
            Zh = Z[:Nh]
            beta_h, se_h = _bartlett_hac_var_2sls(Zh, Xh, yh, Lh, use_dfk)
            out[f"H_{h}_BETA"] = float(beta_h[0])
            out[f"H_{h}_SE_HAC"] = float(se_h)

    if n_boot > 0 and boot_block >= 1:
        Nc = T - H
        b = boot_block
        M = Nc - b + 1
        n_blk = Nc // b
        # Exact XorShift64* matching silicon_lp and c_lp
        rng = 0x9E3779B97F4A7C15
        mask64 = (1 << 64) - 1
        mult = 0x2545F4914F6CDD1D
        valid_draws: list[np.ndarray] = []
        Yc = np.column_stack([y[h : h + Nc] for h in range(H + 1)])
        Xc = X[:Nc]
        Zc = Z[:Nc]
        for _ in range(n_boot):
            idx = np.empty(n_blk * b, dtype=np.int64)
            for q in range(n_blk):
                rng ^= (rng >> 12) & mask64
                rng ^= (rng << 25) & mask64
                rng ^= (rng >> 27) & mask64
                m = ((rng * mult) & mask64) % M
                idx[q * b : (q + 1) * b] = np.arange(m, m + b)
            Xb = Xc[idx]
            Zb = Zc[idx]
            Yb = Yc[idx]
            gram = Zb.T @ Xb
            try:
                B = np.linalg.solve(gram, Zb.T @ Yb)
            except np.linalg.LinAlgError:
                continue
            valid_draws.append(B[0, :])
        n_valid = len(valid_draws)
        out["BOOT_VALID"] = n_valid
        if n_valid == 0:
            for h in range(H + 1):
                out[f"H_{h}_BOOT_MEAN"] = float("nan")
                out[f"H_{h}_BOOT_SE"] = float("nan")
        else:
            draws = np.vstack(valid_draws)
            for h in range(H + 1):
                out[f"H_{h}_BOOT_MEAN"] = float(np.mean(draws[:, h]))
                out[f"H_{h}_BOOT_SE"] = (
                    float(np.std(draws[:, h], ddof=1)) if n_valid > 1 else float("nan")
                )

    out["COMPUTE_MS"] = (time.perf_counter() - t0) * 1e3
    return out


def main() -> None:
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <data.bin>", file=sys.stderr)
        sys.exit(1)
    res = run_statsmodels_lp(pathlib.Path(sys.argv[1]))
    for k, v in res.items():
        if isinstance(v, int):
            print(f"{k}={v}")
        else:
            print(f"{k}={v:.16e}")


if __name__ == "__main__":
    main()
