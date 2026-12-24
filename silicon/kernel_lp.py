"""Pure raw ARM64 + NEON 128-bit FP64 SIMD Local Projections (LP & LP-IV) kernel emitter.

Emits a standalone, ad-hoc SHA-256 signed macOS ARM64 Mach-O executable directly from
Python stdlib: zero clang, zero as, zero ld, zero codesign, zero libc/libm calls.
All OS interaction uses direct XNU kernel traps (`svc #0x80`).

Implements on `C2SLP001` binaries (<= 32 KiB Mach-O):
  1. Raw XNU open + lseek + mmap(PROT_READ) + mmap(MAP_ANON) single dynamic workspace
  2. Hardware cycle-counter compute timing (`MRS CNTVCT_EL0` / `CNTFRQ_EL0`)
  3. Jorda (2005) Local Projections (LP-OLS) & Stock-Watson (2018) LP-IV (exact 2SLS)
  4. First-stage HAC-robust Effective F-statistic for LP-IV
  5. Incremental rank-1 Z'X downdate across horizons (or shared inverse on common sample)
  6. Exact Projected Influence-Score Newey-West Bartlett HAC via 4-wide NEON `fmla.2d`
     with configurable bandwidth L (L=0 for Montiel Olea-Plagborg-Moller 2021 EHW)
     and exact small-sample N/(N-K) toggle (`FLAG_DFK`)
  7. Moving-Block Bootstrap via Block-Gram Sufficient Statistics & XorShift64* PRNG
  8. 17-significant-digit IEEE-754 FP64 stdout formatter (zero libc / snprintf)
"""

from __future__ import annotations

import pathlib
import struct

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    SYS_MUNMAP,
    SYS_WRITE,
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_u64_subroutine,
    emit_write_literal,
)

MAGIC_U64 = struct.unpack("<Q", b"C2SLP001")[0]

# Bitmask flags in C2SLP001 header
FLAG_COMMON_SAMPLE = 1
FLAG_DFK = 2
FLAG_LPIV = 4
FLAG_HAC_HORIZON = 8

# Stack state control block (base pointer held in X28, 512 bytes)
STATE = 28
STATE_SIZE = 512

S_FILE_PTR = 0
S_FILE_SIZE = 8
S_T = 16
S_K = 24
S_H = 32
S_HAC_LAG = 40
S_FLAGS = 48
S_N_BOOT = 56
S_BOOT_BLOCK = 64
S_T_STRIDE = 72
S_Y_PTR = 80
S_WS_PTR = 88
S_WS_SIZE = 96

# Workspace pointers (relocated by adding S_WS_PTR)
S_X_COLS = 104
S_Z_COLS = 112
S_ZX_CUR = 120
S_ZX_INV = 128
S_AUG = 136
S_ZY = 144
S_BETA = 152
S_U = 160
S_W_PROJ = 168
S_PSI = 176
S_OUT_N = 184
S_OUT_BETA = 192
S_OUT_SE = 200
S_ZZ = 208
S_ZZ_INV = 216

# Bootstrap workspace pointers (relocated when n_boot > 0)
S_B_ZX = 224
S_B_ZY = 232
S_ZX_B = 240
S_ZX_BI = 248
S_ZY_B = 256
S_BOOT_SUM = 264
S_BOOT_SQ = 272
S_BOOT_MEAN = 280
S_BOOT_SE = 288

# Scalar timings & results
S_T0_TICKS = 296
S_T1_TICKS = 304
S_FS_FSTAT = 312
S_COMPUTE_MS = 320
S_RNG_STATE = 328
S_BOOT_M = 336
S_BOOT_NBLK = 344
S_BOOT_NC = 352
S_BOOT_VALID = 360


def _ld_s(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.ldr(reg, STATE, off)


def _st_s(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.str(reg, STATE, off)


def _emit_align16_add(asm: Arm64Asm, cursor_reg: int, size_reg: int) -> None:
    """Round size_reg up to 16-byte boundary and add into cursor_reg. Clobbers x15."""
    asm.add_imm(15, size_reg, 15)
    asm.lsr_imm(15, 15, 4)
    asm.lsl_imm(15, 15, 4)
    asm.add(cursor_reg, cursor_reg, 15)


# ==============================================================================
# Leaf NEON 128-bit FP64 Vector Primitives (zero spills, 4-wide unrolled)
# ==============================================================================


def _emit_dot_f64_neon(asm: Arm64Asm) -> None:
    """_dot_f64_neon(x0=a, x1=b, x2=n) -> d0 = sum_{i=0}^{n-1} a[i]*b[i].

    4-wide unrolled 128-bit NEON (`ldp q` + `fmla.2d`), 2-wide and 1-wide tails.
    """
    asm.label("_dot_f64_neon")
    asm.eor_v16b(0, 0, 0)
    asm.eor_v16b(1, 1, 1)

    asm.label("_dot_loop4")
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_dot_tail2")
    asm.ldp_q_post(2, 3, 0, 32)
    asm.ldp_q_post(4, 5, 1, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.sub_imm(2, 2, 4)
    asm.b("_dot_loop4")

    asm.label("_dot_tail2")
    asm.fadd_2d(0, 0, 1)
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_dot_tail1")
    asm.ldr_q_post(2, 0, 16)
    asm.ldr_q_post(4, 1, 16)
    asm.fmla_2d(0, 2, 4)
    asm.sub_imm(2, 2, 2)

    asm.label("_dot_tail1")
    asm.faddp_d(0, 0)
    asm.cbz(2, "_dot_done")
    asm.ldr_d(2, 0, 0)
    asm.ldr_d(4, 1, 0)
    asm.fmadd_d(0, 2, 4, 0)

    asm.label("_dot_done")
    asm.ret()


def _emit_axpy_f64_neon(asm: Arm64Asm) -> None:
    """_axpy_f64_neon(x0=dst, x1=src, x2=n, d0=alpha): dst[i] += alpha * src[i].

    4-wide unrolled 128-bit NEON (`ldp q` + `fmla.2d` + `stp q`).
    """
    asm.label("_axpy_f64_neon")
    asm.dup_2d_elem0(6, 0)

    asm.label("_axpy_loop4")
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_axpy_tail2")
    asm.ldp_q(2, 3, 0, 0)
    asm.ldp_q_post(4, 5, 1, 32)
    asm.fmla_2d(2, 4, 6)
    asm.fmla_2d(3, 5, 6)
    asm.stp_q_post(2, 3, 0, 32)
    asm.sub_imm(2, 2, 4)
    asm.b("_axpy_loop4")

    asm.label("_axpy_tail2")
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_axpy_tail1")
    asm.ldr_q(2, 0, 0)
    asm.ldr_q_post(4, 1, 16)
    asm.fmla_2d(2, 4, 6)
    asm.str_q_post(2, 0, 16)
    asm.sub_imm(2, 2, 2)

    asm.label("_axpy_tail1")
    asm.cbz(2, "_axpy_done")
    asm.ldr_d(2, 0, 0)
    asm.ldr_d(4, 1, 0)
    asm.fmadd_d(2, 4, 0, 2)
    asm.str_d(2, 0, 0)

    asm.label("_axpy_done")
    asm.ret()


def _emit_zero_f64_neon(asm: Arm64Asm) -> None:
    """_zero_f64_neon(x0=dst, x1=n): dst[0..n-1] = 0.0."""
    asm.label("_zero_f64_neon")
    asm.eor_v16b(0, 0, 0)
    asm.label("_zero_loop4")
    asm.cmp_imm(1, 4)
    asm.b_cond("lo", "_zero_loop1")
    asm.stp_q_post(0, 0, 0, 32)
    asm.sub_imm(1, 1, 4)
    asm.b("_zero_loop4")

    asm.label("_zero_loop1")
    asm.cbz(1, "_zero_done")
    asm.str_d_post(0, 0, 8)
    asm.sub_imm(1, 1, 1)
    asm.b("_zero_loop1")

    asm.label("_zero_done")
    asm.ret()


def _emit_copy_f64_neon(asm: Arm64Asm) -> None:
    """_copy_f64_neon(x0=dst, x1=src, x2=n): dst[0..n-1] = src[0..n-1]."""
    asm.label("_copy_f64_neon")
    asm.label("_copy_loop4")
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_copy_loop1")
    asm.ldp_q_post(0, 1, 1, 32)
    asm.stp_q_post(0, 1, 0, 32)
    asm.sub_imm(2, 2, 4)
    asm.b("_copy_loop4")

    asm.label("_copy_loop1")
    asm.cbz(2, "_copy_done")
    asm.ldr_d_post(0, 1, 8)
    asm.str_d_post(0, 0, 8)
    asm.sub_imm(2, 2, 1)
    asm.b("_copy_loop1")

    asm.label("_copy_done")
    asm.ret()


# ==============================================================================
# Partial-Pivot Gauss-Jordan Matrix Inversion (K x K)
# ==============================================================================


def _emit_invert_matrix(asm: Arm64Asm) -> None:
    """_invert_matrix(x0=A, x1=A_inv, x2=aug, x3=K) -> x0 (0=ok, 1=singular).

    Preserves x19-x26, FP, LR. Uses NEON 128-bit fmls.2d for inner row elimination.
    """
    asm.add_f64_const("_inv_one", 1.0)
    asm.add_f64_const("_inv_eps", 1e-15)

    asm.label("_invert_matrix")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)

    asm.mov(19, 0)  # A
    asm.mov(20, 1)  # A_inv
    asm.mov(21, 2)  # aug
    asm.mov(22, 3)  # K
    asm.lsl_imm(23, 22, 1)  # K2 = 2 * K

    # Initialize aug[i, j] = A[i, j] and aug[i, K + j] = (i == j ? 1.0 : 0.0)
    asm.ldr_d_lit(7, "_inv_one")
    asm.eor_v16b(6, 6, 6)  # d6 = 0.0
    asm.movz(9, 0)  # i = 0
    asm.label("_inv_init_i")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_inv_init_done")
    asm.mul(10, 9, 22)  # i * K
    asm.mul(11, 9, 23)  # i * K2
    asm.movz(12, 0)  # j = 0
    asm.label("_inv_init_j")
    asm.cmp(12, 22)
    asm.b_cond("hs", "_inv_init_i_next")
    asm.add(13, 10, 12)
    asm.ldr_d_reg_lsl3(0, 19, 13)
    asm.add(14, 11, 12)
    asm.str_d_reg_lsl3(0, 21, 14)
    asm.add(14, 14, 22)
    asm.cmp(9, 12)
    asm.b_cond("eq", "_inv_set_one")
    asm.str_d_reg_lsl3(6, 21, 14)
    asm.b("_inv_init_j_next")
    asm.label("_inv_set_one")
    asm.str_d_reg_lsl3(7, 21, 14)
    asm.label("_inv_init_j_next")
    asm.add_imm(12, 12, 1)
    asm.b("_inv_init_j")
    asm.label("_inv_init_i_next")
    asm.add_imm(9, 9, 1)
    asm.b("_inv_init_i")
    asm.label("_inv_init_done")

    # Main Gauss-Jordan column loop: col = x24
    asm.movz(24, 0)
    asm.label("_inv_col_loop")
    asm.cmp(24, 22)
    asm.b_cond("hs", "_inv_extract")

    # Find pivot row piv = x25 with max |aug[r, col]| for r in col..K-1
    asm.mov(25, 24)
    asm.mul(10, 24, 23)
    asm.add(10, 10, 24)
    asm.ldr_d_reg_lsl3(0, 21, 10)
    asm.fabs_d(0, 0)  # d0 = maxv
    asm.add_imm(9, 24, 1)  # r = col + 1
    asm.label("_inv_piv_loop")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_inv_piv_done")
    asm.mul(10, 9, 23)
    asm.add(10, 10, 24)
    asm.ldr_d_reg_lsl3(1, 21, 10)
    asm.fabs_d(1, 1)
    asm.fcmp_d(1, 0)
    asm.b_cond("le", "_inv_piv_next")
    asm.fmov_d(0, 1)
    asm.mov(25, 9)
    asm.label("_inv_piv_next")
    asm.add_imm(9, 9, 1)
    asm.b("_inv_piv_loop")

    asm.label("_inv_piv_done")
    asm.ldr_d_lit(2, "_inv_eps")
    asm.fcmp_d(0, 2)
    asm.b_cond("ge", "_inv_not_sing")
    asm.movz(0, 1)
    asm.b("_inv_ret")

    asm.label("_inv_not_sing")
    # Swap rows col and piv if piv != col
    asm.cmp(25, 24)
    asm.b_cond("eq", "_inv_no_swap")
    asm.mul(10, 24, 23)  # col * K2
    asm.mul(11, 25, 23)  # piv * K2
    asm.add(10, 21, 10, shift_lsl=3)
    asm.add(11, 21, 11, shift_lsl=3)
    asm.movz(12, 0)
    asm.label("_inv_swap_loop")
    asm.cmp(12, 23)
    asm.b_cond("hs", "_inv_no_swap")
    asm.ldr_d_reg_lsl3(0, 10, 12)
    asm.ldr_d_reg_lsl3(1, 11, 12)
    asm.str_d_reg_lsl3(1, 10, 12)
    asm.str_d_reg_lsl3(0, 11, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_inv_swap_loop")

    asm.label("_inv_no_swap")
    # Scale pivot row: aug[col, j] *= 1.0 / aug[col, col]
    asm.mul(26, 24, 23)
    asm.add(26, 21, 26, shift_lsl=3)  # x26 = &aug[col, 0]
    asm.ldr_d_reg_lsl3(1, 26, 24)
    asm.ldr_d_lit(0, "_inv_one")
    asm.fdiv_d(0, 0, 1)  # d0 = inv_p
    asm.dup_2d_elem0(5, 0)  # v5 = [inv_p, inv_p]
    asm.mov(10, 26)
    asm.mov(12, 23)  # remaining count = K2 (always even!)
    asm.label("_inv_scale_loop")
    asm.cbz(12, "_inv_scale_done")
    asm.ldr_q(2, 10, 0)
    asm.fmul_2d(2, 2, 5)
    asm.str_q_post(2, 10, 16)
    asm.sub_imm(12, 12, 2)
    asm.b("_inv_scale_loop")
    asm.label("_inv_scale_done")

    # Eliminate all rows r != col using NEON fmls.2d
    asm.movz(9, 0)  # r = 0
    asm.label("_inv_elim_r")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_inv_col_next")
    asm.cmp(9, 24)
    asm.b_cond("eq", "_inv_elim_r_next")
    asm.mul(10, 9, 23)
    asm.add(10, 21, 10, shift_lsl=3)  # x10 = &aug[r, 0]
    asm.ldr_d_reg_lsl3(0, 10, 24)  # d0 = factor = aug[r, col]
    asm.fcmp_d_zero(0)
    asm.b_cond("eq", "_inv_elim_r_next")
    asm.dup_2d_elem0(5, 0)  # v5 = [f, f]
    asm.mov(11, 26)  # &aug[col, 0]
    asm.mov(12, 23)  # K2 (always even)
    asm.label("_inv_elim_j")
    asm.cbz(12, "_inv_elim_r_next")
    asm.ldr_q(2, 10, 0)
    asm.ldr_q_post(3, 11, 16)
    asm.fmls_2d(2, 3, 5)
    asm.str_q_post(2, 10, 16)
    asm.sub_imm(12, 12, 2)
    asm.b("_inv_elim_j")

    asm.label("_inv_elim_r_next")
    asm.add_imm(9, 9, 1)
    asm.b("_inv_elim_r")

    asm.label("_inv_col_next")
    asm.add_imm(24, 24, 1)
    asm.b("_inv_col_loop")

    # Extract right half into A_inv
    asm.label("_inv_extract")
    asm.movz(9, 0)
    asm.label("_inv_ext_i")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_inv_ok")
    asm.mul(10, 9, 22)
    asm.mul(11, 9, 23)
    asm.add(11, 11, 22)
    asm.movz(12, 0)
    asm.label("_inv_ext_j")
    asm.cmp(12, 22)
    asm.b_cond("hs", "_inv_ext_i_next")
    asm.add(13, 11, 12)
    asm.ldr_d_reg_lsl3(0, 21, 13)
    asm.add(14, 10, 12)
    asm.str_d_reg_lsl3(0, 20, 14)
    asm.add_imm(12, 12, 1)
    asm.b("_inv_ext_j")
    asm.label("_inv_ext_i_next")
    asm.add_imm(9, 9, 1)
    asm.b("_inv_ext_i")

    asm.label("_inv_ok")
    asm.movz(0, 0)

    asm.label("_inv_ret")
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ==============================================================================
# Exact Projected Influence-Score Newey-West Bartlett HAC Variance
# ==============================================================================


def _emit_projected_hac_var(asm: Arm64Asm) -> None:
    """_compute_hac_var(x0=w_proj, x1=u, x2=psi, x3=N, x4=L, d0=dfk_scale) -> d0.

    Exact algebraic identity:
      psi[t] = w_proj[t] * u[t]
      var = dfk_scale * (sum_t psi[t]^2 + 2 * sum_{l=1..L} (1 - l/(L+1)) * sum_{t=l..N-1} psi[t]*psi[t-l])
    """
    asm.add_f64_const("_hac_one", 1.0)
    asm.add_f64_const("_hac_two", 2.0)

    asm.label("_compute_hac_var")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.sub_imm(SP, SP, 32)  # save d8..d11
    asm.stp_d(8, 9, SP, 0)
    asm.stp_d(10, 11, SP, 16)

    asm.mov(19, 2)  # psi
    asm.mov(20, 3)  # N
    asm.mov(21, 4)  # L
    asm.fmov_d(8, 0)  # d8 = dfk_scale

    # Pass 1: psi[t] = w_proj[t] * u[t] and s0 = sum(psi[t]^2) using 4-wide NEON
    asm.mov(9, 0)  # w_proj ptr
    asm.mov(10, 1)  # u ptr
    asm.mov(11, 19)  # psi ptr
    asm.mov(12, 20)  # rem = N
    asm.eor_v16b(0, 0, 0)  # s0 acc A
    asm.eor_v16b(1, 1, 1)  # s0 acc B

    asm.label("_hac_s0_loop4")
    asm.cmp_imm(12, 4)
    asm.b_cond("lo", "_hac_s0_tail2")
    asm.ldp_q_post(2, 3, 9, 32)
    asm.ldp_q_post(4, 5, 10, 32)
    asm.fmul_2d(2, 2, 4)
    asm.fmul_2d(3, 3, 5)
    asm.stp_q_post(2, 3, 11, 32)
    asm.fmla_2d(0, 2, 2)
    asm.fmla_2d(1, 3, 3)
    asm.sub_imm(12, 12, 4)
    asm.b("_hac_s0_loop4")

    asm.label("_hac_s0_tail2")
    asm.fadd_2d(0, 0, 1)
    asm.cmp_imm(12, 2)
    asm.b_cond("lo", "_hac_s0_tail1")
    asm.ldr_q_post(2, 9, 16)
    asm.ldr_q_post(4, 10, 16)
    asm.fmul_2d(2, 2, 4)
    asm.str_q_post(2, 11, 16)
    asm.fmla_2d(0, 2, 2)
    asm.sub_imm(12, 12, 2)

    asm.label("_hac_s0_tail1")
    asm.faddp_d(9, 0)  # d9 = var (running total)
    asm.cbz(12, "_hac_lags")
    asm.ldr_d(2, 9, 0)
    asm.ldr_d(4, 10, 0)
    asm.fmul_d(2, 2, 4)
    asm.str_d(2, 11, 0)
    asm.fmadd_d(9, 2, 2, 9)

    # Pass 2: Bartlett lags l = 1 .. min(L, N - 1)
    asm.label("_hac_lags")
    asm.cbz(21, "_hac_finish")
    asm.sub_imm(22, 20, 1)  # N - 1
    asm.cmp(21, 22)
    asm.csel(22, 21, 22, "lo")  # x22 = L_eff = min(L, N - 1)
    asm.cbz(22, "_hac_finish")

    # d10 = 1.0 / (double)(L + 1)
    asm.add_imm(9, 21, 1)
    asm.ucvtf_d_x(10, 9)
    asm.ldr_d_lit(11, "_hac_one")
    asm.fdiv_d(10, 11, 10)  # d10 = inv_lp1

    asm.movz(23, 1)  # lag = 1
    asm.label("_hac_lag_loop")
    asm.cmp(23, 22)
    asm.b_cond("hi", "_hac_finish")

    # gl = _dot_f64_neon(psi + lag * 8, psi, N - lag)
    asm.add(0, 19, 23, shift_lsl=3)
    asm.mov(1, 19)
    asm.sub(2, 20, 23)
    asm.bl("_dot_f64_neon")  # d0 = gl

    # wt = 1.0 - (double)lag * inv_lp1
    asm.ucvtf_d_x(1, 23)
    asm.ldr_d_lit(2, "_hac_one")
    asm.fmsub_d(1, 1, 10, 2)  # d1 = 1.0 - lag * inv_lp1
    asm.ldr_d_lit(3, "_hac_two")
    asm.fmul_d(1, 1, 3)  # d1 = 2.0 * wt
    asm.fmadd_d(9, 1, 0, 9)  # d9 += 2.0 * wt * gl

    asm.add_imm(23, 23, 1)
    asm.b("_hac_lag_loop")

    asm.label("_hac_finish")
    # Clamp strictly negative var (< 0.0) to 0.0 while preserving NaN (pl = N==0)
    asm.fcmp_d_zero(9)
    asm.b_cond("pl", "_hac_nonneg")
    asm.eor_v16b(9, 9, 9)
    asm.label("_hac_nonneg")
    asm.fmul_d(0, 9, 8)

    asm.ldp_d(8, 9, SP, 0)
    asm.ldp_d(10, 11, SP, 16)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ==============================================================================
# Zero-libc 17-Significant-Digit FP64 Scientific Printer ([-]D.DDDDDDDDDDDDDDDDe±DD)
# ==============================================================================


def _emit_print_f64_17(asm: Arm64Asm) -> None:
    """_print_f64_17(d0): print D0 in 17-sig-digit scientific notation via SYS_write.

    Preserves x19-x28, FP, LR. Clobbers x0-x16, d0-d5.
    """
    asm.add_f64_const("_pf17_ten", 10.0)
    asm.add_f64_const("_pf17_one", 1.0)
    asm.add_f64_const("_pf17_1e16", 10_000_000_000_000_000.0)
    asm.add_f64_const("_pf17_1e_16", 1e-16)
    asm.add_rodata("_pf17_zero_str", b"0.0000000000000000e+00", align=4)
    asm.add_rodata("_pf17_nan_str", b"nan", align=4)
    asm.add_rodata("_pf17_inf_str", b"inf", align=4)
    asm.add_rodata("_pf17_ninf_str", b"-inf", align=4)

    asm.label("_print_f64_17")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)

    # Non-finite guard: IEEE-754 exponent [62:52] == 0x7FF -> nan / inf / -inf
    asm.fmov_x_d(9, 0)
    asm.ubfx(10, 9, 52, 11)
    asm.cmp_imm(10, 0x7FF)
    asm.b_cond("ne", "_pf17_finite")
    asm.lsl_imm(11, 9, 12)
    asm.cbnz(11, "_pf17_is_nan")
    asm.tbz(9, 63, "_pf17_is_pinf")
    asm.movz(0, 1)
    asm.adr(1, "_pf17_ninf_str")
    asm.movz(2, 4)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b("_pf17_done")

    asm.label("_pf17_is_pinf")
    asm.movz(0, 1)
    asm.adr(1, "_pf17_inf_str")
    asm.movz(2, 3)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b("_pf17_done")

    asm.label("_pf17_is_nan")
    asm.movz(0, 1)
    asm.adr(1, "_pf17_nan_str")
    asm.movz(2, 3)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b("_pf17_done")

    asm.label("_pf17_finite")
    # Zero fast path
    asm.fcmp_d_zero(0)
    asm.b_cond("ne", "_pf17_nonzero")
    asm.movz(0, 1)
    asm.adr(1, "_pf17_zero_str")
    asm.movz(2, 22)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b("_pf17_done")

    asm.label("_pf17_nonzero")
    # Sign flag in x9 (0 = +, 1 = -)
    asm.movz(9, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_pf17_pos")
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label("_pf17_pos")

    # Normalize d0 into [1.0, 10.0) tracking signed exponent in x10
    asm.movz(10, 0)
    asm.ldr_d_lit(1, "_pf17_ten")
    asm.ldr_d_lit(2, "_pf17_one")
    asm.ldr_d_lit(3, "_pf17_1e16")
    asm.ldr_d_lit(4, "_pf17_1e_16")

    # Coarse downscale by 1e16
    asm.label("_pf17_hi16")
    asm.fcmp_d(0, 3)
    asm.b_cond("lt", "_pf17_hi1")
    asm.fdiv_d(0, 0, 3)
    asm.add_imm(10, 10, 16)
    asm.b("_pf17_hi16")

    # Fine downscale by 10.0
    asm.label("_pf17_hi1")
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", "_pf17_lo16")
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(10, 10, 1)
    asm.b("_pf17_hi1")

    # Coarse upscale by 1e16
    asm.label("_pf17_lo16")
    asm.fcmp_d(0, 4)
    asm.b_cond("ge", "_pf17_lo1")
    asm.fmul_d(0, 0, 3)
    asm.sub_imm(10, 10, 16)
    asm.b("_pf17_lo16")

    # Fine upscale by 10.0
    asm.label("_pf17_lo1")
    asm.fcmp_d(0, 2)
    asm.b_cond("ge", "_pf17_norm_done")
    asm.fmul_d(0, 0, 1)
    asm.sub_imm(10, 10, 1)
    asm.b("_pf17_lo1")

    asm.label("_pf17_norm_done")
    # Multiply by exact 1e16 and round to nearest uint64
    asm.fmul_d(0, 0, 3)
    asm.fcvtns_x_d(11, 0)  # x11 in [10^16, 10^17]
    asm.mov_imm64(12, 100_000_000_000_000_000)  # 10^17
    asm.cmp(11, 12)
    asm.b_cond("lo", "_pf17_no_carry")
    asm.mov_imm64(11, 10_000_000_000_000_000)  # 10^16
    asm.add_imm(10, 10, 1)
    asm.label("_pf17_no_carry")

    # Build ASCII string forward at SP:
    # cursor = x14
    asm.add_imm(14, SP, 0)
    asm.cbz(9, "_pf17_skip_minus")
    asm.movz(7, 45)  # '-'
    asm.strb_post(7, 14, 1)
    asm.label("_pf17_skip_minus")

    # Extract 17 decimal digits into stack temp at SP+40..SP+56 backwards
    asm.add_imm(13, SP, 57)
    asm.movz(15, 10)
    asm.movz(8, 17)
    asm.label("_pf17_dig_loop")
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(13, 13, 1)
    asm.strb(7, 13, 0)
    asm.mov(11, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", "_pf17_dig_loop")

    # Write leading digit, '.', then 16 fractional digits
    asm.ldrb(7, 13, 0)
    asm.strb_post(7, 14, 1)
    asm.movz(7, 46)  # '.'
    asm.strb_post(7, 14, 1)
    asm.add_imm(13, 13, 1)
    asm.movz(8, 16)
    asm.label("_pf17_copy_frac")
    asm.ldrb(7, 13, 0)
    asm.strb_post(7, 14, 1)
    asm.add_imm(13, 13, 1)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", "_pf17_copy_frac")

    # Emit 'e' and '+' or '-'
    asm.movz(7, 101)  # 'e'
    asm.strb_post(7, 14, 1)
    asm.cmp_imm(10, 0)
    asm.b_cond("ge", "_pf17_exp_pos")
    asm.movz(7, 45)  # '-'
    asm.strb_post(7, 14, 1)
    asm.neg(10, 10)
    asm.b("_pf17_exp_digits")
    asm.label("_pf17_exp_pos")
    asm.movz(7, 43)  # '+'
    asm.strb_post(7, 14, 1)

    asm.label("_pf17_exp_digits")
    # If exp >= 100 emit 3 digits, else 2 digits
    asm.cmp_imm(10, 100)
    asm.b_cond("lo", "_pf17_exp_2d")
    asm.movz(15, 100)
    asm.udiv(6, 10, 15)
    asm.msub(10, 6, 15, 10)
    asm.add_imm(6, 6, 48)
    asm.strb_post(6, 14, 1)
    asm.label("_pf17_exp_2d")
    asm.movz(15, 10)
    asm.udiv(6, 10, 15)
    asm.msub(7, 6, 15, 10)
    asm.add_imm(6, 6, 48)
    asm.add_imm(7, 7, 48)
    asm.strb_post(6, 14, 1)
    asm.strb_post(7, 14, 1)

    # SYS_write(1, SP, x14 - SP)
    asm.add_imm(1, SP, 0)
    asm.sub(2, 14, 1)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.label("_pf17_done")
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ==============================================================================
# Helper: Emit Key=Value lines for Horizon Outputs
# ==============================================================================


def _emit_write_str_fn(asm: Arm64Asm) -> None:
    """_write_str(x0=ptr, x1=len): raw SYS_write(1, ptr, len)."""
    asm.label("_write_str")
    asm.mov(2, 1)
    asm.mov(1, 0)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.ret()


def _emit_kv_u64(asm: Arm64Asm, lbl: str, prefix: bytes, val_reg: int) -> None:
    asm.add_rodata(lbl, prefix, align=4)
    asm.mov(19, val_reg) if val_reg != 19 else None
    asm.adr(0, lbl)
    asm.mov_imm64(1, len(prefix))
    asm.bl("_write_str")
    asm.mov(0, 19)
    asm.bl("_print_u64")
    asm.adr(0, "_lit_nl")
    asm.movz(1, 1)
    asm.bl("_write_str")


def _emit_kv_f64(asm: Arm64Asm, lbl: str, prefix: bytes, val_dreg: int) -> None:
    asm.add_rodata(lbl, prefix, align=4)
    if val_dreg != 8:
        asm.fmov_d(8, val_dreg)
    asm.adr(0, lbl)
    asm.mov_imm64(1, len(prefix))
    asm.bl("_write_str")
    asm.fmov_d(0, 8)
    asm.bl("_print_f64_17")
    asm.adr(0, "_lit_nl")
    asm.movz(1, 1)
    asm.bl("_write_str")


# ==============================================================================
# Full Kernel Builder
# ==============================================================================


def build_lp_kernel() -> tuple[bytes, int]:
    asm = Arm64Asm()

    # Rodata literals shared across kernel
    asm.add_rodata("_lit_nl", b"\n", align=4)
    asm.add_rodata("_lit_h_pfx", b"H_", align=4)
    asm.add_rodata("_lit_n_sfx", b"_N=", align=4)
    asm.add_rodata("_lit_beta_sfx", b"_BETA=", align=4)
    asm.add_rodata("_lit_se_sfx", b"_SE_HAC=", align=4)
    asm.add_rodata("_lit_bmean_sfx", b"_BOOT_MEAN=", align=4)
    asm.add_rodata("_lit_bse_sfx", b"_BOOT_SE=", align=4)
    asm.add_f64_const("_c_one", 1.0)
    asm.add_f64_const("_c_thousand", 1000.0)
    asm.add_f64_const("_c_nan", float("nan"))

    # ------------------------------------------------------------------
    # Entry Point: _start(argc=x0, argv=x1)
    # ------------------------------------------------------------------
    asm.label("_start")
    asm.sub_imm(SP, SP, STATE_SIZE)
    asm.add_imm(STATE, SP, 0)  # x28 = state block pointer

    # Require argc >= 2
    asm.cmp_imm(0, 2)
    asm.b_cond("ge", "_args_ok")
    emit_write_literal(asm, "_err_usage", b"Usage: silicon_lp <data.bin>\n")
    emit_exit(asm, 1)

    asm.label("_args_ok")
    asm.ldr(0, 1, 8)  # argv[1]
    asm.movz(1, 64)  # min_size = 64
    asm.bl("_open_mmap_ro")
    _st_s(asm, 0, S_FILE_PTR)
    _st_s(asm, 1, S_FILE_SIZE)

    # Validate C2SLP001 header
    asm.mov(19, 0)  # file_ptr
    asm.ldr(9, 19, 0)
    asm.mov_imm64(10, MAGIC_U64)
    asm.cmp(9, 10)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 4)

    asm.label("_magic_ok")
    asm.ldr(20, 19, 8)   # T
    asm.ldr(21, 19, 16)  # K
    asm.ldr(22, 19, 24)  # H
    asm.ldr(23, 19, 32)  # hac_lag
    asm.ldr(24, 19, 40)  # flags
    asm.ldr(25, 19, 48)  # n_boot
    asm.ldr(26, 19, 56)  # boot_block

    _st_s(asm, 20, S_T)
    _st_s(asm, 21, S_K)
    _st_s(asm, 22, S_H)
    _st_s(asm, 23, S_HAC_LAG)
    _st_s(asm, 24, S_FLAGS)
    _st_s(asm, 25, S_N_BOOT)
    _st_s(asm, 26, S_BOOT_BLOCK)

    # Validate dimensions: 1 <= K <= 32, H < T, T - H > K
    asm.cbz(21, "_bad_dims")
    asm.cmp_imm(21, 32)
    asm.b_cond("hi", "_bad_dims")
    asm.cmp(22, 20)
    asm.b_cond("hs", "_bad_dims")
    asm.sub(9, 20, 22)
    asm.cmp(9, 21)
    asm.b_cond("hi", "_dims_ok")
    asm.label("_bad_dims")
    emit_exit(asm, 4)

    asm.label("_dims_ok")
    # Overflow-safe payload size check:
    # n_cols = 1 + K + is_lpiv (in [2, 34])
    # max_stride = (file_size - 64) / (n_cols * 8)
    # Require T <= max_stride, then T_stride = (T + 1) & ~1 <= max_stride.
    asm.add_imm(10, 21, 1)  # 1 + K
    asm.tbz(24, 2, "_no_z_col")
    asm.add_imm(10, 10, 1)  # + 1 for z
    asm.label("_no_z_col")
    asm.lsl_imm(11, 10, 3)  # n_cols * 8
    _ld_s(asm, 12, S_FILE_SIZE)
    asm.sub_imm(12, 12, 64)  # avail_bytes
    asm.udiv(13, 12, 11)     # max_stride
    asm.cmp(20, 13)
    asm.b_cond("hi", "_bad_dims")
    asm.add_imm(9, 20, 1)
    asm.lsr_imm(9, 9, 1)
    asm.lsl_imm(9, 9, 1)     # T_stride = (T + 1) & ~1
    asm.cmp(9, 13)
    asm.b_cond("hi", "_bad_dims")
    _st_s(asm, 9, S_T_STRIDE)

    asm.label("_size_ok")
    asm.add_imm(11, 19, 64)
    _st_s(asm, 11, S_Y_PTR)

    # Reject any non-finite (NaN / +/-Inf) input value in y, X, and optional z
    asm.lsl_imm(12, 9, 3)  # col_bytes = T_stride * 8
    asm.mov(14, 11)        # cur_col_ptr = y_ptr
    asm.movz(13, 0)        # col idx = 0
    asm.label("_val_col_loop")
    asm.cmp(13, 10)
    asm.b_cond("hs", "_val_done")
    asm.movz(15, 0)        # t = 0
    asm.label("_val_t_loop")
    asm.cmp(15, 20)
    asm.b_cond("hs", "_val_col_next")
    asm.ldr_reg_lsl3(0, 14, 15)
    asm.ubfx(1, 0, 52, 11)
    asm.cmp_imm(1, 0x7FF)
    asm.b_cond("eq", "_bad_nonfinite")
    asm.add_imm(15, 15, 1)
    asm.b("_val_t_loop")
    asm.label("_val_col_next")
    asm.add(14, 14, 12)
    asm.add_imm(13, 13, 1)
    asm.b("_val_col_loop")

    asm.label("_bad_nonfinite")
    emit_exit(asm, 6)

    asm.label("_val_done")

    # ------------------------------------------------------------------
    # Plan single contiguous anonymous workspace (all 16-byte aligned)
    # ------------------------------------------------------------------
    asm.movz(19, 0)  # cursor = 0
    # X_cols (256B), Z_cols (256B)
    _st_s(asm, 19, S_X_COLS)
    asm.add_imm(19, 19, 256)
    _st_s(asm, 19, S_Z_COLS)
    asm.add_imm(19, 19, 256)

    # K*K*8 -> x10
    asm.mul(10, 21, 21)
    asm.lsl_imm(10, 10, 3)
    _st_s(asm, 19, S_ZX_CUR)
    _emit_align16_add(asm, 19, 10)
    _st_s(asm, 19, S_ZX_INV)
    _emit_align16_add(asm, 19, 10)
    _st_s(asm, 19, S_ZZ)
    _emit_align16_add(asm, 19, 10)
    _st_s(asm, 19, S_ZZ_INV)
    _emit_align16_add(asm, 19, 10)

    # AUG = 2*K*K*8
    asm.lsl_imm(11, 10, 1)
    _st_s(asm, 19, S_AUG)
    _emit_align16_add(asm, 19, 11)

    # K*8 -> x11
    asm.lsl_imm(11, 21, 3)
    _st_s(asm, 19, S_ZY)
    _emit_align16_add(asm, 19, 11)
    _st_s(asm, 19, S_BETA)
    _emit_align16_add(asm, 19, 11)

    # T_stride * 8 -> x11 (already multiple of 16)
    _ld_s(asm, 11, S_T_STRIDE)
    asm.lsl_imm(11, 11, 3)
    _st_s(asm, 19, S_U)
    _emit_align16_add(asm, 19, 11)
    _st_s(asm, 19, S_W_PROJ)
    _emit_align16_add(asm, 19, 11)
    _st_s(asm, 19, S_PSI)
    _emit_align16_add(asm, 19, 11)

    # (H + 1) * 8 -> x11
    asm.add_imm(11, 22, 1)
    asm.lsl_imm(11, 11, 3)
    _st_s(asm, 19, S_OUT_N)
    _emit_align16_add(asm, 19, 11)
    _st_s(asm, 19, S_OUT_BETA)
    _emit_align16_add(asm, 19, 11)
    _st_s(asm, 19, S_OUT_SE)
    _emit_align16_add(asm, 19, 11)

    # Optional bootstrap allocations (only when n_boot > 0 && boot_block >= 1)
    asm.cbz(25, "_ws_alloc")
    asm.cbz(26, "_ws_alloc")
    asm.sub(12, 20, 22)  # Nc = T - H
    _st_s(asm, 12, S_BOOT_NC)
    asm.cmp(26, 12)
    asm.b_cond("hi", "_bad_dims")
    asm.sub(13, 12, 26)
    asm.add_imm(13, 13, 1)  # M = Nc - b + 1
    _st_s(asm, 13, S_BOOT_M)
    asm.udiv(14, 12, 26)  # n_blk = Nc / b
    _st_s(asm, 14, S_BOOT_NBLK)

    # B_ZX: M * K * K * 8 (overflow-guarded against 1 TiB ceiling)
    asm.mov_imm64(15, 1 << 40)
    asm.udiv(15, 15, 10)
    asm.cmp(13, 15)
    asm.b_cond("hi", "_bad_dims")
    asm.mul(14, 13, 10)  # M * K^2 * 8
    _st_s(asm, 19, S_B_ZX)
    _emit_align16_add(asm, 19, 14)

    # B_Zy: M * (H + 1) * K * 8 (overflow-guarded against 1 TiB ceiling)
    asm.add_imm(14, 22, 1)  # H + 1
    asm.mul(14, 14, 21)     # (H + 1) * K
    asm.lsl_imm(14, 14, 3)  # (H + 1) * K * 8
    asm.mov_imm64(15, 1 << 40)
    asm.udiv(15, 15, 14)
    asm.cmp(13, 15)
    asm.b_cond("hi", "_bad_dims")
    asm.mul(15, 13, 14)     # M * (H + 1) * K * 8
    _st_s(asm, 19, S_B_ZY)
    asm.add_imm(15, 15, 15)
    asm.lsr_imm(15, 15, 4)
    asm.lsl_imm(15, 15, 4)
    asm.add(19, 19, 15)

    # ZX_B, ZX_BI (K^2*8 each)
    _st_s(asm, 19, S_ZX_B)
    _emit_align16_add(asm, 19, 10)
    _st_s(asm, 19, S_ZX_BI)
    _emit_align16_add(asm, 19, 10)

    # ZY_B ((H+1)*K*8)
    _st_s(asm, 19, S_ZY_B)
    _emit_align16_add(asm, 19, 14)

    # BOOT_SUM, BOOT_SQ, BOOT_MEAN, BOOT_SE ((H+1)*8 each)
    _st_s(asm, 19, S_BOOT_SUM)
    _emit_align16_add(asm, 19, 11)
    _st_s(asm, 19, S_BOOT_SQ)
    _emit_align16_add(asm, 19, 11)
    _st_s(asm, 19, S_BOOT_MEAN)
    _emit_align16_add(asm, 19, 11)
    _st_s(asm, 19, S_BOOT_SE)
    _emit_align16_add(asm, 19, 11)

    asm.label("_ws_alloc")
    # Round total workspace size up to 16 KiB page
    asm.mov_imm64(10, 0x3FFF)
    asm.add(19, 19, 10)
    asm.lsr_imm(19, 19, 14)
    asm.lsl_imm(19, 19, 14)
    _st_s(asm, 19, S_WS_SIZE)
    emit_mmap_anon(asm, 19, 27)  # x27 = ws_ptr
    _st_s(asm, 27, S_WS_PTR)

    # Relocate all workspace slots [S_X_COLS .. S_BOOT_SE] by adding ws_ptr (x27)
    for slot in range(S_X_COLS, S_BOOT_SE + 8, 8):
        _ld_s(asm, 9, slot)
        asm.add(9, 9, 27)
        _st_s(asm, 9, slot)

    # Populate X_cols[0..K-1] and Z_cols[0..K-1]
    _ld_s(asm, 9, S_Y_PTR)
    _ld_s(asm, 10, S_T_STRIDE)
    asm.lsl_imm(10, 10, 3)  # col_bytes = T_stride * 8
    asm.add(11, 9, 10)  # X_base = y_ptr + col_bytes
    _ld_s(asm, 12, S_X_COLS)
    _ld_s(asm, 13, S_Z_COLS)
    asm.movz(14, 0)
    asm.label("_init_cols_loop")
    asm.cmp(14, 21)
    asm.b_cond("hs", "_init_cols_done")
    asm.str_reg_lsl3(11, 12, 14)
    asm.str_reg_lsl3(11, 13, 14)
    asm.add(11, 11, 10)
    asm.add_imm(14, 14, 1)
    asm.b("_init_cols_loop")

    asm.label("_init_cols_done")
    # If FLAG_LPIV (bit 2), override Z_cols[0] = z_ptr (currently in x11!)
    asm.tbz(24, 2, "_start_timer")
    asm.str(11, 13, 0)

    # ------------------------------------------------------------------
    # Start Apple Silicon Hardware Compute Timer (CNTVCT_EL0)
    # ------------------------------------------------------------------
    asm.label("_start_timer")
    asm.mrs_cntvct(9)
    _st_s(asm, 9, S_T0_TICKS)

    # N0 = (flags & FLAG_COMMON_SAMPLE) ? (T - H) : T  -> x23 (save in callee-saved)
    asm.mov(23, 20)
    asm.tbz(24, 0, "_n0_ready")
    asm.sub(23, 20, 22)
    asm.label("_n0_ready")

    # ------------------------------------------------------------------
    # Stage 1: Optional LP-IV First-Stage HAC-Robust Effective F-Statistic
    # ------------------------------------------------------------------
    asm.tbz(24, 2, "_build_zx0")
    # Build ZZ[K, K] = Z_0' Z_0 (symmetric)
    _ld_s(asm, 19, S_Z_COLS)
    _ld_s(asm, 25, S_ZZ)
    asm.movz(26, 0)  # i
    asm.label("_fs_zz_i")
    asm.cmp(26, 21)
    asm.b_cond("hs", "_fs_zz_done")
    asm.mov(27, 26)  # j = i
    asm.label("_fs_zz_j")
    asm.cmp(27, 21)
    asm.b_cond("hs", "_fs_zz_i_next")
    asm.ldr_reg_lsl3(0, 19, 26)
    asm.ldr_reg_lsl3(1, 19, 27)
    asm.mov(2, 23)
    asm.bl("_dot_f64_neon")
    asm.mul(9, 26, 21)
    asm.add(9, 9, 27)
    asm.str_d_reg_lsl3(0, 25, 9)
    asm.mul(9, 27, 21)
    asm.add(9, 9, 26)
    asm.str_d_reg_lsl3(0, 25, 9)
    asm.add_imm(27, 27, 1)
    asm.b("_fs_zz_j")
    asm.label("_fs_zz_i_next")
    asm.add_imm(26, 26, 1)
    asm.b("_fs_zz_i")

    asm.label("_fs_zz_done")
    _ld_s(asm, 0, S_ZZ)
    _ld_s(asm, 1, S_ZZ_INV)
    _ld_s(asm, 2, S_AUG)
    asm.mov(3, 21)
    asm.bl("_invert_matrix")
    asm.cbz(0, "_fs_inv_ok")
    emit_exit(asm, 5)

    asm.label("_fs_inv_ok")
    # Zy[i] = dot(Z_cols[i], X_cols[0], N0)
    _ld_s(asm, 25, S_ZY)
    _ld_s(asm, 27, S_X_COLS)
    asm.ldr(27, 27, 0)  # s_ptr = X_cols[0]
    asm.movz(26, 0)
    asm.label("_fs_zs_loop")
    asm.cmp(26, 21)
    asm.b_cond("hs", "_fs_zs_done")
    asm.ldr_reg_lsl3(0, 19, 26)
    asm.mov(1, 27)
    asm.mov(2, 23)
    asm.bl("_dot_f64_neon")
    asm.str_d_reg_lsl3(0, 25, 26)
    asm.add_imm(26, 26, 1)
    asm.b("_fs_zs_loop")

    asm.label("_fs_zs_done")
    # beta = ZZ_inv @ Zy
    _ld_s(asm, 26, S_ZZ_INV)
    _ld_s(asm, 19, S_BETA)
    asm.movz(27, 0)
    asm.label("_fs_pi_loop")
    asm.cmp(27, 21)
    asm.b_cond("hs", "_fs_pi_done")
    asm.mul(9, 27, 21)
    asm.add(0, 26, 9, shift_lsl=3)
    asm.mov(1, 25)
    asm.mov(2, 21)
    asm.bl("_dot_f64_neon")
    asm.str_d_reg_lsl3(0, 19, 27)
    asm.add_imm(27, 27, 1)
    asm.b("_fs_pi_loop")

    asm.label("_fs_pi_done")
    # u = s - Z @ pi
    _ld_s(asm, 0, S_U)
    _ld_s(asm, 1, S_X_COLS)
    asm.ldr(1, 1, 0)
    asm.mov(2, 23)
    asm.bl("_copy_f64_neon")
    _ld_s(asm, 25, S_Z_COLS)
    asm.movz(27, 0)
    asm.label("_fs_res_loop")
    asm.cmp(27, 21)
    asm.b_cond("hs", "_fs_res_done")
    asm.ldr_d_reg_lsl3(0, 19, 27)
    asm.fneg_d(0, 0)
    _ld_s(asm, 0, S_U)
    asm.ldr_reg_lsl3(1, 25, 27)
    asm.mov(2, 23)
    asm.bl("_axpy_f64_neon")
    asm.add_imm(27, 27, 1)
    asm.b("_fs_res_loop")

    asm.label("_fs_res_done")
    # w_proj = sum_j ZZ_inv[0, j] * Z_cols[j]
    _ld_s(asm, 0, S_W_PROJ)
    asm.mov(1, 23)
    asm.bl("_zero_f64_neon")
    asm.movz(27, 0)
    asm.label("_fs_wp_loop")
    asm.cmp(27, 21)
    asm.b_cond("hs", "_fs_wp_done")
    asm.ldr_d_reg_lsl3(0, 26, 27)
    _ld_s(asm, 0, S_W_PROJ)
    asm.ldr_reg_lsl3(1, 25, 27)
    asm.mov(2, 23)
    asm.bl("_axpy_f64_neon")
    asm.add_imm(27, 27, 1)
    asm.b("_fs_wp_loop")

    asm.label("_fs_wp_done")
    # dfk_s = (flags & FLAG_DFK) ? N0/(N0-K) : 1.0
    asm.ldr_d_lit(0, "_c_one")
    asm.tbz(24, 1, "_fs_hac_call")
    asm.ucvtf_d_x(0, 23)
    asm.sub(9, 23, 21)
    asm.ucvtf_d_x(1, 9)
    asm.fdiv_d(0, 0, 1)
    asm.label("_fs_hac_call")
    _ld_s(asm, 0, S_W_PROJ)
    _ld_s(asm, 1, S_U)
    _ld_s(asm, 2, S_PSI)
    asm.mov(3, 23)
    _ld_s(asm, 4, S_HAC_LAG)
    asm.bl("_compute_hac_var")  # d0 = var_pi0
    asm.ldr_d(2, 19, 0)  # pi_0
    asm.fmul_d(2, 2, 2)
    asm.fdiv_d(1, 2, 0)  # F = pi_0^2 / var_pi0 (+inf if var==0 & pi0!=0; nan if 0/0)
    asm.fmov_x_d(9, 1)
    _st_s(asm, 9, S_FS_FSTAT)

    # ------------------------------------------------------------------
    # Stage 2: Initial Gram Matrix Z_0' X_0 (4-wide NEON)
    # ------------------------------------------------------------------
    asm.label("_build_zx0")
    _ld_s(asm, 19, S_Z_COLS)
    _ld_s(asm, 25, S_X_COLS)
    _ld_s(asm, 26, S_ZX_CUR)

    asm.tbnz(24, 2, "_zx0_full")  # asymmetric if LP-IV

    # Symmetric X_0' X_0 (LP-OLS): half triangular + mirror
    asm.movz(27, 0)  # i
    asm.label("_zx0_sym_i")
    asm.cmp(27, 21)
    asm.b_cond("hs", "_zx0_done")
    asm.mov(22, 27)  # j = i (temporarily borrow x22; reload H from state after)
    asm.label("_zx0_sym_j")
    asm.cmp(22, 21)
    asm.b_cond("hs", "_zx0_sym_i_next")
    asm.ldr_reg_lsl3(0, 25, 27)
    asm.ldr_reg_lsl3(1, 25, 22)
    asm.mov(2, 23)
    asm.bl("_dot_f64_neon")
    asm.mul(9, 27, 21)
    asm.add(9, 9, 22)
    asm.str_d_reg_lsl3(0, 26, 9)
    asm.mul(9, 22, 21)
    asm.add(9, 9, 27)
    asm.str_d_reg_lsl3(0, 26, 9)
    asm.add_imm(22, 22, 1)
    asm.b("_zx0_sym_j")
    asm.label("_zx0_sym_i_next")
    asm.add_imm(27, 27, 1)
    asm.b("_zx0_sym_i")

    # Full Z_0' X_0 (LP-IV)
    asm.label("_zx0_full")
    asm.movz(27, 0)  # i
    asm.label("_zx0_f_i")
    asm.cmp(27, 21)
    asm.b_cond("hs", "_zx0_done")
    asm.movz(22, 0)  # j
    asm.label("_zx0_f_j")
    asm.cmp(22, 21)
    asm.b_cond("hs", "_zx0_f_i_next")
    asm.ldr_reg_lsl3(0, 19, 27)
    asm.ldr_reg_lsl3(1, 25, 22)
    asm.mov(2, 23)
    asm.bl("_dot_f64_neon")
    asm.mul(9, 27, 21)
    asm.add(9, 9, 22)
    asm.str_d_reg_lsl3(0, 26, 9)
    asm.add_imm(22, 22, 1)
    asm.b("_zx0_f_j")
    asm.label("_zx0_f_i_next")
    asm.add_imm(27, 27, 1)
    asm.b("_zx0_f_i")

    asm.label("_zx0_done")
    _ld_s(asm, 22, S_H)  # restore H

    # If FLAG_COMMON_SAMPLE: invert ZX_cur ONCE and build W_PROJ ONCE!
    asm.tbz(24, 0, "_horizon_loop_start")
    _ld_s(asm, 0, S_ZX_CUR)
    _ld_s(asm, 1, S_ZX_INV)
    _ld_s(asm, 2, S_AUG)
    asm.mov(3, 21)
    asm.bl("_invert_matrix")
    asm.cbz(0, "_common_inv_ok")
    emit_exit(asm, 5)

    asm.label("_common_inv_ok")
    _ld_s(asm, 0, S_W_PROJ)
    asm.mov(1, 23)
    asm.bl("_zero_f64_neon")
    _ld_s(asm, 26, S_ZX_INV)
    _ld_s(asm, 19, S_Z_COLS)
    asm.movz(27, 0)
    asm.label("_common_wp_loop")
    asm.cmp(27, 21)
    asm.b_cond("hs", "_horizon_loop_start")
    asm.ldr_d_reg_lsl3(0, 26, 27)
    _ld_s(asm, 0, S_W_PROJ)
    asm.ldr_reg_lsl3(1, 19, 27)
    asm.mov(2, 23)
    asm.bl("_axpy_f64_neon")
    asm.add_imm(27, 27, 1)
    asm.b("_common_wp_loop")

    # ------------------------------------------------------------------
    # Stage 3: Horizon Loop h = 0 .. H (x25 = h)
    # ------------------------------------------------------------------
    asm.label("_horizon_loop_start")
    asm.movz(25, 0)  # h = 0

    asm.label("_h_loop")
    asm.cmp(25, 22)
    asm.b_cond("hi", "_h_loop_done")

    # Nh = common ? (T - H) : (T - h) -> x23
    asm.sub(23, 20, 25)
    asm.tbz(24, 0, "_nh_ready")
    asm.sub(23, 20, 22)
    asm.label("_nh_ready")

    # Save OUT_N[h] = Nh
    _ld_s(asm, 9, S_OUT_N)
    asm.str_reg_lsl3(23, 9, 25)

    # If horizon-specific sample (!common_sample):
    #   if h > 0: O(K^2) incremental rank-1 downdate ZX_cur -= z_{T-h} x_{T-h}'
    #   invert ZX_cur -> ZX_inv, build W_PROJ[0..Nh-1]
    asm.tbnz(24, 0, "_h_solve")
    asm.cbz(25, "_h_inv_step")

    # Rank-1 downdate at drop = T - h (which equals Nh!)
    _ld_s(asm, 19, S_Z_COLS)
    _ld_s(asm, 26, S_X_COLS)
    _ld_s(asm, 27, S_ZX_CUR)
    asm.movz(9, 0)  # i
    asm.label("_down_i")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_h_inv_step")
    asm.ldr_reg_lsl3(10, 19, 9)
    asm.ldr_d_reg_lsl3(0, 10, 23)  # d0 = Z[i][drop]
    asm.mul(12, 9, 21)
    asm.add(12, 27, 12, shift_lsl=3)  # &ZX_cur[i, 0]
    asm.movz(11, 0)  # j
    asm.label("_down_j")
    asm.cmp(11, 21)
    asm.b_cond("hs", "_down_i_next")
    asm.ldr_reg_lsl3(13, 26, 11)
    asm.ldr_d_reg_lsl3(1, 13, 23)  # d1 = X[j][drop]
    asm.ldr_d_reg_lsl3(2, 12, 11)  # d2 = ZX_cur[i, j]
    asm.fmsub_d(2, 0, 1, 2)        # d2 = d2 - d0 * d1
    asm.str_d_reg_lsl3(2, 12, 11)
    asm.add_imm(11, 11, 1)
    asm.b("_down_j")
    asm.label("_down_i_next")
    asm.add_imm(9, 9, 1)
    asm.b("_down_i")

    asm.label("_h_inv_step")
    _ld_s(asm, 0, S_ZX_CUR)
    _ld_s(asm, 1, S_ZX_INV)
    _ld_s(asm, 2, S_AUG)
    asm.mov(3, 21)
    asm.bl("_invert_matrix")
    asm.cbz(0, "_h_inv_ok")
    emit_exit(asm, 5)

    asm.label("_h_inv_ok")
    _ld_s(asm, 0, S_W_PROJ)
    asm.mov(1, 23)
    asm.bl("_zero_f64_neon")
    _ld_s(asm, 26, S_ZX_INV)
    _ld_s(asm, 19, S_Z_COLS)
    asm.movz(27, 0)
    asm.label("_h_wp_loop")
    asm.cmp(27, 21)
    asm.b_cond("hs", "_h_solve")
    asm.ldr_d_reg_lsl3(0, 26, 27)
    _ld_s(asm, 0, S_W_PROJ)
    asm.ldr_reg_lsl3(1, 19, 27)
    asm.mov(2, 23)
    asm.bl("_axpy_f64_neon")
    asm.add_imm(27, 27, 1)
    asm.b("_h_wp_loop")

    # Solve for horizon h: Zy = Z_h' y_{+h}, beta = ZX_inv @ Zy
    asm.label("_h_solve")
    _ld_s(asm, 19, S_Z_COLS)
    _ld_s(asm, 26, S_Y_PTR)
    asm.add(26, 26, 25, shift_lsl=3)  # x26 = yh_ptr = y + h * 8
    _ld_s(asm, 27, S_ZY)
    asm.movz(9, 0)
    # Use stack-free callee-saved? We need i across bl: use x19=Z_cols, save i on stack?
    # Wait: x26=yh_ptr, x27=ZY, x25=h, x23=Nh, x21=K, x20=T, x22=H, x24=flags.
    # Let's push x22 (H) or simply reload H after loop so x22 is free as loop index!
    asm.movz(22, 0)  # i = 0
    asm.label("_h_zy_loop")
    asm.cmp(22, 21)
    asm.b_cond("hs", "_h_zy_done")
    asm.ldr_reg_lsl3(0, 19, 22)
    asm.mov(1, 26)
    asm.mov(2, 23)
    asm.bl("_dot_f64_neon")
    asm.str_d_reg_lsl3(0, 27, 22)
    asm.add_imm(22, 22, 1)
    asm.b("_h_zy_loop")

    asm.label("_h_zy_done")
    # beta = ZX_inv @ Zy
    _ld_s(asm, 19, S_ZX_INV)
    _ld_s(asm, 26, S_BETA)
    asm.movz(22, 0)
    asm.label("_h_beta_loop")
    asm.cmp(22, 21)
    asm.b_cond("hs", "_h_beta_done")
    asm.mul(9, 22, 21)
    asm.add(0, 19, 9, shift_lsl=3)
    asm.mov(1, 27)
    asm.mov(2, 21)
    asm.bl("_dot_f64_neon")
    asm.str_d_reg_lsl3(0, 26, 22)
    asm.add_imm(22, 22, 1)
    asm.b("_h_beta_loop")

    asm.label("_h_beta_done")
    # Store OUT_BETA[h] = BETA[0]
    asm.ldr_d(0, 26, 0)
    _ld_s(asm, 9, S_OUT_BETA)
    asm.str_d_reg_lsl3(0, 9, 25)

    # Residuals: u = yh - X @ beta
    _ld_s(asm, 0, S_U)
    _ld_s(asm, 1, S_Y_PTR)
    asm.add(1, 1, 25, shift_lsl=3)
    asm.mov(2, 23)
    asm.bl("_copy_f64_neon")

    _ld_s(asm, 19, S_X_COLS)
    asm.movz(22, 0)
    asm.label("_h_res_loop")
    asm.cmp(22, 21)
    asm.b_cond("hs", "_h_res_done")
    asm.ldr_d_reg_lsl3(0, 26, 22)
    asm.fneg_d(0, 0)
    _ld_s(asm, 0, S_U)
    asm.ldr_reg_lsl3(1, 19, 22)
    asm.mov(2, 23)
    asm.bl("_axpy_f64_neon")
    asm.add_imm(22, 22, 1)
    asm.b("_h_res_loop")

    asm.label("_h_res_done")
    # Compute Projected Influence-Score Newey-West HAC SE
    asm.ldr_d_lit(0, "_c_one")
    asm.tbz(24, 1, "_h_hac_lag_sel")
    asm.ucvtf_d_x(0, 23)
    asm.sub(9, 23, 21)
    asm.ucvtf_d_x(1, 9)
    asm.fdiv_d(0, 0, 1)

    asm.label("_h_hac_lag_sel")
    _ld_s(asm, 4, S_HAC_LAG)
    asm.tbz(24, 3, "_h_hac_call")
    asm.mov(4, 25)  # Lh = h when FLAG_HAC_HORIZON set

    asm.label("_h_hac_call")
    _ld_s(asm, 0, S_W_PROJ)
    _ld_s(asm, 1, S_U)
    _ld_s(asm, 2, S_PSI)
    asm.mov(3, 23)
    asm.bl("_compute_hac_var")
    asm.fsqrt_d(0, 0)
    _ld_s(asm, 9, S_OUT_SE)
    asm.str_d_reg_lsl3(0, 9, 25)

    _ld_s(asm, 22, S_H)  # restore H
    asm.add_imm(25, 25, 1)
    asm.b("_h_loop")

    asm.label("_h_loop_done")

    # ------------------------------------------------------------------
    # Stage 4: Optional Moving-Block Bootstrap (Block-Gram Sufficient Stats)
    # ------------------------------------------------------------------
    _ld_s(asm, 25, S_N_BOOT)
    _ld_s(asm, 26, S_BOOT_BLOCK)
    asm.cbz(25, "_stop_timer")
    asm.cbz(26, "_stop_timer")

    # Zero BOOT_SUM and BOOT_SQ
    asm.add_imm(1, 22, 1)
    _ld_s(asm, 0, S_BOOT_SUM)
    asm.bl("_zero_f64_neon")
    asm.add_imm(1, 22, 1)
    _ld_s(asm, 0, S_BOOT_SQ)
    asm.bl("_zero_f64_neon")

    # Block 0: B_ZX[0] = sum_{t=0..b-1} z_t x_t', B_Zy[0, h] = sum_{t=0..b-1} z_t y_{t+h}
    _ld_s(asm, 19, S_Z_COLS)
    _ld_s(asm, 23, S_X_COLS)
    _ld_s(asm, 27, S_B_ZX)
    asm.movz(24, 0)  # i
    asm.label("_b0_zx_i")
    asm.cmp(24, 21)
    asm.b_cond("hs", "_b0_zy_start")
    asm.movz(25, 0)  # j
    asm.label("_b0_zx_j")
    asm.cmp(25, 21)
    asm.b_cond("hs", "_b0_zx_i_next")
    asm.ldr_reg_lsl3(0, 19, 24)
    asm.ldr_reg_lsl3(1, 23, 25)
    asm.mov(2, 26)  # b
    asm.bl("_dot_f64_neon")
    asm.mul(9, 24, 21)
    asm.add(9, 9, 25)
    asm.str_d_reg_lsl3(0, 27, 9)
    asm.add_imm(25, 25, 1)
    asm.b("_b0_zx_j")
    asm.label("_b0_zx_i_next")
    asm.add_imm(24, 24, 1)
    asm.b("_b0_zx_i")

    asm.label("_b0_zy_start")
    _ld_s(asm, 27, S_B_ZY)
    _ld_s(asm, 23, S_Y_PTR)
    asm.movz(24, 0)  # h
    asm.label("_b0_zy_h")
    asm.cmp(24, 22)
    asm.b_cond("hi", "_bslide_start")
    asm.movz(25, 0)  # i
    asm.label("_b0_zy_i")
    asm.cmp(25, 21)
    asm.b_cond("hs", "_b0_zy_h_next")
    asm.ldr_reg_lsl3(0, 19, 25)
    asm.add(1, 23, 24, shift_lsl=3)
    asm.mov(2, 26)
    asm.bl("_dot_f64_neon")
    asm.mul(9, 24, 21)
    asm.add(9, 9, 25)
    asm.str_d_reg_lsl3(0, 27, 9)
    asm.add_imm(25, 25, 1)
    asm.b("_b0_zy_i")
    asm.label("_b0_zy_h_next")
    asm.add_imm(24, 24, 1)
    asm.b("_b0_zy_h")

    # Rolling O(1) window slide for m = 1 .. M-1
    asm.label("_bslide_start")
    _ld_s(asm, 23, S_BOOT_M)
    asm.movz(24, 1)  # m = 1
    asm.label("_bslide_m")
    asm.cmp(24, 23)
    asm.b_cond("hs", "_boot_reps_start")

    # add_t = m + b - 1 -> x25, sub_t = m - 1 -> x27
    asm.add(25, 24, 26)
    asm.sub_imm(25, 25, 1)
    asm.sub_imm(27, 24, 1)

    # Slide B_ZX[m] = B_ZX[m-1] + z[add_t]x[add_t]' - z[sub_t]x[sub_t]'
    asm.mul(9, 21, 21)  # K^2
    asm.lsl_imm(9, 9, 3)  # K^2 * 8
    _ld_s(asm, 10, S_B_ZX)
    asm.madd(11, 27, 9, 10)  # prev_zx
    asm.add(12, 11, 9)       # cur_zx
    _ld_s(asm, 13, S_Z_COLS)
    _ld_s(asm, 14, S_X_COLS)
    asm.movz(15, 0)  # i
    asm.label("_bsl_zx_i")
    asm.cmp(15, 21)
    asm.b_cond("hs", "_bsl_zy_start")
    asm.ldr_reg_lsl3(0, 13, 15)
    asm.ldr_d_reg_lsl3(0, 0, 25)  # z_add
    asm.ldr_reg_lsl3(1, 13, 15)
    asm.ldr_d_reg_lsl3(1, 1, 27)  # z_sub
    asm.mul(2, 15, 21)
    asm.add(3, 11, 2, shift_lsl=3)  # prev row
    asm.add(4, 12, 2, shift_lsl=3)  # cur row
    asm.movz(5, 0)  # j
    asm.label("_bsl_zx_j")
    asm.cmp(5, 21)
    asm.b_cond("hs", "_bsl_zx_i_next")
    asm.ldr_reg_lsl3(6, 14, 5)
    asm.ldr_d_reg_lsl3(2, 6, 25)  # x_add
    asm.ldr_d_reg_lsl3(3, 6, 27)  # x_sub
    asm.ldr_d_reg_lsl3(4, 3, 5)   # prev
    asm.fmadd_d(4, 0, 2, 4)
    asm.fmsub_d(4, 1, 3, 4)
    asm.str_d_reg_lsl3(4, 4, 5)
    asm.add_imm(5, 5, 1)
    asm.b("_bsl_zx_j")
    asm.label("_bsl_zx_i_next")
    asm.add_imm(15, 15, 1)
    asm.b("_bsl_zx_i")

    # Slide B_Zy[m, h, i] = B_Zy[m-1, h, i] + z_i[add_t]*y[add_t+h] - z_i[sub_t]*y[sub_t+h]
    asm.label("_bsl_zy_start")
    asm.add_imm(9, 22, 1)
    asm.mul(9, 9, 21)
    asm.lsl_imm(9, 9, 3)  # (H+1)*K*8
    _ld_s(asm, 10, S_B_ZY)
    asm.madd(11, 27, 9, 10)  # prev_zy
    asm.add(12, 11, 9)       # cur_zy
    _ld_s(asm, 14, S_Y_PTR)
    asm.movz(15, 0)  # h
    asm.label("_bsl_zy_h")
    asm.cmp(15, 22)
    asm.b_cond("hi", "_bslide_m_next")
    asm.add(0, 25, 15)
    asm.ldr_d_reg_lsl3(0, 14, 0)  # y_add
    asm.add(1, 27, 15)
    asm.ldr_d_reg_lsl3(1, 14, 1)  # y_sub
    asm.mul(2, 15, 21)
    asm.add(3, 11, 2, shift_lsl=3)
    asm.add(4, 12, 2, shift_lsl=3)
    asm.movz(5, 0)  # i
    asm.label("_bsl_zy_i")
    asm.cmp(5, 21)
    asm.b_cond("hs", "_bsl_zy_h_next")
    asm.ldr_reg_lsl3(6, 13, 5)
    asm.ldr_d_reg_lsl3(2, 6, 25)
    asm.ldr_d_reg_lsl3(3, 6, 27)
    asm.ldr_d_reg_lsl3(4, 3, 5)
    asm.fmadd_d(4, 2, 0, 4)
    asm.fmsub_d(4, 3, 1, 4)
    asm.str_d_reg_lsl3(4, 4, 5)
    asm.add_imm(5, 5, 1)
    asm.b("_bsl_zy_i")
    asm.label("_bsl_zy_h_next")
    asm.add_imm(15, 15, 1)
    asm.b("_bsl_zy_h")

    asm.label("_bslide_m_next")
    asm.add_imm(24, 24, 1)
    asm.b("_bslide_m")

    # Bootstrap replications: rep = 0 .. n_boot - 1
    asm.label("_boot_reps_start")
    asm.mov_imm64(9, 0x9E3779B97F4A7C15)
    _st_s(asm, 9, S_RNG_STATE)
    asm.movz(9, 0)
    _st_s(asm, 9, S_BOOT_VALID)

    asm.movz(24, 0)  # rep = 0
    asm.label("_boot_rep_loop")
    _ld_s(asm, 9, S_N_BOOT)
    asm.cmp(24, 9)
    asm.b_cond("hs", "_boot_finalize")

    # Zero ZX_B (K^2) and ZY_B ((H+1)*K)
    _ld_s(asm, 0, S_ZX_B)
    asm.mul(1, 21, 21)
    asm.bl("_zero_f64_neon")
    _ld_s(asm, 0, S_ZY_B)
    asm.add_imm(1, 22, 1)
    asm.mul(1, 1, 21)
    asm.bl("_zero_f64_neon")

    # Accumulate n_blk random blocks via NEON _axpy_f64_neon (alpha = 1.0)
    _ld_s(asm, 25, S_BOOT_NBLK)
    asm.movz(26, 0)  # q = 0
    asm.label("_boot_blk_loop")
    asm.cmp(26, 25)
    asm.b_cond("hs", "_boot_solve_rep")

    # XorShift64* draw: m = (x * mult) % M
    _ld_s(asm, 9, S_RNG_STATE)
    asm.eor_reg_lsr(9, 9, 9, 12)
    asm.eor_reg(9, 9, 9, shift_lsl=25)
    asm.eor_reg_lsr(9, 9, 9, 27)
    _st_s(asm, 9, S_RNG_STATE)
    asm.mov_imm64(10, 0x2545F4914F6CDD1D)
    asm.mul(11, 9, 10)
    _ld_s(asm, 12, S_BOOT_M)
    asm.udiv(13, 11, 12)
    asm.msub(27, 13, 12, 11)  # x27 = m

    # ZX_B += 1.0 * B_ZX[m]
    asm.mul(2, 21, 21)  # K^2
    asm.mul(9, 27, 2)
    _ld_s(asm, 1, S_B_ZX)
    asm.add(1, 1, 9, shift_lsl=3)
    _ld_s(asm, 0, S_ZX_B)
    asm.ldr_d_lit(0, "_c_one")
    asm.bl("_axpy_f64_neon")

    # ZY_B += 1.0 * B_ZY[m]
    asm.add_imm(2, 22, 1)
    asm.mul(2, 2, 21)  # (H+1)*K
    asm.mul(9, 27, 2)
    _ld_s(asm, 1, S_B_ZY)
    asm.add(1, 1, 9, shift_lsl=3)
    _ld_s(asm, 0, S_ZY_B)
    asm.ldr_d_lit(0, "_c_one")
    asm.bl("_axpy_f64_neon")

    asm.add_imm(26, 26, 1)
    asm.b("_boot_blk_loop")

    asm.label("_boot_solve_rep")
    # Invert ZX_B ONCE per draw!
    _ld_s(asm, 0, S_ZX_B)
    _ld_s(asm, 1, S_ZX_BI)
    _ld_s(asm, 2, S_AUG)
    asm.mov(3, 21)
    asm.bl("_invert_matrix")
    asm.cbnz(0, "_boot_rep_next")

    # Count non-singular replication
    _ld_s(asm, 9, S_BOOT_VALID)
    asm.add_imm(9, 9, 1)
    _st_s(asm, 9, S_BOOT_VALID)

    # For h = 0 .. H: beta_h = dot(ZX_BI[0, :], ZY_B[h, :], K)
    _ld_s(asm, 19, S_ZX_BI)
    _ld_s(asm, 23, S_ZY_B)
    _ld_s(asm, 25, S_BOOT_SUM)
    _ld_s(asm, 26, S_BOOT_SQ)
    asm.movz(27, 0)  # h
    asm.label("_boot_h_loop")
    asm.cmp(27, 22)
    asm.b_cond("hi", "_boot_rep_next")
    asm.mov(0, 19)
    asm.mul(9, 27, 21)
    asm.add(1, 23, 9, shift_lsl=3)
    asm.mov(2, 21)
    asm.bl("_dot_f64_neon")  # d0 = bh
    asm.ldr_d_reg_lsl3(1, 25, 27)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 25, 27)
    asm.ldr_d_reg_lsl3(2, 26, 27)
    asm.fmadd_d(2, 0, 0, 2)
    asm.str_d_reg_lsl3(2, 26, 27)
    asm.add_imm(27, 27, 1)
    asm.b("_boot_h_loop")

    asm.label("_boot_rep_next")
    asm.add_imm(24, 24, 1)
    asm.b("_boot_rep_loop")

    # Finalize bootstrap mean & SE for h = 0 .. H using valid non-singular draw count n_valid
    asm.label("_boot_finalize")
    _ld_s(asm, 9, S_BOOT_VALID)
    _ld_s(asm, 19, S_BOOT_SUM)
    _ld_s(asm, 23, S_BOOT_SQ)
    _ld_s(asm, 25, S_BOOT_MEAN)
    _ld_s(asm, 26, S_BOOT_SE)

    asm.cbnz(9, "_boot_has_valid")
    asm.ldr_d_lit(0, "_c_nan")
    asm.movz(27, 0)
    asm.label("_boot_all_nan_h")
    asm.cmp(27, 22)
    asm.b_cond("hi", "_stop_timer")
    asm.str_d_reg_lsl3(0, 25, 27)
    asm.str_d_reg_lsl3(0, 26, 27)
    asm.add_imm(27, 27, 1)
    asm.b("_boot_all_nan_h")

    asm.label("_boot_has_valid")
    asm.ucvtf_d_x(3, 9)  # d3 = n_valid
    asm.cmp_imm(9, 1)
    asm.b_cond("hi", "_boot_ddof1")
    asm.ldr_d_lit(4, "_c_nan")
    asm.movz(27, 0)
    asm.label("_boot_one_valid_h")
    asm.cmp(27, 22)
    asm.b_cond("hi", "_stop_timer")
    asm.ldr_d_reg_lsl3(0, 19, 27)
    asm.str_d_reg_lsl3(0, 25, 27)
    asm.str_d_reg_lsl3(4, 26, 27)
    asm.add_imm(27, 27, 1)
    asm.b("_boot_one_valid_h")

    asm.label("_boot_ddof1")
    asm.sub_imm(10, 9, 1)
    asm.ucvtf_d_x(4, 10)  # d4 = n_valid - 1

    asm.movz(27, 0)
    asm.label("_boot_fin_h")
    asm.cmp(27, 22)
    asm.b_cond("hi", "_stop_timer")
    asm.ldr_d_reg_lsl3(0, 19, 27)
    asm.fdiv_d(1, 0, 3)  # d1 = mean
    asm.str_d_reg_lsl3(1, 25, 27)
    asm.ldr_d_reg_lsl3(2, 23, 27)
    asm.fmul_d(5, 1, 1)
    asm.fmsub_d(2, 3, 5, 2)  # sumsq - n_valid * mean^2
    asm.fdiv_d(2, 2, 4)      # / (n_valid - 1)
    asm.fcmp_d_zero(2)
    asm.b_cond("pl", "_boot_var_pos")  # preserve NaN, clamp only < 0
    asm.eor_v16b(2, 2, 2)
    asm.label("_boot_var_pos")
    asm.fsqrt_d(2, 2)
    asm.str_d_reg_lsl3(2, 26, 27)
    asm.add_imm(27, 27, 1)
    asm.b("_boot_fin_h")

    # ------------------------------------------------------------------
    # Stop Hardware Timer & Compute Exact Elapsed Milliseconds
    # ------------------------------------------------------------------
    asm.label("_stop_timer")
    asm.mrs_cntvct(9)
    _st_s(asm, 9, S_T1_TICKS)
    _ld_s(asm, 10, S_T0_TICKS)
    asm.sub(9, 9, 10)
    asm.mrs_cntfrq(11)
    asm.ucvtf_d_x(0, 9)
    asm.ucvtf_d_x(1, 11)
    asm.ldr_d_lit(2, "_c_thousand")
    asm.fmul_d(0, 0, 2)
    asm.fdiv_d(0, 0, 1)
    asm.fmov_x_d(9, 0)
    _st_s(asm, 9, S_COMPUTE_MS)

    # ------------------------------------------------------------------
    # Emit Parseable 17-Digit KEY=VALUE Stdout
    # ------------------------------------------------------------------
    _ld_s(asm, 19, S_T)
    _emit_kv_u64(asm, "_k_t", b"T=", 19)
    _ld_s(asm, 19, S_K)
    _emit_kv_u64(asm, "_k_k", b"K=", 19)
    _ld_s(asm, 19, S_H)
    _emit_kv_u64(asm, "_k_h", b"H=", 19)
    _ld_s(asm, 19, S_HAC_LAG)
    _emit_kv_u64(asm, "_k_lag", b"HAC_LAG=", 19)
    _ld_s(asm, 19, S_FLAGS)
    _emit_kv_u64(asm, "_k_flg", b"FLAGS=", 19)
    _ld_s(asm, 19, S_N_BOOT)
    _emit_kv_u64(asm, "_k_nb", b"N_BOOT=", 19)

    # Print FS_FSTAT if LP-IV
    _ld_s(asm, 24, S_FLAGS)
    asm.tbz(24, 2, "_print_horizons")
    _ld_s(asm, 9, S_FS_FSTAT)
    asm.fmov_d_x(8, 9)
    _emit_kv_f64(asm, "_k_fs", b"FS_FSTAT=", 8)

    # Print H_<h>_N, H_<h>_BETA, H_<h>_SE_HAC for h = 0 .. H
    asm.label("_print_horizons")
    _ld_s(asm, 22, S_H)
    asm.movz(25, 0)
    asm.label("_pr_h_loop")
    asm.cmp(25, 22)
    asm.b_cond("hi", "_print_boot")

    # H_<h>_N=<val>\n
    asm.adr(0, "_lit_h_pfx")
    asm.movz(1, 2)
    asm.bl("_write_str")
    asm.mov(0, 25)
    asm.bl("_print_u64")
    asm.adr(0, "_lit_n_sfx")
    asm.movz(1, 3)
    asm.bl("_write_str")
    _ld_s(asm, 9, S_OUT_N)
    asm.ldr_reg_lsl3(0, 9, 25)
    asm.bl("_print_u64")
    asm.adr(0, "_lit_nl")
    asm.movz(1, 1)
    asm.bl("_write_str")

    # H_<h>_BETA=<val>\n
    asm.adr(0, "_lit_h_pfx")
    asm.movz(1, 2)
    asm.bl("_write_str")
    asm.mov(0, 25)
    asm.bl("_print_u64")
    asm.adr(0, "_lit_beta_sfx")
    asm.movz(1, 6)
    asm.bl("_write_str")
    _ld_s(asm, 9, S_OUT_BETA)
    asm.ldr_d_reg_lsl3(0, 9, 25)
    asm.bl("_print_f64_17")
    asm.adr(0, "_lit_nl")
    asm.movz(1, 1)
    asm.bl("_write_str")

    # H_<h>_SE_HAC=<val>\n
    asm.adr(0, "_lit_h_pfx")
    asm.movz(1, 2)
    asm.bl("_write_str")
    asm.mov(0, 25)
    asm.bl("_print_u64")
    asm.adr(0, "_lit_se_sfx")
    asm.movz(1, 8)
    asm.bl("_write_str")
    _ld_s(asm, 9, S_OUT_SE)
    asm.ldr_d_reg_lsl3(0, 9, 25)
    asm.bl("_print_f64_17")
    asm.adr(0, "_lit_nl")
    asm.movz(1, 1)
    asm.bl("_write_str")

    asm.add_imm(25, 25, 1)
    asm.b("_pr_h_loop")

    # Optional bootstrap stdout
    asm.label("_print_boot")
    _ld_s(asm, 9, S_N_BOOT)
    asm.cbz(9, "_print_ms")
    _ld_s(asm, 9, S_BOOT_BLOCK)
    asm.cbz(9, "_print_ms")
    _ld_s(asm, 19, S_BOOT_VALID)
    _emit_kv_u64(asm, "_k_bv", b"BOOT_VALID=", 19)
    asm.movz(25, 0)
    asm.label("_pr_b_loop")
    asm.cmp(25, 22)
    asm.b_cond("hi", "_print_ms")

    asm.adr(0, "_lit_h_pfx")
    asm.movz(1, 2)
    asm.bl("_write_str")
    asm.mov(0, 25)
    asm.bl("_print_u64")
    asm.adr(0, "_lit_bmean_sfx")
    asm.movz(1, 11)
    asm.bl("_write_str")
    _ld_s(asm, 9, S_BOOT_MEAN)
    asm.ldr_d_reg_lsl3(0, 9, 25)
    asm.bl("_print_f64_17")
    asm.adr(0, "_lit_nl")
    asm.movz(1, 1)
    asm.bl("_write_str")

    asm.adr(0, "_lit_h_pfx")
    asm.movz(1, 2)
    asm.bl("_write_str")
    asm.mov(0, 25)
    asm.bl("_print_u64")
    asm.adr(0, "_lit_bse_sfx")
    asm.movz(1, 9)
    asm.bl("_write_str")
    _ld_s(asm, 9, S_BOOT_SE)
    asm.ldr_d_reg_lsl3(0, 9, 25)
    asm.bl("_print_f64_17")
    asm.adr(0, "_lit_nl")
    asm.movz(1, 1)
    asm.bl("_write_str")

    asm.add_imm(25, 25, 1)
    asm.b("_pr_b_loop")

    asm.label("_print_ms")
    _ld_s(asm, 9, S_COMPUTE_MS)
    asm.fmov_d_x(8, 9)
    _emit_kv_f64(asm, "_k_ms", b"COMPUTE_MS=", 8)

    # Cleanup mmap slabs & exit(0)
    _ld_s(asm, 0, S_WS_PTR)
    _ld_s(asm, 1, S_WS_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)
    _ld_s(asm, 0, S_FILE_PTR)
    _ld_s(asm, 1, S_FILE_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)
    emit_exit(asm, 0)

    # ------------------------------------------------------------------
    # Subroutines
    # ------------------------------------------------------------------
    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_print_u64_subroutine(asm)
    _emit_write_str_fn(asm)
    _emit_print_f64_17(asm)
    _emit_dot_f64_neon(asm)
    _emit_axpy_f64_neon(asm)
    _emit_zero_f64_neon(asm)
    _emit_copy_f64_neon(asm)
    _emit_invert_matrix(asm)
    _emit_projected_hac_var(asm)

    return asm.assemble()


def emit_lp_binary(out_path: pathlib.Path | None = None) -> dict:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    target = out_path or (repo_root / "build" / "silicon_lp")
    machine_bytes, code_len = build_lp_kernel()
    meta = emit_macho_arm64(machine_bytes, code_len, target, identifier="silicon_lp")
    return meta


if __name__ == "__main__":
    info = emit_lp_binary()
    print(
        f"Emitted {info['binary']} ({info['total_bytes']} bytes, "
        f"{info['instruction_count']} instructions, rodata={info['rodata_bytes']} B, "
        f"sha256={info['sha256'][:16]}...)"
    )
