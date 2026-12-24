"""Verify raw ARM64 & NEON 128-bit FP64 instruction encodings against Apple's otool -tv."""

from __future__ import annotations

import pathlib
import re
import subprocess

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64

INVALID_PATTERNS = (
    re.compile(r"\.long\b"),
    re.compile(r"\.word\b"),
    re.compile(r"<unknown>", re.IGNORECASE),
    re.compile(r"\budf\b", re.IGNORECASE),
    re.compile(r"\bunimplemented\b", re.IGNORECASE),
    re.compile(r"\?\?\?"),
)


def _build_isa_sample(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()
    asm.add_f64_const("c_pi", 3.141592653589793)
    asm.add_f64x2_const("c_vec", 1.5, 2.5)

    asm.label("_start")
    asm.movz(0, 0x1234, 0)
    asm.movk(0, 0x5678, 16)
    asm.movn(1, 0x00FF, 0)
    asm.mov_imm64(2, 0x9E3779B97F4A7C15)
    asm.mov(3, 2)

    asm.add_imm(4, 3, 16)
    asm.sub_imm(5, 4, 8)
    asm.subs_imm(6, 5, 1)
    asm.cmp_imm(6, 0)
    asm.add(7, 4, 5, shift_lsl=3)
    asm.sub(8, 7, 5, shift_lsl=1)
    asm.mul(10, 4, 5)
    asm.madd(11, 4, 5, 6)
    asm.msub(12, 4, 5, 6)
    asm.udiv(13, 11, 4)
    asm.eor_reg(14, 13, 13, shift_lsl=25)
    asm.eor_reg_lsr(15, 14, 14, shift_lsr=12)
    asm.mrs_cntfrq(19)
    asm.mrs_cntvct(20)
    asm.csel(21, 19, 20, "lo")
    asm.ubfx(22, 20, 52, 11)

    asm.stp_pre(FP, LR, SP, -16)
    asm.ldp_post(FP, LR, SP, 16)

    # FP64 scalar & NEON 128-bit FP64
    asm.ldr_d_lit(0, "c_pi")
    asm.ldr_q_lit(1, "c_vec")
    asm.eor_v16b(2, 2, 2)
    asm.dup_2d_elem0(3, 0)
    asm.fadd_2d(4, 1, 3)
    asm.fmul_2d(5, 4, 3)
    asm.fmla_2d(2, 1, 5)
    asm.fmls_2d(2, 1, 3)
    asm.faddp_d(6, 2)
    asm.fmadd_d(7, 0, 6, 6)
    asm.fmsub_d(8, 0, 6, 7)
    asm.fsqrt_d(9, 8)
    asm.fabs_d(10, 9)
    asm.fneg_d(11, 10)
    asm.fcvtns_x_d(9, 11)
    asm.ucvtf_d_x(12, 9)
    asm.fmov_x_d(10, 12)
    asm.fmov_d_x(13, 10)

    asm.tbz(10, 2, "_exit")
    asm.tbnz(10, 0, "_exit")
    asm.label("_exit")
    asm.movz(0, 0)
    asm.movz(16, 1)
    asm.svc(0x80)

    code, code_len = asm.assemble()
    return emit_macho_arm64(code, code_len, out_path, identifier="lp_isa_test")


def _disassemble(binary: pathlib.Path) -> list[str]:
    proc = subprocess.run(["otool", "-tv", str(binary)], capture_output=True, text=True, check=True)
    return [
        line.split("\t", 1)[1]
        for line in proc.stdout.splitlines()
        if re.match(r"^[0-9a-fA-F]{16}\t", line)
    ]


def test_arm64_and_neon_encodings_valid(tmp_path: pathlib.Path) -> None:
    binary = tmp_path / "lp_isa_test"
    meta = _build_isa_sample(binary)
    insns = _disassemble(binary)
    assert len(insns) == meta["instruction_count"]

    bad = [line for line in insns if any(pat.search(line) for pat in INVALID_PATTERNS)]
    assert bad == [], f"Invalid instructions emitted: {bad}"

    text = "\n".join(insns)
    expected = {
        "eor_lsr": r"^eor\tx15, x14, x14, lsr #12$",
        "eor_lsl": r"^eor\tx14, x13, x13, lsl #25$",
        "cntfrq": r"^mrs\tx19, CNTFRQ_EL0$",
        "cntvct": r"^mrs\tx20, CNTVCT_EL0$",
        "csel": r"^csel\tx21, x19, x20, lo$",
        "ubfx": r"^ubfx\tx22, x20, #52, #11$",
        "dup_2d": r"^dup\.2d\tv3, v0\[0\]$",
        "fmla_2d": r"^fmla\.2d\tv2, v1, v5$",
        "fmls_2d": r"^fmls\.2d\tv2, v1, v3$",
        "faddp_d": r"^faddp\.2d\td6, v2$",
        "fmsub_d": r"^fmsub\td8, d0, d6, d7$",
        "svc_0x80": r"^svc\t#0x80$",
    }
    for name, pat in expected.items():
        assert re.search(pat, text, re.MULTILINE), f"Missing {name} ({pat}) in:\n{text}"
