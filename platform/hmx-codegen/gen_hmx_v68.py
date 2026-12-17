#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate build-time Hexagon v68 integer HMX inline header from hmx_v68_isa.json."""
import argparse
import json
from pathlib import Path


def encode_word(spec: dict, rs: int = 0, rt: int = 0) -> int:
    word = int(spec["base"], 16)
    if spec.get("rs_shift") is not None:
        word |= (rs & 0x1F) << spec["rs_shift"]
    if spec.get("rt_shift") is not None:
        word |= (rt & 0x1F) << spec["rt_shift"]
    return word


def generate(isa_path: Path, out_path: Path) -> None:
    isa = json.loads(isa_path.read_text(encoding="utf-8"))
    insns = isa["instructions"]
    regs = isa["pinned_registers"]
    ra = regs["rs_addr"]
    rw = regs["rs_weight"]
    rlim = regs["rt"]
    rz = regs["rt_zero"]

    clr = encode_word(insns["mxclracc"]["words"][0])
    bias = encode_word(insns["mxmem2_bias"]["words"][0], rs=ra)
    shl = encode_word(insns["mxaccshl"]["words"][0])
    pair0 = encode_word(insns["pair_ub_b"]["words"][0], rs=ra, rt=rlim)
    pair1 = encode_word(insns["pair_ub_b"]["words"][1], rs=rw, rt=rlim)
    dpair0 = encode_word(insns["deep_pair_ub_b"]["words"][0], rs=ra, rt=rlim)
    dpair1 = encode_word(insns["deep_pair_ub_b"]["words"][1], rs=rw, rt=rlim)
    store_uh = encode_word(insns["mxcvta_uh"]["words"][0], rs=ra, rt=rz)
    retain_uh = encode_word(insns["mxcvta_uh_r"]["words"][0], rs=ra, rt=rz)
    retain_ub = encode_word(insns["mxcvtr_ub_r"]["words"][0], rs=ra, rt=rz)

    header = f"""/* SPDX-License-Identifier: Apache-2.0 */
/* Auto-generated at build time by gen_hmx_v68.py from hmx_v68_isa.json. */
#ifndef HMX_V68_INLINE_H
#define HMX_V68_INLINE_H

#include <stdint.h>

static inline __attribute__((always_inline)) void hex_hmx_clracc(void) {{
    __asm__ volatile(".word 0x{clr:08x}" ::: "memory");
}}

static inline __attribute__((always_inline)) void hex_hmx_bias(const void *bias_ptr) {{
    register uintptr_t r_b __asm__("r{ra}") = (uintptr_t)(bias_ptr);
    __asm__ volatile(".word 0x{bias:08x}" :: "r"(r_b) : "memory");
}}

static inline __attribute__((always_inline)) void hex_hmx_mpy_ub_b(const void *act, const void *wt, uint32_t lim) {{
    register uintptr_t r_a __asm__("r{ra}") = (uintptr_t)(act);
    register uintptr_t r_w __asm__("r{rw}") = (uintptr_t)(wt);
    register uint32_t  r_l __asm__("r{rlim}") = (uint32_t)(lim);
    __asm__ volatile(".word 0x{pair0:08x}\\n\\t.word 0x{pair1:08x}"
                     :: "r"(r_a), "r"(r_w), "r"(r_l) : "memory");
}}

static inline __attribute__((always_inline)) void hex_hmx_mpy_ub_b_deep(const void *act, const void *wt, uint32_t lim) {{
    register uintptr_t r_a __asm__("r{ra}") = (uintptr_t)(act);
    register uintptr_t r_w __asm__("r{rw}") = (uintptr_t)(wt);
    register uint32_t  r_l __asm__("r{rlim}") = (uint32_t)(lim);
    __asm__ volatile(".word 0x{dpair0:08x}\\n\\t.word 0x{dpair1:08x}"
                     :: "r"(r_a), "r"(r_w), "r"(r_l) : "memory");
}}

static inline __attribute__((always_inline)) void hex_hmx_shl16(void) {{
    __asm__ volatile(".word 0x{shl:08x}" ::: "memory");
}}

static inline __attribute__((always_inline)) void hex_hmx_store_uh(void *dst, uint32_t z) {{
    register uintptr_t r_d __asm__("r{ra}") = (uintptr_t)(dst);
    register uint32_t  r_z __asm__("r{rz}") = (uint32_t)(z);
    __asm__ volatile(".word 0x{store_uh:08x}" :: "r"(r_d), "r"(r_z) : "memory");
}}

static inline __attribute__((always_inline)) void hex_hmx_retain_uh(void *dst, uint32_t z) {{
    register uintptr_t r_d __asm__("r{ra}") = (uintptr_t)(dst);
    register uint32_t  r_z __asm__("r{rz}") = (uint32_t)(z);
    __asm__ volatile(".word 0x{retain_uh:08x}" :: "r"(r_d), "r"(r_z) : "memory");
}}

static inline __attribute__((always_inline)) void hex_hmx_retain_ub(void *dst, uint32_t z) {{
    register uintptr_t r_d __asm__("r{ra}") = (uintptr_t)(dst);
    register uint32_t  r_z __asm__("r{rz}") = (uint32_t)(z);
    __asm__ volatile(".word 0x{retain_ub:08x}" :: "r"(r_d), "r"(r_z) : "memory");
}}

#define HEX_HMX_CLRACC()               hex_hmx_clracc()
#define HEX_HMX_BIAS(p)                hex_hmx_bias(p)
#define HEX_HMX_MPY_UB_B(a, w, lim)    hex_hmx_mpy_ub_b((a), (w), (lim))
#define HEX_HMX_MPY_UB_B_DEEP(a, w, l) hex_hmx_mpy_ub_b_deep((a), (w), (l))
#define HEX_HMX_SHL16()                hex_hmx_shl16()
#define HEX_HMX_STORE_UH(out, z)       hex_hmx_store_uh((out), (z))
#define HEX_HMX_RETAIN_UH(out, z)      hex_hmx_retain_uh((out), (z))
#define HEX_HMX_RETAIN_UB(out, z)      hex_hmx_retain_ub((out), (z))

#ifndef __builtin_HEXAGON_M8_mxmem2_bias
#define __builtin_HEXAGON_M8_mxmem2_bias(p) hex_hmx_bias(p)
#endif
#ifndef __builtin_HEXAGON_M8_mxcvta_uh_r
#define __builtin_HEXAGON_M8_mxcvta_uh_r(out, z) hex_hmx_retain_uh((out), (z))
#endif
#ifndef __builtin_HEXAGON_M8_mxcvtr_ub_r
#define __builtin_HEXAGON_M8_mxcvtr_ub_r(out, z) hex_hmx_retain_ub((out), (z))
#endif

#endif /* HMX_V68_INLINE_H */
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--isa",
        type=Path,
        default=Path(__file__).resolve().parent / "hmx_v68_isa.json",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    generate(args.isa, args.out)


if __name__ == "__main__":
    main()
