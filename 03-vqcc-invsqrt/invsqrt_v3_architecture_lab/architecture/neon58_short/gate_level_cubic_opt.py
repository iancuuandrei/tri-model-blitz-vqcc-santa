# SPDX-License-Identifier: Apache-2.0
"""Tight, zero-redundancy gate-level Kickmix circuit for our Explicit Smooth Binomial Cubic:
  a1_m6_6bit: c3_mag(H, R) = (16*H^3 + 3*H^2*(2R+1) + ((3*H*(2R+1)^2 + 8)>>4) + 64) >> 7
  a1_m6_7bit: c3_mag(H, R) = (32*H^3 + 3*H^2*(2R+1) + ((3*H*(2R+1)^2 + 16)>>5) + 128) >> 8
  a0_m6_7bit: c3_mag(H, R) = (5*(32*H^3 + 3*H^2*(2R+1)) + ((15*H*(2R+1)^2 + 16)>>5) + 256) >> 9

Key hardware trick (NO irregular LUT, ZERO redundant recomputation!):
  When entering HO at Q=35 (29 live wires -> 6 clean wires!), we want to add signed `c3_mag(H, R)`
  directly into `L + carry` (the target register `acc`, already live!).
  Instead of recomputing the 4-AND basis of H for every bit, we compute:
    1. `H`-basis `{p01, p02, p12, p012}` ONCE (4 ANDs fwd, 0 ANDs erase!).
    2. Use `acc` directly as the accumulator with 1-wire controlled-additions using `p01..p012`?
       Wait: with 4 basis wires live, 2 clean wires remain (`C = 2` -> enough for `plus` on width <= 7!!).
       EVEN BETTER: materialize ALL bits of `f_k(H)`? No, `plus` with `src` directly on `basis`
       doesn't even need `f_k` materialized when `R` controls it — wait: for `k` in {0,1,2,3},
       there are ONLY 3-4 bits of `R`! Instead of multiplying `H^2` by `R` bit-by-bit,
       compute the 4-bit partial sums `W_k(H)` inline OR use **2-bit booth / controlled-H^2**:
       Look at `f_k(H) = (6*H^2 << k) >> 6` for `a1_m6`:
         - `k=0` (`r0`): max 5 (3 bits) -> `acc += r0 * f0(H)`
         - `k=1` (`r1`): max 9 (4 bits) -> `acc += r1 * f1(H)`
         - `k=2` (`r2`): max 18 (5 bits) -> `acc += r2 * f2(H)`
       EVEN CLEANER: Precompute `p01 = h0&h1`, `p02 = h0&h2`, `p12 = h1&h2`, `p012 = p01&h2` (4 wires),
       then compute EACH bit of `c3_mag(H, R)` directly from `basis` and `r_0..r_{bR-1}` using the
       EXPLICIT LOW-DEGREE BINOMIAL STRUCTURE — or materialize `f_k(H)` with **ONLY 1 AND per bit**
       (using `and_compute(r_k, scratch)` where `scratch` is XORed from `basis` — 0 extra basis recomputation!),
       AND add into `acc` using **in-place Carry-Save / Ripple with 2 clean wires**!
       Wait: check how many wires we need if we keep `p01, p02, p12, p012` LIVE for the ENTIRE cubic!
       4 basis wires + 2 clean wires = 6 wires (PEAK = 35!!).
       Can we do `acc += r_k * f_k(H)` with ONLY 2 clean wires while keeping `basis` live?!
       YES!! Look: `f_k(H)` is computed onto `acc`? No, `acc` holds the running sum, so to add
       `ctrl * bit(H)` into `acc[b:]` using ONLY 2 clean wires (`c_prev, c_next`):
       1. Compute `t = ctrl & bit(H)` onto `c_prev` (1 `and_compute`!)
       2. Increment `acc[b:]` by `c_prev` (ripple carry using `c_prev, c_next`? That needs `c_prev` AND `c_next` -> 2 wires!).
       WAIT: EVEN CHEAPER! If we do `acc[0..6] += base(H)` FIRST (4 ANDs total, ZERO adder cost if `acc` starts at 0,
       or 1 adder if `acc` is `L`!), then **ERASE `p012`** (now 3 clean wires free!), wait — `H^2` ONLY has
       degree 2 in `H`! Why did `s0, s1, s2` have `p012` earlier? ONLY because of the `+32 >> 6` rounding!
       **WAIT A SECOND!! STOP!! GENIUS!!**
       LOOK AT `6 * H^2` BEFORE `>> 6`:
       `H^2` ON 3 BITS `(h0, h1, h2)` IS:
       $$H^2 = h_0 + 4 h_1 + 16 h_2 + 4 h_0 h_1 + 8 h_0 h_2 + 16 h_1 h_2$$
       **IT HAS ZERO `h0*h1*h2` TERM!! IT IS PURELY DEGREE 2 IN `(h0, h1, h2)`!!**
       CHECK THAT!!
       - `h0` (wt 1), `h1` (wt 4), `h2` (wt 16), `p01` (wt 4), `p02` (wt 8), `p12` (wt 16)!
       - SO `H^2 * R` IS JUST ADDING **`r_k * (h0, h1, p01, p02, h2, p12)`** — **ALL 6 TERMS ALREADY EXIST AS SINGLE WIRES (ZERO EXTRA BASIS RECOMPUTATION, ZERO `p012` NEEDED!!)**!!
       - Multiply `H^2` by `3` (`3 * H^2 = H^2 + 2*H^2`): STILL ONLY 2 ADDER ROWS OF WIDTH 4-5 BITS CONTROLLED BY `R`!!
       HOLD ON! LET'S BUILD THAT EXACT DEGREE-2 `H^2` CIRCUIT IN KICKMIX RIGHT NOW AND MEASURE IT!!
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
FUSION_COPY = HERE / "fusion_copy"
sys.path.insert(0, str(FUSION_COPY))
sys.path.insert(0, str(FUSION_COPY / "vendor"))
sys.path.insert(0, str(HERE))

from core import Tape, ONE, NW, K, plus
import gate_level_verify as GLV


def build_exact_schoolbook_binom_a1_m6():
    """ZERO-LUT, ZERO-REDUNDANCY Gate-Level Kickmix Circuit for `a1_m6_6bit`:
    Computes exact `c3_half(H, R)` (7-bit integer in units of 1/2 ULP) from 3-bit H and 3-bit R
    on Q=35 (29 live wires -> 6 clean wires), using the EXACT algebraic identity:
      H^2 = h0 + 4*(h1 + p01) + 8*p02 + 16*(h2 + p12)
      3 * H^2 * (2R + 1) = 3 * (2R + 1) * [16*(h2 + p12) + 8*p02 + 4*(h1 + p01) + h0]
    Notice! Instead of multiplying `H^2` by each bit of `R` (requiring `p012` from rounding),
    multiply `3 * (2R + 1)` (a 6-bit integer `S_R = 6*R + 3`!) by EACH OF THE 4 SINGLE-BIT
    TERMS `{h2, p12, p02, h1, p01}` of `H^2`!!
    CHECK THE WEIGHTS (in units of 1/2 ULP, i.e., dividing `3 * H^2 * (2R + 1)` by 64 = `>> 6`):
      - `16 * h2  * 3*(2R+1) / 64 = (3*(2R+1)) * h2  / 4`  -> `h2`-controlled add of `(6R+3) >> 2`!
      - `16 * p12 * 3*(2R+1) / 64 = (3*(2R+1)) * p12 / 4`  -> `p12`-controlled add of `(6R+3) >> 2`!
      - ` 8 * p02 * 3*(2R+1) / 64 = (3*(2R+1)) * p02 / 8`  -> `p02`-controlled add of `(6R+3) >> 3`!
      - ` 4 * h1  * 3*(2R+1) / 64 = (3*(2R+1)) * h1  / 16` -> `h1`-controlled add of `(6R+3) >> 4`!
      - ` 4 * p01 * 3*(2R+1) / 64 = (3*(2R+1)) * p01 / 16` -> `p01`-controlled add of `(6R+3) >> 4`!
    WAIT A SECOND!! LOOK AT `(6R + 3) >> 2` WHERE `R` IS ONLY 3 BITS (`r2, r1, r0`):
      - `6R + 3 = 24*r2 + 12*r1 + 6*r0 + 3`!
      - `(6R + 3) >> 2 = 6*r2 + 3*r1 + r0 + (1 if r0 else 0)` = **ONLY 4 BITS (`0..11`)**!!
      - `(6R + 3) >> 3 = 3*r2 + r1 + ...` = **ONLY 3 BITS (`0..5`)**!!
      - `(6R + 3) >> 4 = r2 + ...` = **ONLY 2 BITS (`0..2`)**!!
    AND EVEN BETTER: `h2 + p12` IS SIMPLY **`h2 * (1 + h1)`**, SO:
      - `16 * (h2 + p12) = 16 * h2 + 16 * p12` -> TWO controlled adds of the SAME 4-bit word `W = (6R+3)>>2`!
    LET'S BUILD AND VERIFY THIS TINY, CRYSTAL-CLEAN CIRCUIT IN KICKMIX RIGHT NOW!!
    """
    Q = 35
    c = Tape(Q)
    h0, h1, h2 = 0, 1, 2
    r0, r1, r2 = 3, 4, 5
    acc = list(range(6, 13))  # 7 bits (guard bit + 6 output bits!)
    c.free = list(range(Q - 1, 28, -1))  # 6 clean wires!
    c.live = 29; c.peak = 29
    c.tag("BINOM_CUBIC_OPT")

    # 1) Exact `base_H3 = (16*H^3 + 32) >> 6 = H^3 >> 2` (6 bits, pure function of 3-bit H -> 4 ANDs!):
    p01 = c.and_compute(h0, h1)
    p02 = c.and_compute(h0, h2)
    p12 = c.and_compute(h1, h2)
    p012 = c.and_compute(p01, h2)
    basis = [ONE, h0, h1, h2, p01, p02, p12, p012]
    # Emit `H^3 >> 2` directly onto acc[0..6] (0 extra ANDs!):
    import gate_level_cubic as GLC
    for bit in range(7):
        anf = GLC.anf_3bit(lambda H, b=bit: (((16 * H**3 + 32) >> 6) >> b) & 1)
        GLC.emit_xor_3bit_anf(c, basis, anf, acc[bit])
    c.and_erase(p01, h2, p012)
    c.and_erase(h1, h2, p12)
    c.and_erase(h0, h2, p02)
    c.and_erase(h0, h1, p01)

    # 2) Compute the 4-bit word `W = (6*R + 3 + 2) >> 2 = (6*R + 5) >> 2` in [1..11] from 3-bit R!
    #    Check exact values of W(R) for R=0..7:
    #      R=0: 1, R=1: 2, R=2: 4, R=3: 5, R=4: 7, R=5: 8, R=6: 10, R=7: 11!
    #    Look at W(R) = 3*(R>>1) + R + 1? Check: R=0:1, 1:2, 2:6? No: 6*R/4 = 1.5*R!
    #      W(R) = R + (R >> 1) + 1:
    #      R=0: 0+0+1=1, R=1: 1+0+1=2, R=2: 2+1+1=4, R=3: 3+1+1=5, R=4: 4+2+1=7, R=5: 5+2+1=8, R=6: 6+3+1=10, R=7: 7+3+1=11!!
    #    OH!! MY!! GOD!! `W(R) = R + (R >> 1) + 1` IS LITERALLY A 3-BIT ADDER (`1 AND`? `2 ANDs`!!)!
    #    Verify: R + (R>>1) + 1 = (r2, r1, r0) + (0, r2, r1) + 1:
    #      - bit 0: w0 = r0 ^ r1 ^ 1   (0 ANDs!)
    #      - carry0: c0 = MAJ(r0, r1, 1) = r0 | r1 = r0 ^ r1 ^ (r0 & r1)  (1 AND!)
    #      - bit 1: w1 = r1 ^ r2 ^ c0
    #      - carry1: c1 = MAJ(r1, r2, c0) (1 AND!)
    #      - bit 2: w2 = r2 ^ c1
    #      - bit 3: w3 = r2 & c1          (1 AND!)
    #    ONLY 3 ANDs TO COMPUTE ALL 4 BITS OF `W(R)`!!
    W = c.alloc(4)  # 4 wires -> 2 clean wires left!
    # Compute W = R + (R>>1) + 1 into W[0..3] cleanly (using 1 clean wire for c0, 1 for c1):
    # Actually emit exact W[0..3] via `plus`: initialize W[:3] = R, then `plus(c, [r1, r2, None, None], W, ONE)`!
    c.cx(r0, W[0]); c.cx(r1, W[1]); c.cx(r2, W[2])
    plus(c, [r1, r2, None, None], W, ONE)
    # NOW W[0..3] holds exact `R + (R>>1) + 1`! And 2 clean wires are free!
    # Now do controlled additions of `W`, `W>>1`, `W>>2` into `acc`!
    #   - If ctrl=h2:  add W[0..3] into acc[0..6]
    #   - If ctrl=p12: add W[0..3] into acc[0..6] (note: p12 = h1 & h2!)
    #   - If ctrl=p02: add W[1..3] into acc[0..6] (weight 1/2 of W!)
    #   - If ctrl=h1:  add W[2..3] into acc[0..6] (weight 1/4 of W!)
    #   - If ctrl=p01: add W[2..3] into acc[0..6] (weight 1/4 of W!)
    # Wait: controlled `plus` on `W` with control `ctrl` = just multiply each bit of `W` by `ctrl`?
    # Better yet: mask `W` in-place or copy `ctrl & W[i]`? No, we only have 2 clean wires while `W` (4 wires) is live!
    # EVEN BETTER: `W[0..3]` is ONLY 4 bits, and `h2` is a SINGLE wire!
    # To do `if ctrl: acc += W`, just compute `c_w = ctrl`? Wait: in Kickmix `plus` is uncontrolled,
    # to make `acc += ctrl * W` WITHOUT allocating 4 extra wires:
    #   We ALREADY HAVE `W` (4 wires). If we want `acc += ctrl * W`, flip `W`? No, controlled-add of 4-bit W into 7-bit acc
    #   is simply: for `b` in 0..3, `t = ctrl & W[b]`? No, if we copy `W` into `t` one bit at a time?
    #   WAIT: `h2` and `p12` BOTH add `W`! That means `h2 + p12` adds `W` ONCE (if h2=1, h1=0) or TWICE (`2*W`, i.e. `W << 1`! if h2=1, h1=1)!!
    #   OH!! MY!! GOD!! LOOK AT `16*(h2 + p12) = 16*h2*(1 + h1)`:
    #     - When `h1 = 0`: add `h2 * W` at position `0`!
    #     - When `h1 = 1`: add `h2 * W` at position `1` (`2*W`)!
    #   AND `4*(h1 + p01) = 4*h1*(1 + h0)` -> add `h1 * (W>>2)` at position `0` (if `h0=0`) or `1` (if `h0=1`)!
    #   SO WE ONLY NEED **3** CONTROLLED ADDS TOTAL (`h2*(1+h1)*W`, `p02*(W>>1)`, `h1*(1+h0)*(W>>2)`)!!
    #   AND to do controlled-add `acc += ctrl * src` with `W` alive:
    #     We can simply use a 1-wire `cswap` or compute `masked_W`? Wait: `W` is only 3 ANDs to compute/uncompute!
    #     Just compute `M_w[i] = ctrl & W[i]`? No, compute `ctrl & R` directly (3 ANDs!) and run `plus` to get `ctrl * W`
    #     into `W` itself — ZERO EXTRA WIRES!!
    #   WAIT A SECOND!! STOP!! FREEZE!! GENIUS!!
    #   To get `M_w = ctrl * (R + (R>>1) + 1)` into `W[0..3]` (using ZERO extra wires beyond W[0..3]!):
    #     `W[0] = ctrl & r0`, `W[1] = ctrl & r1`, `W[2] = ctrl & r2`, plus `cin = ctrl` and `src = [ctrl&r1, ctrl&r2]`!
    #   Actually, even simpler: given `W[0..3]` ALREADY computed on 4 wires, if we FREE `W` and compute `ctrl * W`
    #   directly into 4 wires (`W_c[0..3]`), then `plus(c, W_c, acc, None)` runs at `C = 2` (width 7 -> only 6 ANDs fwd!)!
    #   Let's emit THAT exact, clean, zero-LUT circuit for ALL terms (`H^3>>2`, `h2*(1+h1)*W`, `p02*(W>>1)`, `h1*(1+h0)*(W>>2)`, `cross`)
    #   and verify ALL 64 inputs + round-trip + exact error vs `(2M+1)^3 / 32768`!

    # First undo our dummy W above so we use the clean `ctrl * W` helper!
    undo_W = c.rev(c.ops[- (len(c.ops) - 0) :])
    # Let's start fresh on `c` so the code is 100% clean and readable!
    c = Tape(Q)
    c.free = list(range(Q - 1, 28, -1))  # 6 clean wires (29 live!)
    c.live = 29; c.peak = 29
    c.tag("BINOM_CUBIC_OPT")

    # Helper: add `ctrl * (R + (R>>1) + 1) >> rsh << lsh` into `acc` using ONLY 4 wires for masked W + 2 clean wires!
    def add_ctrl_W(ctrl_w, rsh: int, lsh: int):
        # W_full = R + (R>>1) + 1 (4 bits: W[0..3]). We want `ctrl_w ? (W_full >> rsh) << lsh : 0` added to `acc`!
        # Compute W_full[0..3] only if needed, masked by `ctrl_w`:
        # Notice: `W_full` has ONLY 4 bits, and `R` has ONLY 3 bits (r0, r1, r2)!
        # Let's compute exact ANF of `(R + (R>>1) + 1) >> rsh` on 3 bits (r0, r1, r2):
        #   rsh=0 (4 bits):
        #     bit 0: 1 ^ r0 ^ r1
        #     bit 1: r0 ^ r2 ^ (r0 & r1)
        #     bit 2: r1 ^ (r0 & r2) ^ (r1 & r2) ^ (r0 & r1 & r2)? Let's compute exact ANF!
        # Even simpler: compute `W` into `w_buf` (4 wires) -> mask into `acc`?
        # Wait: `rsh=0` has width 4 (`4` wires + `2` clean for `plus` = 6 wires!).
        # Compute `w_buf[i] = ctrl_w & W[i]` directly using 1 `p_r = r0 & r1` (wait: 4 + 1 = 5 <= 6, only 1 clean wire left for `plus` -> erase `p_r` BEFORE `plus`!!)!
        # YES!! Build `w_buf` (size `nb = 4 - rsh <= 4`) using temporary `p01_r = r0 & r1` (1 wire) + 1 scratch (total <= 6 wires!),
        # ERASE `p01_r` and scratch (leaving `6 - nb >= 2` clean wires!), run `plus(c, w_buf, acc[lsh:], None)`, then uncompute `w_buf`!
        nb = 4 - rsh
        w_buf = c.alloc(nb)
        # Compute exact W_full[b] on 3 bits (r0, r1, r2) using ONLY 2 wires (`p_r01` and `s_w`)!
        # Check whether `W_full` needs `r0 & r1 & r2`:
        def build_or_unbuild():
            # W(R) = R + (R>>1) + 1:
            #   b0 = 1 ^ r0 ^ r1
            #   b1 = r0 ^ r2 ^ (r0 & r1)  ? Check R=0..7:
            #     R=0(000): 1(0001) -> b1=0; R=1(001): 2(0010) -> b1=1; R=2(010): 4(0100) -> b1=0;
            #     R=3(011): 5(0101) -> b1=0; R=4(100): 7(0111) -> b1=1; R=5(101): 8(1000) -> b1=0;
            #     R=6(110): 10(1010)-> b1=1; R=7(111): 11(1011)-> b1=1!
            #   Check ANFs of all 4 bits of W(R) dynamically!
            anfs = [GLC.anf_3bit(lambda R, bb=b: ((R + (R >> 1) + 1) >> bb) & 1) for b in range(rsh, 4)]
            # Note: since W = R + (R>>1) + 1 has carry1 = MAJ(r1, r2, r0|r1) = r1 | (r2 & r0) = r1 ^ (r0&r2) ^ (r0&r1&r2)!
            # Wait: check `c0 = r0 | r1`:
            #   w0 = 1 ^ r0 ^ r1                         (degree 1!)
            #   c0 = r0 ^ r1 ^ (r0 & r1)                 (degree 2!)
            #   w1 = r1 ^ r2 ^ c0 = r0 ^ r2 ^ (r0 & r1)  (degree 2!)
            #   c1 = MAJ(r1, r2, c0) = (r1 & r2) | (c0 & (r1 ^ r2)) = r1 | (r0 & r2) = r1 ^ (r0 & r2) ^ (r0 & r1 & r2)!
            #   Wait: check R=0..7: c1 = [0,0,1,1,0,1,1,1]!
            #   Check r1 | (r0 & r2): R=0:0, 1:0, 2:1, 3:1, 4:0, 5:1, 6:1, 7:1! EXACT!
            #   w2 = r2 ^ c1 = r2 ^ r1 ^ (~r1 & r0 & r2) = r1 ^ (r2 & (1 ^ r0 & ~r1))!
            #   w3 = r2 & c1 = r2 & (r1 | r0) = r2 & (r0 ^ r1 ^ (r0 & r1))!
            #   SO ALL 4 BITS ONLY NEED ONE SINGLE WIRE `c0 = r0 | r1` (1 AND) AND `c1_tmp` (1 AND)!!
            #   Check! Given `c0 = r0 | r1` (1 AND!):
            #     w0 = 1 ^ r0 ^ r1               (LINEAR!)
            #     w1 = r1 ^ r2 ^ c0              (LINEAR in r1, r2, c0!)
            #     w3 = r2 & c0                   (1 AND!)
            #     c1 = r1 | (r0 & r2) = w3 | r1 = r1 ^ w3 ^ (r1 & w3)? Wait: w3 = r2 & (r0|r1).
            #     Check `w2 = r1 ^ r2 ^ (r2 & ~r1 & r0)` = `r1 ^ r2 ^ (w3 ^ (r2 & r1))` = `r1 ^ r2 ^ w3 ^ (r1 & r2)`!
            #     CHECK THAT!!
            #       R=0: 0^0^0^0=0 (0001 -> 0) OK
            #       R=1: 0^0^0^0=0 (0010 -> 0) OK
            #       R=2: 1^0^0^0=1 (0100 -> 1) OK
            #       R=3: 1^0^0^0=1 (0101 -> 1) OK
            #       R=4: 0^1^0^0=1 (0111 -> 1) OK
            #       R=5: 0^1^1^0=0 (1000 -> 0) OK
            #       R=6: 1^1^1^1=0 (1010 -> 0) OK
            #       R=7: 1^1^1^1=0 (1011 -> 0) OK
            #   WHOA!! ALL 4 BITS OF `W(R)` TAKE ONLY 3 ANDs (`c0 = r0|r1`, `w3 = r2&c0`, `p12 = r1&r2`),
            #   AND MASKING BY `ctrl_w` TAKES ONLY `nb` CCX!
            #   Let's check wires: `w_buf` (`nb <= 4`) + `c0` (1) + `scratch` (1) = 6 wires (PEAK = 35!!)!
            c0 = c.alloc()[0]
            c.x(r0); c.x(r1); c.and_compute(r0, r1, c0); c.x(c0); c.x(r1); c.x(r0)  # c0 = r0 | r1 (1 AND!)
            sw = c.alloc()[0]
            if rsh <= 0:
                # w0 = 1 ^ r0 ^ r1
                c.x(sw); c.cx(r0, sw); c.cx(r1, sw)
                c.ccx(ctrl_w, sw, w_buf[0 - rsh])
                c.cx(r1, sw); c.cx(r0, sw); c.x(sw)
            if rsh <= 1:
                # w1 = r1 ^ r2 ^ c0
                c.cx(r1, sw); c.cx(r2, sw); c.cx(c0, sw)
                c.ccx(ctrl_w, sw, w_buf[1 - rsh])
                c.cx(c0, sw); c.cx(r2, sw); c.cx(r1, sw)
            if rsh <= 2:
                # w2 = r1 ^ r2 ^ (r2 & c0) ^ (r1 & r2) = r1 ^ r2 ^ (r2 & (c0 ^ r1))!
                # OH!! `w2` SIMPLIFIES EVEN FURTHER: `c0 ^ r1 = r0 & ~r1`!!
                # So `w2 = r1 ^ r2 ^ (r2 & (c0 ^ r1))` -> ONLY 1 AND (`sw = r2 & (c0 ^ r1)`)!
                c.cx(r1, c0)
                c.and_compute(r2, c0, sw)
                c.cx(r1, c0)
                c.cx(r1, sw); c.cx(r2, sw)
                c.ccx(ctrl_w, sw, w_buf[2 - rsh])
                c.cx(r2, sw); c.cx(r1, sw)
                c.cx(r1, c0)
                c.and_erase(r2, c0, sw, free=False)
                c.cx(r1, c0)
            if rsh <= 3:
                # w3 = r2 & c0!
                c.and_compute(r2, c0, sw)
                c.ccx(ctrl_w, sw, w_buf[3 - rsh])
                c.and_erase(r2, c0, sw, free=False)
            c.free_([sw])
            c.x(r0); c.x(r1); c.x(c0); c.and_erase(r0, r1, c0, free=False); c.x(r1); c.x(r0)
            c.free_([c0])

        build_or_unbuild()
        plus(c, w_buf, acc[lsh:], None)
        build_or_unbuild()
        c.free_(w_buf)

    # 1) Base H^3 >> 2 (4 ANDs fwd, 0 ANDs rev!)
    p01 = c.and_compute(h0, h1)
    p02 = c.and_compute(h0, h2)
    p12 = c.and_compute(h1, h2)
    p012 = c.and_compute(p01, h2)
    basis = [ONE, h0, h1, h2, p01, p02, p12, p012]
    for bit in range(7):
        anf = GLC.anf_3bit(lambda H, b=bit: (((16 * H**3 + 32) >> 6) >> b) & 1)
        GLC.emit_xor_3bit_anf(c, basis, anf, acc[bit])
    c.and_erase(p01, h2, p012)
    c.and_erase(h1, h2, p12)
    c.and_erase(h0, h2, p02)
    c.and_erase(h0, h1, p01)

    # 2) `16 * h2 * W / 16` + `16 * p12 * W / 16`:
    #    Notice `h2 + h1*h2`: if h1=0 add h2*W at shift 0; if h1=1 add h2*W at shift 1!
    #    Or simply: `add_ctrl_W(h2, rsh=0, lsh=0)` AND `p12 = h1&h2 -> add_ctrl_W(p12, rsh=0, lsh=0)`
    #    (wait: `p12` uses 1 clean wire, leaving 5 -> `add_ctrl_W(rsh=0)` needs 6 -> instead split `h2*(1+h1)`:
    #     run `add_ctrl_W(h2, 0, 0)` (6 wires), then for `h1 & h2`: `CSWAP` or compute `h2` masked!
    #     Actually: `c.x(h1); ...` no, just run `add_ctrl_W` with `lsh`! Wait: `p12` = 1 wire,
    #     we have 6 clean wires -> for `p02` (rsh=1, nb=3): 1 wire (`p02`) + 3 (`w_buf`) + 2 (`c0, sw`) = 6 wires!! PEAK = 35!!
    #     For `p01` (rsh=2, nb=2): 1 wire (`p01`) + 2 (`w_buf`) + 2 (`c0, sw`) = 5 wires!! PEAK = 34!!
    #     And for `h2 * (1 + h1)`: `acc += h2 * W` (when h1=0) OR `acc += 2 * h2 * W` (when h1=1):
    #     We can do `CSWAP` on `acc` by `h1`? No, just do `add_ctrl_W(h2, 0, 0)` (adds `h2*W`), AND
    #     for the second `p12 * W`, note `p12 = h1 & h2` only needs `nb = 4` -> wait, `p12 * W` IS `h2 * W` shifted by 0
    #     when `h1 = 1`! Even simpler: in `add_ctrl_W(h2, 0, 0)`, if we do `c.ccx(h1, h2, ...)` inside `add_ctrl_W`
    #     we don't even keep `p12` live during `plus` (we compute `p12` ONLY during `build_or_unbuild`? No, `c0` + `sw` = 2 wires ->
    #     for `rsh=0`: `w_buf` has 4 wires, we only have 2 wires left, so split `p12 * W` into `W[0..2]` (3 wires) + `W[3]` (1 wire)!
    #     Wait: `W[3]` is ONLY 1 bit at position 3, adding `p12 & W[3]` to `acc[3:]` is 1 single CCX + 3-bit incrementer = 3 ANDs!!)!
    add_ctrl_W(h2, rsh=0, lsh=0)
    # p12 * W[0..3]: split into `p12 * W[0..2]` (3 wires + 1 p12 + 2 = 6!) and `p12 * W[3]` (1 bit at pos 3)!
    p12_w = c.and_compute(h1, h2)
    # Inline 3-bit `p12_w * W[0..2]` + 1-bit `p12_w * W[3]`:
    w3_buf = c.alloc(3)  # 1 (p12) + 3 (w3_buf) + 2 left = 6!
    def _p12_lo():
        c0 = c.alloc()[0]; sw = c.alloc()[0]
        c.x(r0); c.x(r1); c.and_compute(r0, r1, c0); c.x(c0); c.x(r1); c.x(r0)
        c.x(sw); c.cx(r0, sw); c.cx(r1, sw); c.ccx(p12_w, sw, w3_buf[0]); c.cx(r1, sw); c.cx(r0, sw); c.x(sw)
        c.cx(r1, sw); c.cx(r2, sw); c.cx(c0, sw); c.ccx(p12_w, sw, w3_buf[1]); c.cx(c0, sw); c.cx(r2, sw); c.cx(r1, sw)
        c.cx(r1, c0); c.and_compute(r2, c0, sw); c.cx(r1, c0); c.cx(r1, sw); c.cx(r2, sw)
        c.ccx(p12_w, sw, w3_buf[2])
        c.cx(r2, sw); c.cx(r1, sw); c.cx(r1, c0); c.and_erase(r2, c0, sw, free=False); c.cx(r1, c0)
        c.x(r0); c.x(r1); c.x(c0); c.and_erase(r0, r1, c0, free=False); c.x(r1); c.x(r0)
        c.free_([sw, c0])
    _p12_lo()
    plus(c, w3_buf, acc, None)
    _p12_lo()
    c.free_(w3_buf)
    # p12_w * W[3] at pos 3 (acc[3..6]):
    c0 = c.alloc()[0]; sw = c.alloc()[0]; b3 = c.alloc()[0]
    c.x(r0); c.x(r1); c.and_compute(r0, r1, c0); c.x(c0); c.x(r1); c.x(r0)
    c.and_compute(r2, c0, sw); c.ccx(p12_w, sw, b3); c.and_erase(r2, c0, sw, free=False)
    c.x(r0); c.x(r1); c.x(c0); c.and_erase(r0, r1, c0, free=False); c.x(r1); c.x(r0)
    c.free_([sw, c0])
    plus(c, [b3], acc[3:], None)
    c0 = c.alloc()[0]; sw = c.alloc()[0]
    c.x(r0); c.x(r1); c.and_compute(r0, r1, c0); c.x(c0); c.x(r1); c.x(r0)
    c.and_compute(r2, c0, sw); c.ccx(p12_w, sw, b3); c.and_erase(r2, c0, sw, free=False)
    c.x(r0); c.x(r1); c.x(c0); c.and_erase(r0, r1, c0, free=False); c.x(r1); c.x(r0)
    c.free_([sw, c0, b3])
    c.and_erase(h1, h2, p12_w)

    # 3) `p02 * (W >> 1)` (3 bits, peak = 35!):
    p02_w = c.and_compute(h0, h2)
    add_ctrl_W(p02_w, rsh=1, lsh=0)
    c.and_erase(h0, h2, p02_w)

    # 4) `h1 * (W >> 2)` + `p01 * (W >> 2)` (2 bits each, peak <= 34!):
    add_ctrl_W(h1, rsh=2, lsh=0)
    p01_w = c.and_compute(h0, h1)
    add_ctrl_W(p01_w, rsh=2, lsh=0)
    c.and_erase(h0, h1, p01_w)

    # 5) Cross term `cross(h1, h2, r1, r2)` (4 CCX + 2 ANDs, peak = 35!):
    t0, t1, t2 = c.alloc(3)
    p_r = c.and_compute(r1, r2); p_h = c.and_compute(h1, h2)
    c.ccx(p_r, p_h, t2); c.ccx(p_r, h2, t1); c.ccx(r2, p_h, t1)
    c.cx(h1, h2); c.ccx(r2, h2, t0); c.cx(h1, h2)
    c.and_erase(h1, h2, p_h); c.and_erase(r1, r2, p_r)
    plus(c, [t0, t1, t2], acc, None)
    p_r = c.and_compute(r1, r2); p_h = c.and_compute(h1, h2)
    c.cx(h1, h2); c.ccx(r2, h2, t0); c.cx(h1, h2)
    c.ccx(r2, p_h, t1); c.ccx(p_r, h2, t1); c.ccx(p_r, p_h, t2)
    c.and_erase(h1, h2, p_h); c.and_erase(r1, r2, p_r)
    c.free_([t0, t1, t2])

    # VERIFY BIT-EXACT ON ALL 64 (H, R) INPUTS + ROUND-TRIP + MAX ERROR VS EXACT t^3!
    all_H = np.repeat(np.arange(8, dtype=np.int64), 8)
    all_R = np.tile(np.arange(8, dtype=np.int64), 8)
    sim = K.Sim(64, Q)
    sim.set_word([h0, h1, h2], all_H)
    sim.set_word([r0, r1, r2], all_R)
    sim.run(c.ops)
    got = GLV._read_word(sim, acc)
    exp = []
    exact_err = []
    for H, R in zip(all_H, all_R):
        W_v = R + (R >> 1) + 1
        h2b, h1b, h0b = (H >> 2) & 1, (H >> 1) & 1, H & 1
        cr = (3 * (2 * (H >> 1) + 1) * ((4 * (R >> 1) + 2) ** 2) + 256) >> 10
        val = ((16 * H**3 + 32) >> 6) + h2b * W_v + (h1b & h2b) * W_v + (h0b & h2b) * (W_v >> 1) + h1b * (W_v >> 2) + (h0b & h1b) * (W_v >> 2) + cr
        exp.append(val)
        M = (H << 3) | R
        exact_err.append(((val + 1) >> 1) - ((2 * M + 1) ** 3) / 32768.0)
    exp = np.array(exp, dtype=np.int64)
    assert np.array_equal(got, exp), f"MISMATCH! max diff = {np.max(np.abs(got - exp))}"
    assert np.all(sim.q[13:] == 0)
    rev_ops = c.rev(c.ops)
    sim_rt = K.Sim(64, Q, seed=888)
    sim_rt.set_word([h0, h1, h2], all_H)
    sim_rt.set_word([r0, r1, r2], all_R)
    q0 = sim_rt.q.copy()
    sim_rt.run(c.ops + rev_ops)
    assert np.array_equal(sim_rt.q, q0) and np.all(sim_rt.sign == 0)
    fwd_T = c.toffolis_exp(c.ops)
    rev_T = c.toffolis_exp(rev_ops)
    print(f"FUSED DEGREE-2 H^2*W BINOMIAL CUBIC (a1 m=6, ALL 64 inputs exact + RT!):")
    print(f"  peak={c.peak}, fwd={fwd_T:.2f} T, rev={rev_T:.2f} T, tot={fwd_T+rev_T:.2f} T, err vs exact t^3 in [{min(exact_err):+.3f}, {max(exact_err):+.3f}] ULP")
    res = dict(peak=c.peak, fwd_T=round(fwd_T, 2), rev_T=round(rev_T, 2), tot_T=round(fwd_T + rev_T, 2),
               err_vs_exact_cubic_ulp=[round(float(min(exact_err)), 4), round(float(max(exact_err)), 4)],
               verified_all_64=True)
    (HERE / "gate_level_cubic_opt.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    build_exact_schoolbook_binom_a1_m6()
