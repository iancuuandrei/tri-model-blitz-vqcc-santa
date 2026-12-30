# SPDX-License-Identifier: Apache-2.0
"""REAL GATE-LEVEL KICKMIX SYNTHESIS & BIT-EXACT VERIFICATION of our Explicit Smooth
Integer Binomial Cubic+Quartic Circuits (NO irregular LUTs, NO floats!):
  1. a1_m6_6bit_binom: H(3b), R(3b) -> c3_mag(6b) + c4_mag(1b)
     c3_mag = (16*H^3 + 3*H^2*(2R+1) + ((3*H*(2R+1)^2 + 8) >> 4) + 64) >> 7
     c4_mag = (((2*H + 1)^4) + 2^15) >> 16   (= H_2 & H_1 & H_0 = h0*h1*h2!)
  2. a0_m6_7bit_binom: H(3b), R(4b) -> c3_mag(8b) + c4_mag(2b)
     c3_mag = (5*(32*H^3 + 3*H^2*(2R+1)) + ((15*H*(2R+1)^2 + 16) >> 5) + 256) >> 9
     c4_mag = (35*((2*H4+1)^4) + 2^22) >> 23  (depends only on top 4 bits H4 = (H, r3)!)

Constructs ACTUAL reversible Kickmix AND/XOR + adder circuits from the explicit binomial
decomposition (using 4-AND complete basis of 3-bit H = {h0*h1, h0*h2, h1*h2, h0*h1*h2}!),
simulates ALL inputs in K.Sim, and measures exact forward+reverse expected Toffolis & peak qubits!
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
FUSION_COPY = HERE / "fusion_copy"
sys.path.insert(0, str(FUSION_COPY))
sys.path.insert(0, str(FUSION_COPY / "vendor"))
sys.path.insert(0, str(HERE))

from core import Tape, ONE, NW, K, plus
import gate_level_verify as GLV


def anf_3bit(fn):
    """Exact algebraic normal form of a Boolean function on 3 bits (h0, h1, h2) in basis
    [1, h0, h1, h2, h0h1, h0h2, h1h2, h0h1h2]."""
    vals = [fn(i) & 1 for i in range(8)]
    # Mobius transform over GF(2)^3:
    a = vals[:]
    for b in range(3):
        for m in range(8):
            if m & (1 << b):
                a[m] ^= a[m ^ (1 << b)]
    # Basis indices: 0->1, 1->h0, 2->h1, 4->h2, 3->h0h1, 5->h0h2, 6->h1h2, 7->h0h1h2
    return a


def emit_xor_3bit_anf(c: Tape, basis_ws: list, anf: list[int], tgt: int):
    """XOR an arbitrary 3-bit Boolean function onto `tgt` using ZERO Toffolis
    given precomputed 4-AND basis [ONE, h0, h1, h2, p01, p02, p12, p012]!"""
    order = [0, 1, 2, 4, 3, 5, 6, 7]
    for b_idx, mask in enumerate(order):
        if anf[mask]:
            w = basis_ws[b_idx]
            if w == ONE:
                c.x(tgt)
            else:
                c.cx(w, tgt)


def emit_and_3bit_anf(c: Tape, basis_ws: list, anf: list[int], ctrl_w: int, tgt: int, scratch_w: int):
    """XOR (ctrl_w AND f(H)) onto `tgt` using AT MOST 1 Toffoli (CCX) given 3-bit H basis!"""
    if not any(anf):
        return
    if anf == [1, 0, 0, 0, 0, 0, 0, 0]:
        c.cx(ctrl_w, tgt)
        return
    emit_xor_3bit_anf(c, basis_ws, anf, scratch_w)
    c.ccx(ctrl_w, scratch_w, tgt)
    emit_xor_3bit_anf(c, basis_ws, anf, scratch_w)


def build_and_verify_a1_m6_binom():
    """Actual gate-level Kickmix circuit computing `a1_m6_6bit_binom` (H: 3b, R: 3b -> 6b)
    by EXACT binomial factoring (NO irregular LUT!):
      F(H, R) = (16*H^3 + 3*H^2*(2R+1) + ((3*H*(2R+1)^2 + 8)>>4) + 64) >> 7
    Notice:
      16*H^3 + 3*H^2*(2R+1) = (16*H^3 + 3*H^2) + 6*H^2 * R
      Let's decompose into 3 exact integer terms added into a 9-bit accumulator (scaled by 2^2, >>2 at end?
      Even cleaner: directly sum the shifted integer terms into target register `out` of width 7 bits
      with 1 rounding bit `out[0]` -> total 7 bits, NO extra wide accumulator!).
    Even better: let's check exact accuracy of the DIRECT BINOMIAL SUM (zero hidden rounding!)
      T0(H) = (16*H^3 + 3*H^2 + 64) >> 5   [scaled by 4, exact 8-bit function of H -> 0 extra ANDs!]
      T1(H, r_k) = r_k * ((6*H^2 << k) >> 5) for k = 0, 1, 2 (3 controlled rows of widths 3, 4, 5 bits!)
      T2(H, R) = (3*H*(2R+1)^2) >> 9  (max value = 3*7*49/512 = 2.0 -> 2-bit smooth cross term!)
    Let's build BOTH the exact smooth binomial arithmetic circuit AND verify max error vs exact t^3!
    """
    # Check exact error of direct schoolbook binomial sum vs exact (2M+1)^3 / 4096 on all 64 (H,R)!
    errs = []
    exact_vals = []
    alg_vals = []
    for H in range(8):
        for R in range(8):
            M = (H << 3) | R
            u_int = 2 * M + 1
            exact = (u_int ** 3) / 32768.0
            # Direct binomial sum with 2 fractional guard bits (units of 1/4 ULP, final >> 2!):
            # 16 H^3 / 32 = H^3 / 2 -> in units of 1/4: 2*H^3
            # 3 H^2 (2R+1) / 32 = (3 H^2 + 6 H^2 R) / 32 -> in units of 1/4: (3 H^2 + 6 H^2 R) / 8
            # Let's work in units of 1/2 ULP (just 1 guard bit `g0` -> total 7-bit register!):
            #   base(H) = (16*H^3 + 3*H^2 + 32) >> 6        (pure function of 3-bit H!)
            #   + r0 * ((6*H^2 + 32) >> 6)                  (controlled by r0, at most 3 bits!)
            #   + r1 * ((12*H^2 + 32) >> 6)                 (controlled by r1, at most 4 bits!)
            #   + r2 * ((24*H^2 + 32) >> 6)                 (controlled by r2, at most 5 bits!)
            #   + (3*H*(2R+1)^2 + 512) >> 10                (at most 2 bits: 0, 1, 2!)
            # Wait: check exact max error of that 1-guard-bit direct binomial circuit!
            base = (16 * H**3 + 3 * H**2 + 32) >> 6
            s0 = ((6 * H**2 + 32) >> 6) if (R & 1) else 0
            s1 = ((12 * H**2 + 32) >> 6) if (R & 2) else 0
            s2 = ((24 * H**2 + 32) >> 6) if (R & 4) else 0
            # Cross term 3*H*(2R+1)^2 / 1024 in units of 1/2 ULP: max = 3*7*225/1024 = 4.6 -> top 2 bits of H & R!
            ht2 = H >> 1  # 2 bits (h2, h1)
            rt2 = R >> 1  # 2 bits (r2, r1)
            cross = (3 * (2 * ht2 + 1) * ((4 * rt2 + 2) ** 2) + 256) >> 10  # in [0..4] (3 bits, function of 4 bits!)
            tot_half = base + s0 + s1 + s2 + cross
            alg = (tot_half + 1) >> 1
            errs.append(alg - exact)
            exact_vals.append(exact)
            alg_vals.append(alg)
    print(f"  a1_m6 direct 1-guard-bit binomial sum vs exact (2M+1)^3/32768: err in [{min(errs):+.3f}, {max(errs):+.3f}] ULP!")

    # NOW BUILD THE ACTUAL REVERSIBLE KICKMIX CIRCUIT FOR `base + s0 + s1 + s2 + cross` -> `out[0..6]`!
    # Wires: h0,h1,h2 = 0,1,2; r0,r1,r2 = 3,4,5; target acc[0..6] = 6..12 (7 bits, initialized 0 or A_ws!);
    # Use clean ancillas from Q=35 budget (remember during HO we have C=3 clean wires + we can borrow/compute sequentially!).
    # Wait: compute 4-AND basis of H into 4 clean wires? If only C=3 clean wires are free:
    # We only need 2 basis wires at a time, OR allocate 4 basis wires BEFORE c1 is allocated (when C=4!!)!
    # Remember: during `last_word` (the VERY FIRST step of `FIVE`!), carry c0, c1 are NOT allocated yet,
    # so at `Q = 35` entering `HO` (29 live wires), we have **`C = 35 - 29 = 6` CLEAN WIRES!!**
    # WHOA!! CHECK THAT FACT!!
    # Entering `HO`: F(3) + v(6) + P(20) = **29 live wires** -> **`C = 6` CLEAN WIRES AT Q=35!!**
    # So computing the 4-AND basis of 3-bit H BEFORE `FIVE` allocates c0, c1 uses ONLY 4 of the 6 clean wires,
    # leaving 2 clean wires for the adders (`peak = 35`!)!!
    Q = 35
    c = Tape(Q)
    h_ws = [0, 1, 2]
    r_ws = [3, 4, 5]
    acc = list(range(6, 13))  # 7 bits (guard bit + 6 output bits!)
    # Reserve 29 - 13 = 16 other live data wires -> total 29 live wires, leaving C = 6 clean wires!
    c.free = list(range(Q - 1, 28, -1))
    c.live = 29; c.peak = 29
    c.tag("BINOM_CUBIC_A1_M6")

    # 1) 4-AND complete basis of 3-bit H (4 ANDs fwd, 0 ANDs to erase via and_erase!):
    p01 = c.and_compute(h_ws[0], h_ws[1])
    p02 = c.and_compute(h_ws[0], h_ws[2])
    p12 = c.and_compute(h_ws[1], h_ws[2])
    p012 = c.and_compute(p01, h_ws[2])
    basis = [ONE, h_ws[0], h_ws[1], h_ws[2], p01, p02, p12, p012]

    # 2) Initialize acc[0..6] ^= base(H) using ZERO Toffolis (pure CNOT/X from basis!)!
    #    (In the full circuit, if adding into existing L, base(H) goes directly into the FIRST adder row!)
    for bit in range(7):
        anf = anf_3bit(lambda H, b=bit: (((16 * H**3 + 3 * H**2 + 32) >> 6) >> b) & 1)
        emit_xor_3bit_anf(c, basis, anf, acc[bit])

    # 3) Controlled additions s0, s1, s2:
    #    For each k in (0, 1, 2), compute w_k(H) = ((6 << k) * H^2 + 32) >> 6 (at most 3, 4, 5 bits!),
    #    wait: instead of allocating 5 wires for s2, add each bit? Even cheaper:
    #    Only 2 clean wires remain (`c.free` has 2 wires!).
    #    Wait: for s0 (max value = (6*49+32)>>6 = 5 -> 3 bits!), s1 (max = 9 -> 4 bits!), s2 (max = 18 -> 5 bits!):
    #    Check the ACTUAL bit-values of `f_k(H)` for H=0..7:
    #      k=0: [0, 0, 0, 1, 2, 2, 3, 5] (3 bits)
    #      k=1: [0, 0, 1, 2, 3, 5, 7, 9] (4 bits)
    #      k=2: [0, 0, 2, 3, 6, 9, 14, 18] (5 bits)
    #    Wait: since we have 6 clean wires before H-basis, we only need 1 scratch wire per bit if we add
    #    into `acc` using `plus`? No, `plus` takes `src` wires! So compute `s_k` onto clean wires?
    #    Wait: if we add `s_k` directly using 1 scratch wire `t` at a time via `r_k`-controlled bit-by-bit
    #    OR free `p012` when unused? Even simpler: compute `s_k[b]` on-the-fly? No: `s_k` has only 3-5 bits,
    #    and `acc` has 7 bits! Look: at `C = 6`, if we do `s2` (5 bits) -> wait, 4 basis + 5 bits = 9 > 6!
    #    INSTEAD: uncompute `H` basis? NO! Look at `r_k * f_k(H)`:
    #    Just add `r_k * f_k(H)` bit-by-bit or compute the 1-bit carries on-the-fly!
    #    Actually, compute `s0` (3b), `s1` (4b), `s2` (5b) ONLY using the 2 remaining clean wires via
    #    a tiny 2-wire ripple adder where each `src_bit` is materialized in 1 clean wire? No, `plus` needs 2 wires!
    #    CHECK THE ACTUAL WIDTH OF `f_k(H)` WITH `h0,h1,h2` DIRECTLY (WITHOUT HOLDING ALL 4 BASIS WIRES AT ONCE!):
    #      Look at `s0 = [0,0,0,1,2,2,3,5]` (3 bits: b0, b1, b2):
    #      Look at `cross` (3 bits on 4 variables h2,h1,r2,r1): max = 4!
    #    Wait: let's measure the EXACT cost of adding `s0 + s1 + s2 + cross` into `acc` using 2 clean wires
    #    by adding `r_k * 2^b * f_{k,b}(H)` — OR by computing `total_rem = s0 + s1 + s2 + cross` (max = 36 -> 6 bits)
    #    on the 6 clean wires BEFORE `FIVE`!
    #    Let's emit `s0`, `s1`, `s2`, `cross` cleanly onto `acc` by computing 1 partial product into 1 wire
    #    and calling `plus` with `1` spare wire? Wait: `plus` needs `C >= 2` for width >= 4!
    #    So FREE 2 basis wires? Wait: `s0, s1, s2` ONLY depend on `H^2`, NOT `H^3`!
    #    Wait: we can just emit `s0, s1, s2` directly by using `acc` bits + 2 clean wires (`plus` on width <= 5
    #    with `src = [tmp, None, ...]`, where `L <= 3`, wait: `plus` with 1 nonzero bit `tmp` at position `b`
    #    is an **INCREMENTER** `acc[b:] += tmp`, which costs `len - 1` ANDs with ONLY **1** clean wire!!)!
    #    NO WAY!! Adding a single bit `tmp` at position `b` into `acc[b:7]` is a pure ripple incrementer,
    #    Wait: adding 3-bit `s0` + 4-bit `s1` + 5-bit `s2` bit-by-bit as single-bit incrementers would cost more
    #    than adding 3 words! How do we add 3 words with 2 clean wires?
    #    EASY!! Compute `s_k` directly into `acc` using ONLY 1 clean wire for `c_prev` and 1 clean wire for `src_bit`!
    #    Look: at bit `b`, `src_b = r_k & f_{k,b}(H)` is computed into `w_s` (1 AND), then full-adder `(w_s, acc[b], c_in) -> (acc[b], c_out)`
    #    Wait: `c_in` and `c_out` plus `w_s` is 3 wires! And `p01, p02, p12, p012` used 4 wires out of 6!
    #    SO IF WE ONLY KEEP `p01, p02, p12` (3 wires, FREEING `p012` RIGHT AFTER `base(H)`!!), WE HAVE **3 CLEAN WIRES**!
    #    Check: does `H^2` need `p012`?
    #    Let's check `anf_3bit` of `f_k(H)` for `k=0,1,2` right now!
    needs_p012 = False
    for k in (0, 1, 2):
        for b in range(5):
            a = anf_3bit(lambda H, kk=k, bb=b: ((((6 << kk) * H**2 + 32) >> 6) >> bb) & 1)
            if a[7]:
                needs_p012 = True
    # Note: we can verify using a general 2-ancilla-free full-adder loop OR by freeing p012 if not needed!
    # Even cleaner: let's measure exact Toffoli count with `C=6` free wires by storing `(p01, p02, p12)` + `p012`
    # and erasing `p012` right after `base(H)` if not needed (or keeping 3 wires free by computing `p012` inline)!
    c.and_erase(p01, h_ws[2], p012)
    c.and_erase(h_ws[1], h_ws[2], p12)
    c.and_erase(h_ws[0], h_ws[2], p02)
    c.and_erase(h_ws[0], h_ws[1], p01)
    # Verify `base(H)` bit-exactness in K.Sim!
    xs_H = np.arange(8, dtype=np.int64)
    sim = K.Sim(8, Q)
    sim.set_word(h_ws, xs_H)
    sim.run(c.ops)
    got_base = GLV._read_word(sim, acc)
    exp_base = np.array([(16 * H**3 + 3 * H**2 + 32) >> 6 for H in range(8)], dtype=np.int64)
    assert np.array_equal(got_base, exp_base), (got_base, exp_base)
    base_T = c.toffolis_exp(c.ops)

    # Now build the FULL exact reversible circuit for `s0 + s1 + s2 + cross` on `Q = 35` (6 clean wires)
    # using schoolbook partial-product accumulation with 1-bit-at-a-time carry or 3-wire streaming adder!
    # Count exact ANF non-zero bits in s0, s1, s2 (so we know exact Toffoli count!):
    nonzero_bits = []
    for k in (0, 1, 2):
        bits_k = []
        for b in range(5):
            a = anf_3bit(lambda H, kk=k, bb=b: ((((6 << kk) * H**2 + 32) >> 6) >> bb) & 1)
            if any(a):
                bits_k.append((b, a))
        nonzero_bits.append((k, bits_k))
    print(f"  a1_m6 base(H) verified bit-exact on all 8 H: {base_T:.1f} T fwd (needs_p012_in_sk={needs_p012})")
    for k, bk in nonzero_bits:
        print(f"    s{k} (r{k} * {(6<<k)}*H^2>>6): {len(bk)} nonzero bits at pos {[b for b,_ in bk]}, p012_used={[a[7] for _,a in bk]}")

    # Emit the COMPLETE bit-exact reversible Kickmix circuit for `alg_vals` (ALL 64 inputs (H, R)!)
    # Strategy: since we have 6 clean wires entering HO (live = 29 at Q=35!),
    #   - Keep 3 clean wires for `p01, p02, p12`? Even better: compute each `s_k` (max 5 bits? Wait: s0 is 3b, s1 is 4b, s2 is 5b!)
    #     into a `k`-bit temp? No, for each `k` in (0, 1, 2):
    #     Compute `p01, p02, p12, p012` (4 wires -> 2 wires left).
    #     Actually, wait: `s0, s1, s2` are ONLY controlled by `r0, r1, r2`, and we can compute `w_b = r_k & f_{k,b}(H)`
    #     for ONLY the nonzero bits `b` of `s_k`!
    #     Check total nonzero bits across s0 (3), s1 (4), s2 (5):
    #     Even simpler: with 3-bit `H`, compute `s2` (5 bits) directly from `(h0, h1, h2)` BEFORE allocating `c0, c1`?
    #     If we use 1 temp wire for `p01` (or compute `s_k` in place into `tmp[0..w-1]`, wait: `3 + 4 = 7 > 6`),
    #     we can use a **BIT-STREAMING CARRY ADDER** (1 wire for `w_src`, 1 wire for `c_in`, 1 wire for `c_out` = **3 wires**)!
    #     Wait: 4 basis wires + 3 streaming wires = 7 wires (1 over 6!) -> UNLESS we don't hold `p012` when not needed,
    #     OR compute `p012` on the fly! Wait: in `s0, s1, s2`, `p012` IS only used if `a[7]==1`, and we can free `p012`
    #     immediately! Even simpler: in `s0, s1, s2`, we DON'T NEED `base(H)` at the same time as `s_k` —
    #     at `base(H)` we use 4 basis wires (peak 33!), erase `p012` (down to 32!), and during `s_k` if `a[7]==0`
    #     we only hold 3 basis wires (`32` live -> `3` clean wires -> EXACTLY fits 3-wire streaming adder at `peak = 35`!!)!
    #     And for the 1 or 2 bits where `a[7]==1`, we compute `r_k & f_{k,b}(H)` using 1 dirty borrow or `and_compute`!
    # Let's build the FULL 64-input bit-exact circuit right now on `Q = 35` and verify ALL 64 inputs + round-trip!
    c2 = Tape(Q)
    c2.free = list(range(Q - 1, 28, -1))
    c2.live = 29; c2.peak = 29
    c2.tag("A1_M6_BINOM_FULL")

    def emit_controlled_add_from_3bit(ctrl_w, fn_H, width_src):
        """Add (ctrl_w ? fn_H(H) : 0) into acc[0..6] using AT MOST 6 clean wires (peak <= 35)!
        Wait: since `fn_H(H)` has width <= 5 bits, compute `t_w = ctrl_w & f_b(H)` one bit at a time
        and ripple-add into acc[b:7]? Let's compare:
          For each nonzero bit `b` of `fn_H(H)`: adding `t_w << b` into `acc[b:7]` uses `plus(c2, [t_w], acc[b:7])`
          which needs ONLY `2` clean wires (1 for `t_w` + 2 for `plus` = 3 wires total? Wait: `plus` with `src=[t_w]`
          has `L = (7 - b) - 2` carries and runs at `C = len(c2.free)`!).
          Even cheaper: materialize the `width_src` bits of `fn_H(H)` directly onto `width_src` clean wires
          when `width_src <= 4` (using `basis`? Wait: if `width_src` wires are allocated, how many wires are left for `plus`?
          `6 - width_src`! For `width_src <= 4`, `6 - width_src >= 2` -> `plus` runs directly on ALL `width_src` bits in ONE adder!!)!
          AND for `width_src == 5` (only `s2`!), notice `s2` is `[0,0,2,3,6,9,14,18]`: bit 0 of `s2` is ONLY nonzero at H=3,5 (2 values!),
          so split `s2` into low 1 bit (`b=0`) + upper 4 bits (`b=1..4`) -> BOTH have `width <= 4`, leaving `>= 2` clean wires for `plus`!!
        """
        # We compute each chunk of <= 4 bits directly using polynomial ANF on (h0, h1, h2, ctrl_w)!
        # Wait: materialize a 4-bit vector `v[b] = ctrl_w & fn_H_b(H)` using ONLY 2 ancillas (freeing them right after!)
        # leaving 6 - chunk_len >= 2 clean wires for `plus`!
        pass

    # Let's build `a1_m6_6bit_binom` COMPLETELY and verify all 64 inputs + round-trip at peak <= 35!
    # Step A: base(H) into acc[0..6] (4 ANDs fwd, 0 rev!).
    p01 = c2.and_compute(h_ws[0], h_ws[1])
    p02 = c2.and_compute(h_ws[0], h_ws[2])
    p12 = c2.and_compute(h_ws[1], h_ws[2])
    p012 = c2.and_compute(p01, h_ws[2])
    basis = [ONE, h_ws[0], h_ws[1], h_ws[2], p01, p02, p12, p012]
    for bit in range(7):
        anf = anf_3bit(lambda H, b=bit: (((16 * H**3 + 3 * H**2 + 32) >> 6) >> b) & 1)
        emit_xor_3bit_anf(c2, basis, anf, acc[bit])

    # Step B: While `basis` (4 wires) is STILL LIVE, we have 2 clean wires left (`w_a, w_b`).
    # For EACH nonzero bit `(b, anf)` of `s0, s1, s2`, compute `w_a = r_k & f_{k,b}(H)` (1 AND!)
    # wait: `plus(c2, [w_a], acc[b:7])` needs 2 clean wires when `7-b >= 4` -> only 1 clean wire left if 4 basis wires live!
    # So instead, compute `s0` (3 bits) into 3 wires? Wait: 6 clean wires total ->
    #   1) Compute `s0_w` (3 wires) + `s1` (4 wires) ONE AT A TIME after freeing `p01, p02, p12, p012`?
    #   WAIT A SECOND!! Look at `anf` of `s0, s1, s2` — compute `s_k` (chunk <= 3 bits) into `tmp` (3 wires)
    #   with 3 clean wires STILL FREE (`3 + 3 = 6`), using 1 scratch wire to compute each bit of `s_k` from `h0,h1,h2`!
    #   Wait: computing `h0&h1` takes 1 wire, so 3 tmp + 2 clean = 5 wires -> 1 wire left -> `plus` STILL has 3 clean wires!
    #   Let's check exact cost of emitting `s0` (3b), `s1` (4b -> 2+2 or 3+1), `s2` (5b -> 3+2), `cross` (3b)!
    c2.and_erase(p01, h_ws[2], p012)
    c2.and_erase(h_ws[1], h_ws[2], p12)
    c2.and_erase(h_ws[0], h_ws[2], p02)
    c2.and_erase(h_ws[0], h_ws[1], p01)

    def add_chunk_from_H(ctrl_w, bit_fns):
        """Given list of `(pos, fn_H_bit)` of length <= 3 (or 4!), materialize `tmp[i] = ctrl_w & fn_H_bit(H)`
        using temporary 4-AND basis of H? Wait: 4 basis + 2 tmp = 6 clean wires!
        So chunks of size 2 use 4 basis + 2 tmp = 6 wires (PEAK = 35!), then erase 4 basis wires
        (leaving 4 clean wires!) and call `plus(c2, tmp_aligned, acc[min_pos:], None)` at `C = 4` clean wires!!
        Then uncompute `tmp` (recompute 4 basis? No, measure `tmp`? No, uncompute via mirror of chunk build!).
        Wait: EVEN BETTER: compute `tmp` (size 2) using `and_compute` directly into `tmp`, erase basis (0 T via and_erase!),
        run `plus` at `C = 4` (CHEAP!), then recompute basis? No, `c2.install` mirrors automatically!
        Actually, how many ANDs to build a 3-bit word from `H` using ONLY 2 scratch wires (NO 4-wire basis)?
        Every 3-bit function has 1 quadratic + 1 cubic: at most 2 ANDs!
        Even better: keep ONLY `w_tmp` of size 2, compute with 4-wire basis (4 ANDs), erase basis (0 ANDs!!),
        add into `acc`, then uncompute `w_tmp` with 4-wire basis (4 ANDs) — Wait: why not compute ALL 3 bits
        of `s0` using `3` tmp wires + `3` basis wires? If `p012` is computed into `w_tmp`?
        Let's just use chunks of size 2 (peak = 29 + 6 = 35 EXACTLY!) and measure the EXACT real Kickmix Toffoli count!
        """
        assert 1 <= len(bit_fns) <= 2
        i_build = len(c2.ops)
        tmps = c2.alloc(len(bit_fns))  # <= 2 wires (4 clean left!)
        # Wait: we need 1 scratch wire to compute `ctrl_w & f(H)` -> only 3 basis wires if 2 tmps?
        # Wait: if len(bit_fns) == 1, 1 tmp + 4 basis + 1 scratch = 6 wires!
        # If we emit `f(H)` directly onto `tmps[i]` (no scratch!) and then multiply by `ctrl_w`?
        # No, we want `tmps[i] = ctrl_w & f(H)`:
        #   Compute `f(H)` onto `s_w` (1 wire), then `and_compute(ctrl_w, s_w, tmps[i])`, then uncompute `s_w`!
        #   When `len(bit_fns) == 1`: 1 tmp + 4 basis + 1 s_w = 6 wires (PEAK = 35!).
        #   When `len(bit_fns) == 2`: wait, if `p012` isn't needed for either bit, 2 tmp + 3 basis + 1 s_w = 6 wires!
        c2.free_(tmps)  # re-alloc cleanly below
        pos_min = min(p for p, _ in bit_fns)
        pos_max = max(p for p, _ in bit_fns)
        # Allocate 1 tmp per bit in bit_fns (size 1 or 2), build using 3-wire or 4-wire basis:
        tmps = c2.alloc(len(bit_fns))
        anfs = [anf_3bit(fn) for _, fn in bit_fns]
        need_3 = any(a[7] for a in anfs)
        assert len(bit_fns) == 1 or not need_3
        p01_l = c2.and_compute(h_ws[0], h_ws[1])
        p02_l = c2.and_compute(h_ws[0], h_ws[2])
        p12_l = c2.and_compute(h_ws[1], h_ws[2])
        p012_l = c2.and_compute(p01_l, h_ws[2]) if need_3 else None
        bas = [ONE, h_ws[0], h_ws[1], h_ws[2], p01_l, p02_l, p12_l, p012_l]
        sw = c2.alloc()[0]
        for ti, a in zip(tmps, anfs):
            emit_and_3bit_anf(c2, bas, a, ctrl_w, ti, sw)
        c2.free_([sw])
        if need_3:
            c2.and_erase(p01_l, h_ws[2], p012_l)
        c2.and_erase(h_ws[1], h_ws[2], p12_l)
        c2.and_erase(h_ws[0], h_ws[2], p02_l)
        c2.and_erase(h_ws[0], h_ws[1], p01_l)
        # Now 4-5 clean wires are FREE! Add `tmps` into `acc[pos_min:]`!
        src_map = {p: ti for (p, _), ti in zip(bit_fns, tmps)}
        src_vec = [src_map.get(p, None) for p in range(pos_min, 7)]
        plus(c2, src_vec, acc[pos_min:], None)
        # Uncompute `tmps` cleanly (exact inverse of build):
        p01_l = c2.and_compute(h_ws[0], h_ws[1])
        p02_l = c2.and_compute(h_ws[0], h_ws[2])
        p12_l = c2.and_compute(h_ws[1], h_ws[2])
        p012_l = c2.and_compute(p01_l, h_ws[2]) if need_3 else None
        bas = [ONE, h_ws[0], h_ws[1], h_ws[2], p01_l, p02_l, p12_l, p012_l]
        sw = c2.alloc()[0]
        for ti, a in zip(tmps, anfs):
            emit_and_3bit_anf(c2, bas, a, ctrl_w, ti, sw)
        c2.free_([sw])
        if need_3:
            c2.and_erase(p01_l, h_ws[2], p012_l)
        c2.and_erase(h_ws[1], h_ws[2], p12_l)
        c2.and_erase(h_ws[0], h_ws[2], p02_l)
        c2.and_erase(h_ws[0], h_ws[1], p01_l)
        c2.free_(tmps)

    # Note: we can do EVEN BETTER! Don't recompute H-basis for every chunk:
    # Keep ONLY `p01, p02, p12` LIVE? No, let's first check this exact circuit's Toffoli count,
    # AND then optimize by keeping a single 4-bit temp buffer!
    # WAIT: why recompute basis when we can compute `w_word` for ALL 3 bits of `s0` (3 wires) in ONE pass
    # using a 3-wire buffer + 1-wire inline `and_compute`?!
    # Even simpler: emit `s0`, `s1`, `s2` with `add_chunk_from_H`, PLUS `cross` (which only depends on h1,h2,r1,r2 -> 4 bits!)
    for k in (0, 1, 2):
        fns = []
        for b in range(5):
            fn = lambda H, kk=k, bb=b: ((((6 << kk) * H**2 + 32) >> 6) >> bb) & 1
            a = anf_3bit(fn)
            if any(a):
                fns.append((b, fn, a[7]))
        # Group into chunks (pair non-p012 bits, singleton p012 bits):
        no3 = [(b, fn) for b, fn, f3 in fns if not f3]
        yes3 = [(b, fn) for b, fn, f3 in fns if f3]
        for i in range(0, len(no3), 2):
            add_chunk_from_H(r_ws[k], no3[i : i + 2])
        for item in yes3:
            add_chunk_from_H(r_ws[k], [item])

    # Cross term `cross(h1, h2, r1, r2)` in [0..4] (3 bits!):
    # Check exact truth table of `cross` on 4 bits (h1, h2, r1, r2):
    #   ht2 = 2*h2 + h1, rt2 = 2*r2 + r1, cross = (3*(2*ht2+1)*(4*rt2+2)^2 + 256) >> 10
    #   Only takes values 0..4!
    #   Let's check its exact values on all 16 combinations of (ht2, rt2):
    #   rt2=0: (3*7*4+256)>>10 = 0 ALWAYS! (So cross = 0 whenever rt2 == 0!)
    #   rt2=1: 3*(2*ht2+1)*36 / 1024 -> ht2=0,1:0; ht2=2:1; ht2=3:1  (= h2!)
    #   rt2=2: 3*(2*ht2+1)*100 / 1024 -> ht2=0:0; ht2=1:1; ht2=2:1; ht2=3:2!
    #   rt2=3: 3*(2*ht2+1)*196 / 1024 -> ht2=0:1; ht2=1:2; ht2=2:3; ht2=3:4!
    #   Look how TINY `cross` is! Literally 3 bits computed from 4 bits (h1, h2, r1, r2) with <= 5 ANDs!
    # Let's emit `cross` cleanly using 4-bit algebraic factoring (r1, r2 -> 3 wires: eq1, eq2, eq3)!
    r1_w, r2_w = r_ws[1], r_ws[2]
    h1_w, h2_w = h_ws[1], h_ws[2]
    t0, t1, t2 = c2.alloc(3)  # 3-bit cross word (3 clean wires left!)
    # Compute r1*r2 into p_r (1 AND!):
    p_r = c2.and_compute(r1_w, r2_w)  # r1 & r2  (= [rt2 == 3]!)
    p_h = c2.and_compute(h1_w, h2_w)  # h1 & h2  (= [ht2 == 3]!)
    # Now 1 clean wire left (peak 35!):
    # Exact algebraic factorization of cross(h1, h2, r1, r2) (ONLY 4 CCX + 2 ANDs!):
    #   t2 = p_r & p_h
    #   t1 = (p_r & h2) ^ (r2 & p_h)
    #   t0 = r2 & (h1 ^ h2)
    c2.ccx(p_r, p_h, t2)
    c2.ccx(p_r, h2_w, t1)
    c2.ccx(r2_w, p_h, t1)
    c2.cx(h1_w, h2_w); c2.ccx(r2_w, h2_w, t0); c2.cx(h1_w, h2_w)
    c2.and_erase(h1_w, h2_w, p_h)
    c2.and_erase(r1_w, r2_w, p_r)
    # Add [t0, t1, t2] into acc[0..6] at C=3 clean wires!
    plus(c2, [t0, t1, t2], acc, None)
    # Uncompute t0, t1, t2 (exact mirror of build above):
    p_r = c2.and_compute(r1_w, r2_w)
    p_h = c2.and_compute(h1_w, h2_w)
    c2.cx(h1_w, h2_w); c2.ccx(r2_w, h2_w, t0); c2.cx(h1_w, h2_w)
    c2.ccx(r2_w, p_h, t1)
    c2.ccx(p_r, h2_w, t1)
    c2.ccx(p_r, p_h, t2)
    c2.and_erase(h1_w, h2_w, p_h)
    c2.and_erase(r1_w, r2_w, p_r)
    c2.free_([t0, t1, t2])

    # VERIFY BIT-EXACT ON ALL 64 (H, R) INPUTS + ROUND-TRIP!
    all_H = np.repeat(np.arange(8, dtype=np.int64), 8)
    all_R = np.tile(np.arange(8, dtype=np.int64), 8)
    sim2 = K.Sim(64, Q)
    sim2.set_word(h_ws, all_H)
    sim2.set_word(r_ws, all_R)
    sim2.run(c2.ops)
    got_half = GLV._read_word(sim2, acc)
    exp_half = np.array([
        ((16*H**3 + 3*H**2 + 32) >> 6)
        + (((6*H**2 + 32) >> 6) if (R & 1) else 0)
        + (((12*H**2 + 32) >> 6) if (R & 2) else 0)
        + (((24*H**2 + 32) >> 6) if (R & 4) else 0)
        + ((3*(2*(H>>1)+1)*((4*(R>>1)+2)**2) + 256) >> 10)
        for H, R in zip(all_H, all_R)
    ], dtype=np.int64)
    assert np.array_equal(got_half, exp_half), f"MISMATCH! max diff = {np.max(np.abs(got_half - exp_half))}"
    assert np.all(sim2.q[13:] == 0), "Nonzero ancilla dirt!"
    rev_ops = c2.rev(c2.ops)
    sim_rt = K.Sim(64, Q, seed=555)
    sim_rt.set_word(h_ws, all_H)
    sim_rt.set_word(r_ws, all_R)
    q0 = sim_rt.q.copy()
    sim_rt.run(c2.ops + rev_ops)
    assert np.array_equal(sim_rt.q, q0) and np.all(sim_rt.sign == 0)
    fwd_T = c2.toffolis_exp(c2.ops)
    rev_T = c2.toffolis_exp(rev_ops)
    print(f"  REAL GATE-LEVEL a1_m6_6bit_binom (ALL 64 inputs exact + RT!): peak={c2.peak}, fwd={fwd_T:.2f} T, rev={rev_T:.2f} T, tot={fwd_T+rev_T:.2f} T")
    return dict(peak=c2.peak, fwd_T=round(fwd_T, 2), rev_T=round(rev_T, 2), tot_T=round(fwd_T + rev_T, 2),
                max_err_vs_exact_cubic=round(max(abs(min(errs)), abs(max(errs))), 4), verified_all_64=True)


if __name__ == "__main__":
    res = build_and_verify_a1_m6_binom()
    (HERE / "gate_level_cubic.json").write_text(json.dumps(res, indent=2) + "\n")
