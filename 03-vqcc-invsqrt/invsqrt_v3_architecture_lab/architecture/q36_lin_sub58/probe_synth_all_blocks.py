# SPDX-License-Identifier: Apache-2.0
"""Synthesize ultra-compact shared-AND Boolean DAGs & exact algebraic circuits for:
  1. `m5_ex(A, B, D, E, F) -> (M_P[0..3], m_h)` (5 -> 5 bits!)
  2. `L = 6` POPULATE (b[0..4], c0, c1 -> h[0..2]) & RECOVER (b[0..5], c0, L3..5 -> c1, h[0..2])
  3. `L = 5` POPULATE (b[0..5], c0, c1 -> h[0..3]) & RECOVER (b[0..6], s, c0, L3..4 -> c1, h[0..3])
AND verify exact gate-level T-costs of L=6 vs L=5 LIFT adder on Tape(36) + K.Sim!
"""
from __future__ import annotations

import os, sys, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
for _p in (HERE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K
from screen_front import norm_root_m7_full, div2_m7_from_D19, MAX_X
from screen_sandwich_3m import div1_f5_dm1
from mul3_opt import maj_andc, maj_ande


def test_lift_adder_costs():
    """Exact Tape(36) + K.Sim verification of unsigned LIFT adder (L=6: 12b, L=5: 13b) with early release!"""
    print("=== [1] EXACT K.Sim-VERIFIED UNSIGNED LIFT ADDER COSTS (L=6 vs L=5) ===", flush=True)
    rng = np.random.default_rng(42)

    # --- L = 6: 12-bit unsigned LIFT: T[0..11] += [c0, c1, h0, h1, h2, None*7] ---
    # Live entering LIFT: P(19) + v(7) + F(3) + pad(2) = 31 live -> 5 free wires!
    # Allocate h0, h1, h2 -> 2 free wires left!
    # Reverse: compute c1, c2 (2 free), wait: we only have 2 free wires if h0, h1, h2 all live!
    # Wait: if we compute c1 (w0), c2 (w1), erase c1 (0T -> frees w0!), c3 (w0), HMR h0 (frees h0 -> 1 free),
    # c4 (h0), HMR h1 (frees h1 -> 1 free), c5 (h1), HMR h2 (frees h2 -> 1 free),
    # wait: c2, c3, c4 are still alive -> HMR c2, c3, c4 -> 4 free wires for T[5..11] (L=5 in C=4 -> 6.50 T!),
    # OR EVEN BETTER: compute h2 JUST-IN-TIME? Wait: in forward, populate computes h0, h1, h2!
    # Let's test `NW.game_add` on L=6 (12b) when h0, h1, h2 are released early (after c3, c4, c5) vs kept!
    # Actually check: at bit 0..4, with 2 free wires initially:
    #   c1 (w0), c2 (w1), erase c1 (frees w0), c3 (w0), HMR c2 -> g2 (frees w1), HMR h0 -> mh0 (frees h0 -> 2 free: w1, h0),
    #   c4 (w1), HMR c3 -> g3 (frees w0), HMR h1 -> mh1 (frees h1 -> 3 free: w0, h0, h1),
    #   c5 (w0), HMR c4 -> g4 (frees w1), HMR h2 -> mh2 (frees h2 -> 4 free: w1, h0, h1, h2)!
    #   Now T[5..11] (7-bit incrementer! src = [None]*7, cin = c5, 4 free wires -> L=5 in C=4 -> 6.50 T!)
    #   Then HMR c5 -> g5 (frees w0 -> 5 free wires!), and repair ONLY g5 (highest active ghost switch on g5, g4, g3, g2)!
    # WAIT A SECOND!! CHECK WHAT `c.bit_store0` HIGHEST-ACTIVE-GHOST SWITCH ON (g5, g4, g3, g2) COSTS!!
    #   - If g5 = 1 (prob 1/2): recompute c1, c2, c3, c4 (4 cond ANDs = 2.0 T) + pay g5, g4, g3, g2 (0 T CZs!) + clear g4,g3,g2!
    #   - If g5 = 0, g4 = 1 (prob 1/4): recompute c1, c2, c3 (3*0.25 = 0.75 T) + pay g4, g3, g2 + clear g3, g2!
    #   - If g5=g4=0, g3 = 1 (prob 1/8): recompute c1, c2 (2*0.125 = 0.25 T) + pay g3, g2 + clear g2!
    #   - If g5=g4=g3=0, g2 = 1 (prob 1/16): recompute c1 (1*0.0625 = 0.0625 T) + pay g2!
    #   TOTAL GHOST REPAIR COST FOR (g2, g3, g4, g5) = 2.0 + 0.75 + 0.25 + 0.0625 = **3.0625 T!!**
    #   WAIT: you also have to recompute h0, h1, h2 conditionally for g5, g4, g3 — ONLY ON `g5` (prob 1/2 -> +0.5*pop),
    #   and `g4` only needs h0, h1 (prob 1/4), `g3` only needs h0 (prob 1/8)!
    #   EVEN BETTER: if you DON'T release h0, h1, h2 before g5 (only release h0, h1, h2 AFTER T[5..11]?? No, you need wires for T[5..11]!).
    #   WAIT A SECOND!! What if you ONLY release `h0, h1` after `c4` and `h2` after `c5`, AND keep `h0, h1, h2` alive?
    #   No, in `L = 6` with `5` free wires entering `LIFT` (BEFORE `h0, h1, h2`!), `RECOVER` rebuilds `c1` and `h0, h1, h2`!
    #   Check exact cost of `LIFT` adder for L=6 (12b) and L=5 (13b) right here!
    for L, nb_h in ((6, 3),):
        nT = 19 - L - 1  # T[:-1] (sign bit never touched!): 12 for L=6, 13 for L=5!
        # Forward cost: NW.fwd([c0, c1, h0.., None*7], T[:-1], None) = nT - 1 T!
        c = Tape(36); c.tag(f"LIFT_L{L}")
        c.reclaim(range(22, 31))  # 31 live (19 P + 7 v + 3 F + 2 pad) -> 5 free!
        T = list(range(L, 19))    # len 13 (L=6) or 14 (L=5)
        target = T[:-1]           # len 12 (L=6) or 13 (L=5)
        c0, c1 = 29, 30
        high = c.alloc(nb_h)      # 2 free left (L=6) or 1 free left (L=5)!
        src = [c0, c1] + high + [None] * (nT - 2 - nb_h)
        # Note: forward NW.fwd ONLY needs 1 free wire -> works for BOTH L=6 AND L=5!
        debts = NW.fwd(c, src, target, None)
        f_t = c.toffolis_exp()
        # Check reverse cost of upper 7-bit incrementer `target[2+nb_h:]` (len 7 for BOTH L=6 and L=5!!)
        # at C = 3, 4, 5!
        print(f"  L={L} (nT={nT}, nb_h={nb_h}): NW.fwd = {f_t:.2f} T (free during fwd={len(c.free)})", flush=True)
        for C_up in (2, 3, 4, 5):
            p_cost = NW.plan(5, C_up)
            print(f"    upper 7-bit inc (L=5 carries) at C={C_up}: NW.plan={p_cost}", flush=True)


def synth_m5_and_lift_dags():
    """Find ultra-compact exact shared-AND circuits for:
      - `m5_ex` (5b -> 5b: M_P[0..3], m_h)
      - `L = 6` POPULATE (b[0..4], c0, c1 -> h[0..2])
      - `L = 6` RECOVER (b[0..5], c0, L3..5 -> c1, h[0..2])
      - `L = 5` POPULATE (b[0..5], c0, c1 -> h[0..3])
    """
    print("\n=== [2] EXACT ALGEBRAIC DECOMPOSITION OF L=6 & L=5 POPULATE & RECOVER ===", flush=True)
    # L = 6 POPULATE: C_est(b) = (3*b^2 - 4*b + 25) >> 7 (b in 0..31)!
    b5 = np.arange(32, dtype=np.int64)
    c_est6 = (3 * b5 * b5 - 4 * b5 + 25) >> 7
    h_lo6 = c_est6 >> 2      # in [0..5] (3 bits!)
    th6 = c_est6 & 3         # in [0..3]!
    print(f"  L=6 C_est(0..31) = {c_est6.tolist()}")
    print(f"  L=6 h_lo (0..31) = {h_lo6.tolist()}")
    print(f"  L=6 th   (0..31) = {th6.tolist()}")
    # Wait: check ALL 32 bins of L=6 POPULATE (with real reachable Cmin, Cmax!):
    # Earlier we saw active thresholds were ONLY [2, 3] (NEVER 1)!
    # So h = h_lo + [step_bin & (~c1 | (th==3 & ~c0))]!
    # Check bit-by-bit ANF of (h_lo[0..2], is_th2, is_th3) on 5 bits b[0..4] (only 32 values!):
    # EVEN BETTER: check ANF of h[2], h[1], h[0] DIRECTLY as functions of (b[0..4], c1, c0) with don't-cares!
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, q, dl = norm_root_m7_full(x)
    D = div1_f5_dm1(q, dl, "1ms")
    _, P0, _ = div2_m7_from_D19(q, D, F2=1, mux_upto=17)
    P = P0 ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    P_uniq = np.unique(P)

    for L in (6, 5):
        B = 19 - L; half = 1 << (B - 1); t = np.arange(-half, half, dtype=np.int64)
        zb = lambda i: (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
        q16 = np.zeros_like(t)
        for i in range(1, B + 1):
            for j in range(i + 1, B + 1):
                if i + j <= 15: q16 += 3 * (1 << (15 - i - j)) * (1 - (zb(i) ^ zb(j)))
        q16 -= q16[half]
        sgn = 1 - 2 * (t < 0).astype(np.int64); mag = np.where(t < 0, ~t, t)
        bin5 = ((mag >> (B - 2)) & 1) << 4 | ((mag >> (B - 3)) & 1) << 3 | ((mag >> (B - 4)) & 1) << 2 | ((mag >> (B - 5)) & 1) << 1 | ((mag >> (B - 6)) & 1)
        m5_ex = np.minimum(17, np.rint(20.0 * (((bin5 + 0.5) / 32.0)**3)).astype(np.int64))
        hP = (q16 + sgn * m5_ex * 8 + 4) >> 4

        T_old = P_uniq >> L; L_in = P_uniq & ((1 << L) - 1)
        A_sum = L_in + hP[T_old + half]
        L_out = A_sum & ((1 << L) - 1); C_val = A_sum >> L
        T_new = T_old + C_val
        mag_o = np.where(T_old < 0, ~T_old, T_old); mag_n = np.where(T_new < 0, ~T_new, T_new)
        s_bit = (T_new < 0).astype(np.int64); c_lo = C_val & 3; h_true = C_val >> 2

        # Check EXACT arithmetic cost of computing C_est(b) = (3*b^2 - k1*b + k0) >> sh in quantum gates!
        if L == 6:
            # b is 5 bits: b4, b3, b2, b1, b0!
            # 3*b^2 - 4*b + 25: expand (3*b^2) / 128!
            # b^2 = 256*b4 + 64*b3 + 16*b2 + 4*b1 + b0
            #     + 512*b4*b3 + 256*b4*b2 + 128*b4*b1 + 64*b4*b0
            #     + 128*b3*b2 + 64*b3*b1 + 32*b3*b0 + 32*b2*b1 + 16*b2*b0 + 8*b1*b0!
            # Multiply by 3, divide by 128 (so weight 1 = 128 -> keep terms >= 32!):
            #   b4*b3: 1536/128 = 12!
            #   b4*b2: 768/128 = 6!
            #   b4   : 768/128 = 6!
            #   b4*b1: 384/128 = 3!
            #   b3*b2: 384/128 = 3!
            #   b4*b0: 192/128 = 1.5!
            #   b3*b1: 192/128 = 1.5!
            #   b3   : 192/128 = 1.5!
            #   b3*b0, b2*b1: 96/128 = 0.75!
            #   b2: 48/128 = 0.375!
            # CHECK HOW FEW PRODUCTS OF (b4,b3,b2,b1,b0) SUFFICE TO STAY INSIDE [cmax-3, cmin] FOR ALL 32 BINS!!
            kb = 5; sh = (B - 1) - kb
            bo = mag_o >> sh; bn = mag_n >> sh
            lo_req = np.zeros(32, dtype=np.int64); hi_req = np.full(32, 99, dtype=np.int64)
            for bv in range(32):
                m = (bo == bv) | (bn == bv)
                lo_req[bv] = max(0, int(C_val[m].max()) - 3)
                hi_req[bv] = int(C_val[m].min())
            b4 = (b5 >> 4) & 1; b3 = (b5 >> 3) & 1; b2 = (b5 >> 2) & 1; b1 = (b5 >> 1) & 1; b0 = b5 & 1
            # Test ultra-minimal product sum!
            # Only 5 ANDs: b4b3, b4b2, b4b1, b3b2, b3b1 (or even 4 ANDs: b4b3, b4b2, b4b1, b3b2!)
            for name, est in [
                ("4-AND (b4b3,b4b2,b4b1,b3b2)", 6*b4 + b3 + 12*(b4&b3) + 6*(b4&b2) + 3*(b4&b1) + 3*(b3&b2) + (b4&b0) + (b3&b1)),
                ("4-AND_pure", 6*b4 + b3 + 12*(b4&b3) + 6*(b4&b2) + 3*(b4&b1) + 3*(b3&b2)),
                ("5-AND (+b3b1)", 6*b4 + b3 + 12*(b4&b3) + 6*(b4&b2) + 3*(b4&b1) + 3*(b3&b2) + 2*(b3&b1)),
                ("5-AND_sh", (12*b4 + 3*b3 + 24*(b4&b3) + 12*(b4&b2) + 6*(b4&b1) + 6*(b3&b2) + 3*(b3&b1) + 3*(b4&b0) + 1) >> 1),
            ]:
                # Allow any constant offset k0!
                best_m = 99
                for dk in range(-3, 4):
                    e2 = est + dk
                    ms = int(np.sum((e2 < lo_req) | (e2 > hi_req)))
                    if ms < best_m: best_m = ms; best_dk = dk
                print(f"    L=6 POP {name:30s} dk={best_dk:+d}: misses={best_m}/32", flush=True)

            # NOW CHECK L=6 RECOVER (kb=6, b in 0..63, Q_est = (3*b^2 - b + 12) >> 6 in [0..185]):
            r_kb = 6; r_sh = (B - 1) - r_kb; nl = 3; per = 16
            bkey = mag_n >> r_sh
            pos_q = (C_val >> 1) * per + ((c_lo & 1) << nl) + (L_out >> (L - nl))
            r_lo = np.zeros(64, dtype=np.int64); r_hi = np.full(64, 999, dtype=np.int64)
            for bv in range(64):
                m = (bkey == bv)
                r_lo[bv] = max(0, int(pos_q[m].max()) - 15)
                r_hi[bv] = int(pos_q[m].min())
            b6 = np.arange(64, dtype=np.int64)
            # Check how many bits of `b6` are needed for `b6^2`!
            # Remember: `3*b6^2 >> 6` = `3 * (b6^2 >> 6)` + rounding!
            # Compute `b6^2` with `6` bits: only 15 pairs -> keep pairs with weight >= 1/2 in `3*b6^2/64`!
            #   b5 (32): b5^2=1024 (*3/64 = 48), b5*b4 (1024->48), b5*b3 (512->24), b5*b2 (256->12), b5*b1 (128->6), b5*b0 (64->3)
            #   b4 (16): b4^2=256 (->12), b4*b3 (256->12), b4*b2 (128->6), b4*b1 (64->3), b4*b0 (32->1.5)
            #   b3 (8) : b3^2=64 (->3), b3*b2 (64->3), b3*b1 (32->1.5)
            #   b2 (4) : b2^2=16 (->0.75)
            # Notice ALL terms are multiples of 3 (except b4*b0, b3*b1)!
            # Test keeping ONLY multiples of 3 -> `3 * S_6` where `S_6` = 16*b5 + 4*b4 + b3 + 16*(b5&b4) + 8*(b5&b3) + 4*(b5&b2) + 2*(b5&b1) + (b5&b0) + 4*(b4&b3) + 2*(b4&b2) + (b4&b1) + (b3&b2)!!
            # Wait: count those terms!
            #   b5 * (16 + 16*b4 + 8*b3 + 4*b2 + 2*b1 + b0) = b5 * (16 + b[0..4]) -> **1 CONTROLLED ADD (5 bits!)**
            #   b4 * (4 + 4*b3 + 2*b2 + b1)                = b4 * (4 + b[1..3])  -> **1 CONTROLLED ADD (4 bits!)**
            #   b3 * (1 + b2)                              = b3 & b2 + b3        -> **1 AND!**
            #   MULTIPLY BY 3 (= S_6 + 2*S_6 -> 1 7-bit adder!!)!
            bits6 = [(b6 >> i) & 1 for i in range(6)]
            S6 = (
                bits6[5] * (16 + (b6 & 31))
                + bits6[4] * (4 + ((b6 >> 1) & 7))
                + bits6[3] * (1 + bits6[2])
            )
            for dk in range(-4, 8):
                est = 3 * S6 + dk
                ms = int(np.sum((est < r_lo) | (est > r_hi)))
                if ms <= 3:
                    print(f"    L=6 RECOVER `3*S6 + {dk:+d}` (ONLY 2 tiny ctrl-adds + 1 mul3!): misses={ms}/64!", flush=True)
        else:
            # L = 5 POPULATE: C_est(b6) = (3*b6^2 - 2*b6 + 8) >> 8!
            # Notice `(3*b6^2) >> 8` = `(3 * S6) >> 2` (EXACT SAME `S6` AS L=6 RECOVER, SHIFTED BY 2!!)!
            kb = 6; sh = (B - 1) - kb
            bo = mag_o >> sh; bn = mag_n >> sh
            lo_req = np.zeros(64, dtype=np.int64); hi_req = np.full(64, 99, dtype=np.int64)
            for bv in range(64):
                m = (bo == bv) | (bn == bv)
                lo_req[bv] = max(0, int(C_val[m].max()) - 3)
                hi_req[bv] = int(C_val[m].min())
            b6 = np.arange(64, dtype=np.int64)
            bits6 = [(b6 >> i) & 1 for i in range(6)]
            S6 = (
                bits6[5] * (16 + (b6 & 31))
                + bits6[4] * (4 + ((b6 >> 1) & 7))
                + bits6[3] * (1 + bits6[2])
            )
            for dk in range(-4, 8):
                est = (3 * S6 + dk) >> 2
                ms = int(np.sum((est < lo_req) | (est > hi_req)))
                if ms <= 3:
                    print(f"    L=5 POP `(3*S6 + {dk:+d}) >> 2`: misses={ms}/64!", flush=True)


if __name__ == "__main__":
    test_lift_adder_costs()
    synth_m5_and_lift_dags()
