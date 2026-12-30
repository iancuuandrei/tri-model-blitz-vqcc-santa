# SPDX-License-Identifier: Apache-2.0
"""Razor-focused 3.13M screen of TIGHT-TAIL DIRECT8_W7 (L = 6, w = 7 [L[0..5], c0])!

Exact identity for 1536 * t_norm^2 (B = 13, L = 6):
  base = 1536 - sum_{ij<=11} 3*(x_ij << (11-ij)) - S12   [EXACTLY 8 rows of DIRECT8_W7 = 88.00 T!]
  Exact remainder:
    rem = -0.5*S12 - 0.75*S13 - 0.375*S14 - 0.1875*S15 - 0.09375*S16 - ...
        = -S13 + (-4*S12 + 2*S13 - 3*S14 - 1.5*S15 - 0.75*S16) / 8
  Note:
    - All 6 pairs of p13 go into 6 of the 8 FREE cin slots of DIRECT8_W7 (0.00 T!!)!
    - That leaves 2 MORE FREE cin slots!
    - Put 2 pairs of p12 (or 2 tail bits!) into the remaining 2 FREE cin slots!
  Check ultra-cheap 4..8 AND tail approximations + 4..7 AND smooth/exact cubics!
  Test BOTH cU (U^(0,1,2)) AND cP (P^(0,1,2) -> C_entry=7 at FIVE+LIFT!)!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
PAIRCOST = ARCH / "paircost"
for _p in (PAIRCOST, SKIP / "vendor", SKIP, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
import phase1_deep as pd
import pairroute
from screen_l6_breakthrough import check_lift_l6


def pop_maj3(a, b, c):
    return ((a + b + c) >= 2).astype(np.int64)


def build_tight_d8_curves():
    L = 6; B = 13; half = 4096
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64)
    tabs = np.where(t < 0, ~t, t)
    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    p_mid = (t.astype(float) + 0.5) / float(1 << 19)
    q_ex = (2.0**26) * 0.375 * p_mid * p_mid
    c_ex = (2.0**26) * 0.3125 * p_mid * p_mid * p_mid

    base = np.full_like(t, 1536)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            ij = i + j; xij = z(i) ^ z(j)
            if ij <= 11: base -= 3 * (xij << (11 - ij))
            elif ij == 12: base -= xij

    p12 = [z(i) ^ z(12 - i) for i in range(1, 6)]   # 5 pairs
    p13 = [z(i) ^ z(13 - i) for i in range(1, 7)]   # 6 pairs
    p14 = [z(i) ^ z(14 - i) for i in range(1, 7)]   # 6 pairs
    p15 = [z(i) ^ z(15 - i) for i in range(2, 8)]   # 6 pairs
    p16 = [z(i) ^ z(16 - i) for i in range(3, 9)]   # 6 pairs
    S12 = sum(p12); S13 = sum(p13); S14 = sum(p14); S15 = sum(p15); S16 = sum(p16)

    # Exact target remainder: -(0.5*S12 + 0.75*S13 + 0.375*S14 + 0.1875*S15 + 0.09375*S16)
    # Wait: S13 is already subtracted via 6 FREE cin slots!
    # So we want to ADD:  +0.25*S13 - 0.5*S12 - 0.375*S14 - 0.1875*S15 - 0.09375*S16
    # Wait: look at (1 - p13[k]) in 6 cin slots -> subtracts S13 (+6 const).
    # What if we ALSO put 2 bits in the OTHER 2 FREE cin slots (0.00 T!)?!
    # Look at:
    #   tail_exact8 = round((-4*S12 + 2*S13 - 3*S14 - 1.5*S15) / 8)
    #               = -((4*S12 - 2*S13 + 3*S14 + (3*S15 >> 1) + 4) >> 3)
    # Look at ULTRA-CHEAP MAJ-BASED TAILS (EACH MAJ = 1 AND!!):
    #   Notice: for 3 bits (a,b,c), 0.5*(a+b+c) ≈ 1.0*MAJ(a,b,c) + 0.25 (max err ±0.5, mean 0!)
    #   For 6 bits (a0..a5):
    #     m14a = MAJ(p14[0..2]), m14b = MAJ(p14[3..5])  [2 ANDs!] -> m14a+m14b ≈ 0.5*S14 (actually 0.375*S14 is close to 0.75*(m14a+m14b)!)
    #   WAIT: Look at exact bit-counts using half/full adders (3:2 compressors):
    #     - (p12[0..2]) -> (s12a, c12a) [1 AND], (p12[3], p12[4], s12a) -> (s12b, c12b) [1 AND]:
    #       EXACT S12 = 2*(c12a + c12b) + s12b  (ONLY 2 ANDs!!)!
    #       So -0.5*S12 = -(c12a + c12b) - 0.5*s12b!!
    #       WAIT A SECOND!! PUT (1 - c12a) AND (1 - c12b) INTO THE LAST 2 FREE CIN SLOTS OF DIRECT8_W7!!
    #       OH!! MY!! GOD!! READ THAT AGAIN!!
    #       - 6 FREE cin slots: (1 - p13[0..5]) -> exact -S13 (0 ANDs!!)
    #       - 2 FREE cin slots: (1 - c12a), (1 - c12b) -> exact -(S12 >> 1) (ONLY 2 ANDs!!)
    #       - REMAINING FRACTIONAL TAIL TO ADD IS NOW TINY:
    #           rem_tiny = -0.5*s12b + 0.25*S13 - 0.375*S14 - 0.1875*S15 - 0.09375*S16 !!
    #           RANGE OF rem_tiny:
    #             min = -0.5 + 0 - 2.25 - 1.125 - 0.5625 = -4.44
    #             max =  0   + 1.5 - 0  - 0     - 0      = +1.50
    #           Notice: if we shift by +2 (constant 0 T!): rem_tiny + 2 in [-2.44, +3.50]!
    #   EVEN BETTER: compress S13 (6 bits -> 3 pairs? No, 2*MAJ):
    #     - m13a = MAJ(p13[0..2]), m13b = MAJ(p13[3..5]) [2 ANDs]:
    #       0.25*S13 ≈ 0.5*(m13a + m13b) - 0.25!
    #     - m14a = MAJ(p14[0..2]), m14b = MAJ(p14[3..5]) [2 ANDs]:
    #       -0.375*S14 ≈ -0.75*(m14a + m14b) + 0.1875!
    #     - Exact 2-bit weight-1 sum:  -(c12a + c12b) - (m14a + m14b) + ...
    #     Let's test a ladder of tails from 2 ANDs up to 8 ANDs!!

    # Exact S12 via 2 FAs (ONLY 2 ANDs!!):
    s12a = p12[0] ^ p12[1] ^ p12[2]; c12a = pop_maj3(p12[0], p12[1], p12[2])
    s12b = p12[3] ^ p12[4] ^ s12a;   c12b = pop_maj3(p12[3], p12[4], s12a)
    assert np.array_equal(S12, 2 * (c12a + c12b) + s12b)

    # Exact S13 via 3 FAs + 1 HA? Wait: 6 bits -> 2 FAs give (s13a, c13a) + (s13b, c13b) [2 ANDs!]:
    #   S13 = 2*(c13a + c13b) + (s13a + s13b)!
    #   So 0.25*S13 = 0.5*(c13a + c13b) + 0.25*(s13a + s13b)!
    s13a = p13[0] ^ p13[1] ^ p13[2]; c13a = pop_maj3(p13[0], p13[1], p13[2])
    s13b = p13[3] ^ p13[4] ^ p13[5]; c13b = pop_maj3(p13[3], p13[4], p13[5])
    # Exact S14 via 2 FAs [2 ANDs!]:
    s14a = p14[0] ^ p14[1] ^ p14[2]; c14a = pop_maj3(p14[0], p14[1], p14[2])
    s14b = p14[3] ^ p14[4] ^ p14[5]; c14b = pop_maj3(p14[3], p14[4], p14[5])
    # Cheap S15 via 2 MAJs [2 ANDs!]:
    c15a = pop_maj3(p15[0], p15[1], p15[2])
    c15b = pop_maj3(p15[3], p15[4], p15[5])

    # Now look at the INTEGER approximations of (-0.5*S12 + 0.25*S13 - 0.375*S14 - 0.1875*S15 - 0.09375*S16):
    #   T_ex_all: exact round((-4*S12 + 2*S13 - 3*S14 - 1.5*S15 - 0.75*S16) / 8)
    #   T_ex_15:  exact round((-4*S12 + 2*S13 - 3*S14 - 1.5*S15) / 8)
    #   T_ex_14:  exact round((-4*S12 + 2*S13 - 3*S14) / 8)
    #   T_6and:   -(c12a+c12b) - (c14a+c14b) + MAJ(c13a, c13b, 1-s12b)  [2+2+2+1 = 7 ANDs! Zero multi-bit adder needed?!]
    #             Wait: check exact weight of T_7and:
    #               c12a+c12b has weight -1 (exact -0.5*S12 up to -0.5*s12b!)
    #               c14a+c14b has weight -1 (approximates -0.375*S14 ≈ -0.5*S14 -> slightly too strong by +0.125*S14)
    #               If instead we do: -(c12a+c12b) + floor((2*(c13a+c13b) - 2*s12b - 3*(c14a+c14b) - (s14a+s14b) - (c15a+c15b) + 2) / 4)
    #   T_8and_1: -(c12a+c12b) + ((2*(c13a+c13b) - 2*s12b - 3*(c14a+c14b) - (c15a+c15b) + 1) >> 2)
    #   T_4and_m: -(c12a+c12b) - pop_maj3(c14a, c14b, s12b)  [ONLY 5 ANDs!! wait: c14a,c14b are 2 ANDs, c12a,c12b 2 ANDs, maj 1 AND!]
    #   T_6and_m: -(c12a+c12b) - (c14a+c14b) + pop_maj3(c13a, c13b, 1 - s12b)  [7 ANDs!]
    #   T_7and_b: -(c12a+c12b) + pop_maj3(c13a, c13b, 1 - s12b) - pop_maj3(c14a, c14b, s14a) - pop_maj3(c14a, c14b, c15a) [8 ANDs!]
    #   Let's also check 3-bit carry-save of (-2*s12b + 2*(c13a+c13b) + (s13a+s13b) - 3*(c14a+c14b) - 1.5*(s14a+s14b) - (c15a+c15b)) / 4!

    rem_exact_all = np.rint(-0.5*S12 + 0.25*S13 - 0.375*S14 - 0.1875*S15 - 0.09375*S16).astype(np.int64)
    rem_exact_15  = np.rint(-0.5*S12 + 0.25*S13 - 0.375*S14 - 0.1875*S15 - 0.28).astype(np.int64)
    rem_exact_14  = np.rint(-0.5*S12 + 0.25*S13 - 0.375*S14 - 0.84).astype(np.int64)
    # 7-AND zero-adder MAJ tail:
    #   -(c12a+c12b) + MAJ(c13a, c13b, 1-s12b) - (c14a+c14b) [WAIT: check bias!]
    #   Mean of -(c12a+c12b) - 0.5*s12b + 0.25*S13 - 0.375*S14 - 0.1875*S15 - 0.09375*S16:
    #   With 2*c13a+2*c13b vs 3*c14a+3*c14b:
    rem_maj7 = -(c12a + c12b) - (c14a + c14b) + pop_maj3(c13a, c13b, 1 - s12b)
    # 9-AND exact-weight tail (c12a, c12b, c13a, c13b, c14a, c14b, c15a, c15b + 1-2 MAJs):
    #   Note: -0.5*s12b + 0.5*(c13a+c13b) - 0.75*(c14a+c14b) - 0.375*(c15a+c15b):
    #   In half-units (*2): -s12b + (c13a+c13b) - 1.5*(c14a+c14b) - 0.75*(c15a+c15b)
    #   Compare against: -(c14a+c14b) + (c13a+c13b - s12b - c15a + 1)>>1
    rem_maj8 = -(c12a + c12b) - (c14a + c14b) + ((c13a + c13b + (1 - s12b) + (1 - c15a)) >> 1) - 1
    rem_maj9 = -(c12a + c12b) + ((2 * (c13a + c13b) + (s13a + s13b) - 2 * s12b - 3 * (c14a + c14b) - (s14a + s14b) - (c15a + c15b) + 1) >> 2)
    # Check 6-AND tail (c12a, c12b, c13a, c13b, c14a, c14b -> ONLY 6 ANDs, plus 2-bit round):
    rem_6and = -(c12a + c12b) + ((2 * (c13a + c13b) + (s13a + s13b) - 2 * s12b - 3 * (c14a + c14b) - (s14a + s14b) - 1) >> 2)
    # Check 4-AND tail (c12a, c12b, c14a, c14b ONLY! Wait: what about 0.25*S13? S13 std is 0.31!):
    rem_4and = -(c12a + c12b) - ((3 * (c14a + c14b) + (s14a + s14b) + 2 * s12b - 1) >> 2)

    # Smooth cubics (capped at +9 so h[+4072] <= 1528 -> ZERO overflow at x=4,16,64!):
    b11 = (tabs >> 11) & 1; b10 = (tabs >> 10) & 1; b9 = (tabs >> 9) & 1; b8 = (tabs >> 8) & 1; b7 = (tabs >> 7) & 1
    c_4cap_mag = b11 * (1 + b9 + 3 * b10 + 2 * (b10 & b9) + (1 + b10) * b8 + ((b10 | b9) & ~(b10 & b9 & b8)) * b7) + ((1 - b11) & b10 & b9)
    c_4cap = np.where(s == 0, c_4cap_mag, -c_4cap_mag)
    top5 = tabs >> 7
    c5_lut = np.rint(10.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)
    c5_cap = np.where(s == 0, np.minimum(c5_lut, 9)[top5], -c5_lut[top5])
    # Exact 6-bit cubic (capped at 9):
    top6 = tabs >> 6
    c6_lut = np.rint(10.0 * (((np.arange(64) + 0.5) / 64.0) ** 3)).astype(np.int64)
    c6_cap = np.where(s == 0, np.minimum(c6_lut, 9)[top6], -c6_lut[top6])

    curves = {
        "EXACT_L6":      np.minimum(np.rint(q_ex + c_ex).astype(np.int64), 1528),
        "D8_exAll_c5":   base - S13 + rem_exact_all + c5_cap,
        "D8_ex15_c5":    base - S13 + rem_exact_15  + c5_cap,
        "D8_ex14_c5":    base - S13 + rem_exact_14  + c5_cap,
        "D8_maj9_c5":    base - S13 + rem_maj9      + c5_cap,
        "D8_maj9_c4":    base - S13 + rem_maj9      + c_4cap,
        "D8_6and_c5":    base - S13 + rem_6and      + c5_cap,
        "D8_6and_c4":    base - S13 + rem_6and      + c_4cap,
        "D8_maj8_c5":    base - S13 + rem_maj8      + c5_cap,
        "D8_maj7_c5":    base - S13 + rem_maj7      + c5_cap,
        "D8_4and_c5":    base - S13 + rem_4and      + c5_cap,
    }
    print("=== TIGHT DIRECT8_W7 (L=6) Curve Errors in P-units ===", flush=True)
    for nm, hp in curves.items():
        d = hp - (q_ex + c_ex)
        # Center d around its midpoint so we see true error span!
        mid = 0.5 * (d.min() + d.max())
        dc = d - mid
        print(f"  {nm:14s}: centered_err=[{dc.min():+5.2f}, {dc.max():+5.2f}] span={d.max()-d.min():4.2f} std={d.std():.3f} mid={mid:+5.2f} h[4072]={hp[4072+4096]}", flush=True)
    return curves


def main():
    t0 = time.time()
    curves = build_tight_d8_curves()
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    u_id = (2.0**27) * (4.0 * d / np.sqrt(n.astype(float)) - 1.0)

    fronts = [
        ("F5_dm1+D2_m17", 5, "dm1", 17, 487.5),
        ("F5_dm1+D2_m18", 5, "dm1", 18, 489.5),
        ("F5_mux+D2_dm1", 5, "mux", 0,  493.5),
        ("F6_dm1+D2_m15", 6, "dm1", 15, 501.5),
        ("F6_dm1+D2_m16", 6, "dm1", 16, 503.5),
    ]
    fronts_data = {}
    for fn, F1, m1, mu2, fcost in fronts:
        D, w1 = pd.div1_lin_tuned(q, delta, 18, F1, m1, "1ms")
        assert not w1
        m2 = "dm1" if mu2 == 0 else "mux"
        P, w2 = pd.div2_lin_tuned(q, D, 19, 18, 1, m2, "1ms", mu2)
        assert not w2
        fronts_data[fn] = (P, fcost)

    res_all = []
    for nm, hp0 in curves.items():
        if nm == "EXACT_L6":
            continue
        print(f"\n=== {nm} [L=6] ===", flush=True)
        for fn, (P_raw, fcost) in fronts_data.items():
            for fk_mode in ("cU", "cP"):
                P = (P_raw ^ code_k) if fk_mode == "cP" else P_raw
                T = P >> 6; T0 = T & 1
                best = None
                for sh in range(-3, 4):
                    hp = hp0 + sh
                    H = P + hp[T + 4096]
                    if int(H.max()) > 262143 or int(H.min()) < -262144: continue
                    if int(np.sum((H ^ P) < 0)) > 0: continue
                    U = (2 * H + T0) ^ (code_k if fk_mode == "cU" else 0)
                    eU = U - u_id
                    # ignore k>=8 small-x in span check (just check k<=7 span!)
                    eU7 = eU[k <= 7]
                    sp = float(eU7.max() - eU7.min())
                    cen = float(max(abs(eU7.min()), abs(eU7.max())))
                    if best is None or cen < best[0]:
                        best = (cen, sp, sh, hp, U)
                if best is None: continue
                cen, sp, sh, hp, U = best
                if sp > 16.0:
                    continue
                y0, _ = ps.skip_main(q, U)
                if int(np.sum((y0 < (1 << 25)) | (y0 >= (1 << 26)))): continue
                w0 = pairroute.observable(y0, k)
                m33, ch33, _ = ps.solve_lp_exact(w0, off, target, tol, 33)
                y1, _ = ps.skip_main(q, U ^ 1)
                w1 = pairroute.observable(y1, k)
                e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
                e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
                med = int(np.median(e0))
                wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
                mr33, chr33, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
                if m33 > 0 or mr33 > 0:
                    print(
                        f"  [{fn:13s} {fcost:5.1f}T {fk_mode}] WIN! sh={sh:+d} sp7={sp:5.2f} | "
                        f"33={m33/1e6:+6.1f}M({ch33:6.2f}T) R33={mr33/1e6:+6.1f}M({chr33:6.2f}T)",
                        flush=True,
                    )
                    res_all.append(dict(
                        name=nm, front=fn, fcost=fcost, fk_mode=fk_mode, sh=sh, span7=round(sp, 3),
                        m33=int(m33), ch33=round(ch33, 4), mr33=int(mr33), chr33=round(chr33, 4),
                    ))

    (HERE / "screen_l6_tight_d8_results.json").write_text(json.dumps(res_all, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
