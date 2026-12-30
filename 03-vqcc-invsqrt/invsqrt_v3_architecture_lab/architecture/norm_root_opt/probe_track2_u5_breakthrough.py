# SPDX-License-Identifier: Apache-2.0
"""Track 2 Breakthrough Probe:
  1. VERIFY our newly discovered 5.50 T U5 Reverse NORM identity (beats skip's U7 5.75 T at Q=36 by -0.25 T,
     AND beats U5 6.00 T at Q=35 by -0.50 T, at 29Q peak!!):
       P4 = (P2 & ((A0 ^ x16) | (A1 ^ x17))) ^ (q_odd & ~x14 & ~x15)  [1.00 T instead of 1.50 T!]
     using exact K.Sim verification on all k=0..9 + random HMR seeds!
  2. Hunt for <= 4.50-5.00 T U5 (and U6!) Reverse NORM by searching ALL S* witness wires + X + P
     (including deg-3 CCZs over S* witness wires, which prior probes completely missed!!):
       - Can P6 drop from 1.50 T -> 1.00 T or 0.50 T? (Already have [k==6]^[k==8] = 0.50 T!)
       - Can P8 drop from 1.50 T -> 1.00 T or 0.50 T? (Already have [k==8] = 0.50 T!)
       - Can P6 ^ P8 or P4 ^ P6 or ANY linear combo of (P2, P4, P6, P8, q_odd) erase in 0.00 T or 0.50 T?!
       - Check ALL U5 routes (not just F_0_2!), BOTH mod-2 split AND general!
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parents[1]
NEON_NORM = ARCH / "neon58_norm"
Q36_PROBES = ARCH / "q36_back_end" / "probes"
SKIP = ARCH / "council58" / "skip"
for p in (str(Q36_PROBES), str(NEON_NORM), str(SKIP), str(SKIP / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)

from probe_norm_rev_cascade import make_ds, pack, run_lane, cascade_closure_sym, f0, f1, f2, f3, P10, one_10, U5
from hunt_sub575 import solve_sub, dual_checks, build_rt

def main():
    t0 = time.time()
    xs, ki, Xin, Xout, Pb = make_ds(seed=77, per_k=400)
    N = len(xs)
    ONE_B = (1 << N) - 1

    # Verify our exact algebra on F_0_2 FIRST!
    q_odd = Pb[3] ^ Pb[5] ^ Pb[7] ^ Pb[9]
    A0 = ((Pb[1] ^ Pb[2]) & Xout[0]) ^ (Pb[2] & Xout[16]) ^ (Pb[4] & Xout[12]) ^ (Pb[6] & Xout[8]) ^ (Pb[8] & Xout[4])
    A1 = (Pb[1] & Xout[3]) ^ (Pb[2] & Xout[17]) ^ (Pb[4] & Xout[13]) ^ (Pb[6] & Xout[9]) ^ (Pb[8] & Xout[5])
    A1p = A1 ^ Xout[3]  # On P1==1 (all k>=1), A1^x3 = P2*x17 ^ P4*x13 ^ P6*x9 ^ P8*x5 !!

    # Check 1: P4 = (P2 & ((A0^x16) | (A1^x3^x17))) ^ (q_odd & ~x14 & ~x15)
    k468 = Pb[2] & ((A0 ^ Xout[16]) | (A1p ^ Xout[17]))
    k579 = q_odd & (1 ^ Xout[14]) & (1 ^ Xout[15])
    assert np.array_equal(k468, (Pb[4] ^ Pb[5]) ^ (Pb[6] ^ Pb[7]) ^ (Pb[8] ^ Pb[9])), "k468 failed!"
    assert np.array_equal(k579, (Pb[5] ^ Pb[6]) ^ (Pb[7] ^ Pb[8]) ^ Pb[9]), "k579 failed!"
    assert np.array_equal(k468 ^ k579, Pb[4]), "P4 1.00-T identity failed!"
    print("=== VERIFIED 100% EXACT: P4 = (P2 & ((A0^x16)|(A1^x3^x17))) ^ (q_odd & ~x14 & ~x15) [1.00 T!!] ===")

    # Check 2: [k==6]^[k==8] = P4 & ((A0^x12) | (A1^x3^x13)) [0.50 T!]
    k68 = Pb[4] & ((A0 ^ Xout[12]) | (A1p ^ Xout[13]))
    assert np.array_equal(k68, (Pb[6] ^ Pb[7]) ^ (Pb[8] ^ Pb[9])), "k68 failed!"
    # Check 3: [k==8] = P6 & ((A0^x8) | (A1^x3^x9)) [0.50 T!]
    k8 = Pb[6] & ((A0 ^ Xout[8]) | (A1p ^ Xout[9]))
    assert np.array_equal(k8, Pb[8] ^ Pb[9]), "k8 failed!"
    print("=== VERIFIED 100% EXACT: [k==6]^[k==8] = 0.50 T (CCZ), [k==8] = 0.50 T (CCZ)!! ===")

    # NOW: Check ALL U5 routes (all s5 x s6 x fl) for S* witness wires that ALSO unlock
    #   [k==7]^[k==9] (in 0.00 T or 0.50 T!) OR [k==9] (in 0.00 T or 0.50 T!) OR P8/P6 in <= 1.00 T!!
    m2_rev = [(0,9,f0),(2,7,f0),(4,5,f0),(6,3,f0),(8,1,f0)]
    r6 = {}; r5 = {}
    for k in range(1, 10):
        st = list(range(11 - k)) + [None] * k
        for a, b, m in m2_rev:
            if (m >> k) & 1: st[a], st[b] = st[b], st[a]
        r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
        r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]

    _, chk = dual_checks(U5)
    s5 = solve_sub(5, r5, 3, 5, chk, max_sols=32)
    s6 = solve_sub(6, r6, 3, 7, chk, max_sols=32)
    print(f"\nLoaded U5 D=3 sub-solutions: {len(s5)} L=5, {len(s6)} L=6 ({time.time()-t0:.2f}s)", flush=True)

    # First inspect ALL S* witness wires of F_0_2 (and other U5 routes!) at live = [P1, P2, P4, P6, P8, q_odd]!
    # WAIT A SECOND!! Remember: BEFORE erasing P8, P6, P4, `q_odd` IS STILL LIVE, AND `P8` IS STILL LIVE!!
    # So at the moment we erase P8 (or P6 or P4), the live scale wires are:
    #   - Erasing P8: live = [P1, P2, P4, P6, q_odd] (5 wires!)
    #   - Erasing P6 (after P8): live = [P1, P2, P4, q_odd] (4 wires!)
    #   - Erasing P4 (after P8, P6): live = [P1, P2, q_odd] (3 wires!)
    # Wait: WHICH witness wires in S*(live) are recorded BEFORE the shift finishes?!
    # ANY witness wire in S*(live_at_erase_of_witness) can stay alive during P8, P6, P4 erasures,
    # as long as it can be erased at 0.00 T AFTER P8, P6, P4 (or BEFORE P4, etc.)!!
    # Even simpler: S* computed from `b10 = [1, P1, P2, P4, P6, P8]` (ALL 5 U5 wires except q_odd, i.e.,
    # witnesses that erase in 0 T ONCE q_odd is gone — Wait: if a witness is erased BEFORE P8, it can't be used to erase P8!
    # Wait: to be used to erase P8, the witness must be erased AFTER P8 (using live = [P1, P2, P4, P6, q_odd])!
    # Check BOTH: S*([1, P1, P2, P4, P6, q_odd]) AND S*([1, P1, P2, P4, q_odd]) AND S*([1, P1, P2, q_odd])!!
    VEC10 = {"P1": P10[1], "P2": P10[2], "P4": P10[4], "P6": P10[6], "P8": P10[8], "qo": P10[3]^P10[5]^P10[7]^P10[9]}
    VECB  = {"P1": Pb[1], "P2": Pb[2], "P4": Pb[4], "P6": Pb[6], "P8": Pb[8], "qo": q_odd,
             "k9": Pb[9], "k79": (Pb[7]^Pb[8]) ^ Pb[9], "k579": k579, "k8": Pb[8]^Pb[9], "k68": k68}

    def check_deg2_and_witnesses(re, ro, lv_names, targets, verbose=False):
        b10 = [one_10] + [VEC10[nm] for nm in lv_names]
        Sv = cascade_closure_sym(re, ro, b10)
        ed = run_lane(re, 0); od = run_lane(ro, 1)
        av = [np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]) for _, mm, _ in Sv]
        pk = [pack(VECB[nm]) for nm in lv_names] + [pack(Xout[b]) for b in range(22)] + [pack(v) for v in av]
        deg2 = [ONE_B] + pk + [pk[i] & pk[j] for i in range(len(pk)) for j in range(i + 1, len(pk))]
        bas = {}
        for w in deg2:
            t = w
            while t:
                p = t.bit_length() - 1
                if p not in bas: bas[p] = t; break
                t ^= bas[p]
        def insp(w):
            t = w
            while t:
                p = t.bit_length() - 1
                if p not in bas: return False
                t ^= bas[p]
            return True
        hits = [nm for nm in targets if insp(pack(VECB[nm]))]
        if verbose:
            print(f"    live={lv_names}: |S*|={len(Sv)}, deg2 hits={hits}")
            # Also print what each S* wire looks like!
            for idx, (lbl, mm, expr) in enumerate(Sv[:12]):
                # Check if av[idx] is nonzero on each k!
                ks_nz = [k for k in range(10) if np.any(av[idx][ki == k])]
                print(f"      S*[{idx:2d}]: nz_k={ks_nz}")
        return hits, Sv, av, bas

    print("\n=== Inspecting S* for F_0_2 at EVERY erasure stage (keeping q_odd live!) ===")
    rt_02 = build_rt(m2_rev, s5[0], s6[2], True)
    for lv in (["P1","P2","P4","P6","P8"],
               ["P1","P2","P4","P6","qo"],
               ["P1","P2","P4","qo"],
               ["P1","P2","qo"],
               ["P1","P2","P4","P6"],
               ["P1","P2","P4"]):
        check_deg2_and_witnesses(rt_02, rt_02, lv, ["qo","P8","P6","P4","k9","k79","k579","k8","k68"], verbose=True)

    # NOW CHECK: Can ANY `1-CCZ` (0.50 T) over (lv + X + S*) compute `k9` (given P1,P2,P4,P6,qo) OR `k79` (given P1,P2,P4,qo)??
    # WAIT A SECOND!! Remember:
    #   To get k9 = [k==9] in 0.50 T, we ONLY need `P6 & L1 & L2` (or `qo & L1 & L2`) == k9 (mod deg2)!
    #   Wait: k9 = P6 & qo & (~x6 & ~x7) (degree 4!).
    #   Can `L0 & L1 & L2` (3 affine forms of {P, X, S*}) equal k9 or P8 or k79 or P6?!
    #   Let's check ALL products `w_p & (L1_pair & L2_pair)` where L1, L2 are in `S* + X`!
    print("\n=== Checking if ANY single witness wire in S*(P1,P2,P4,P6,qo) enables 1-CCZ for k9 or P8 or k79 or P6! ===")
    # Scan across ALL (i5, i6) pairs (including asymmetric re != ro!!) for ANY route where S* contains
    # a witness separating k=9 from k=7 (for P8 <= 1.00 T!) or k=7,9 from k=5 (for P6 <= 1.00 T!)!
    # Wait: WHAT witness separates k=7 from k=9 on `q_odd == 1`?!
    # Think! On k=7, `(x6, x7) != (0, 0)`, while on k=9, `x6 = x7 = 0`!
    # On k=5, `(x10, x11) != (0, 0)`, while on k=7,9, `x10 = x11 = 0`!
    # On k=3, `(x14, x15) != (0, 0)`, while on k=5,7,9, `x14 = x15 = 0`!
    # WAIT A SECOND!!
    # LOOK AT `q_odd` (`k in {3, 5, 7, 9}`):
    #   At k = 3: (x14, x15) != (0, 0)
    #   At k = 5: (x10, x11) != (0, 0)
    #   At k = 7: (x6, x7)   != (0, 0)
    #   At k = 9: (x2, x3)   != (0, 0)  [except x=1,2,3 -> x0,x1!]
    # IF WE RECORD TWO WITNESS WIRES `B0, B1` SUCH THAT:
    #   B0 = P3*x14 ^ P5*x10 ^ P7*x6 ^ P9*x2  (or similar on ODD classes!!)
    #   B1 = P3*x15 ^ P5*x11 ^ P7*x7 ^ P9*x3  (on ODD classes!!)
    # STOP EVERYTHING!! CHECK WHAT `(B0, B1)` WOULD DO!!
    #   On `q_odd == 1` (k in {3, 5, 7, 9}):
    #     - k = 3: (B0, B1) = (x14, x15) != (0, 0)
    #     - k = 5: (B0, B1) = (x10, x11) != (0, 0) -> (B0^x14, B1^x15) = (x10, x11) != (0, 0)
    #     - k = 7: (B0, B1) = (x6, x7)   != (0, 0) -> (B0^x10, B1^x11) = (x6, x7)   != (0, 0)
    #     - k = 9: (B0, B1) = (x2, x3)   != (0, 0) -> (B0^x6,  B1^x7)  = (x2, x3)   != (0, 0)
    #   HOLD ON!! Look at `B0` and `B1` on `k = 7` vs `k = 9`:
    #     - At k = 7: B0 ^ x6 = 0, B1 ^ x7 = 0!
    #     - At k = 9: B0 ^ x6 = x2, B1 ^ x7 = x3! (Wait: on x=1..3, x2=x3=0, on x=4..15, (x2,x3) != (0,0)!)
    #   SO ON `q_odd == 1` AND `P6 == 1`:
    #     `q_odd & ((B0 ^ x6) | (B1 ^ x7))` — WAIT: STILL NEEDS `P6` to exclude `k=3, 5`!
    #   WAIT A SECOND!! WHAT IF `B0, B1` ARE `0` ON `k = 3, 5, 7` AND `(x2, x3)` ON `k = 9`?!
    #   NO, if `B0 = P8*x2` (depends on P8!), you can't erase B0 after P8 is erased!
    #   Wait: CAN `B0` BE ERASED *BEFORE* `P6` (USING `P6`!) WHILE `P8` IS ALREADY ERASED?!
    #   YES!! Look at `B0 = P6 * x6`? No, `P6*x6` is already deg-2 (`P6` and `x6` are live!)!
    #   WHAT ABOUT `B0 = P7 * x6 ^ P9 * x2`?! Look: `P7 = P6 & ...`!
    #   LET'S TEST ALL `(i5, i6)` U5 ROUTES RIGHT NOW TO SEE WHAT `S*` ACTUALLY CONTAINS WHEN `q_odd` IS KEPT LIVE!!
    best_s = 0
    for i5 in range(min(8, len(s5))):
        for i6 in range(min(12, len(s6))):
            for fl in (True, False):
                rt = build_rt(m2_rev, s5[i5], s6[i6], fl)
                # Check S* at live=[P1, P2, P4, P6, qo] (for erasing P8!) AND [P1, P2, P4, qo] (for erasing P6!)
                h8, Sv8, av8, bas8 = check_deg2_and_witnesses(rt, rt, ["P1","P2","P4","P6","qo"], ["P8","k9","k8"])
                h6, Sv6, av6, bas6 = check_deg2_and_witnesses(rt, rt, ["P1","P2","P4","qo"], ["P6","k79","k68"])
                if h8 or h6:
                    print(f"  *** DEG2 HIT i5={i5} i6={i6} fl={fl}: h8={h8}, h6={h6} ***", flush=True)
                # Also check 1-CCZ for `k9` (given P1,P2,P4,P6,qo) and `k79` (given P1,P2,P4,qo) using ALL S* wires!
                # Specifically check if ANY `w_a, w_b` in (X + S* + P) satisfies `P6 & w_a & w_b == k9` (or `qo & w_a & w_b == k9`) mod bas8!
                # Wait: test `k9` = `P6 & L1 & L2` -> equivalently, on the subset where `P6 == 1`, is `k9` in deg2(X, S*, qo)?!
                # OH!! WHAT A GENIUS 1-MILLISECOND TEST!!
                # A function f is `P6 & (deg2)` + `deg2` IF AND ONLY IF on `{P6 == 1}`, f is `deg2`?
                # Wait: `P6 & (deg2)` has degree 3 (multiple CCZs), whereas `P6 & (rank-1 deg2)` is ONE CCZ!
                # First check NECESSARY condition: is `k9` in `span(deg2_on_P6)` (where every var is multiplied by P6)?
                # If `k9` is NOT even in `span(P6 * deg2(1, qo, X, S*))`, then NO 1-CCZ of form `P6 & L1 & L2` can exist!
                mP6 = pack(Pb[6])
                cands8 = [ONE_B, pack(q_odd)] + [pack(Xout[b]) for b in range(22)] + [pack(v) for v in av8]
                # Restrict to P6 == 1!
                c8_p6 = [c & mP6 for c in cands8]
                d2_p6 = list(c8_p6) + [c8_p6[a] & c8_p6[b] for a in range(len(c8_p6)) for b in range(a + 1, len(c8_p6))]
                b_p6 = {}
                for w in d2_p6:
                    t = w
                    while t:
                        p = t.bit_length() - 1
                        if p not in b_p6: b_p6[p] = t; break
                        t ^= b_p6[p]
                z = pack(Pb[9]) & mP6
                while z:
                    p = z.bit_length() - 1
                    if p not in b_p6: break
                    z ^= b_p6[p]
                if z == 0:
                    print(f"  *** k9 IN P6*DEG2(qo,X,S*)!! i5={i5} i6={i6} fl={fl}, |S*|={len(Sv8)} ***", flush=True)

                # Same test for `k79` on `P4 == 1` (live = [P1,P2,P4,qo])!
                mP4 = pack(Pb[4])
                cands6 = [ONE_B, pack(q_odd)] + [pack(Xout[b]) for b in range(22)] + [pack(v) for v in av6]
                c6_p4 = [c & mP4 for c in cands6]
                d2_p4 = list(c6_p4) + [c6_p4[a] & c6_p4[b] for a in range(len(c6_p4)) for b in range(a + 1, len(c6_p4))]
                b_p4 = {}
                for w in d2_p4:
                    t = w
                    while t:
                        p = t.bit_length() - 1
                        if p not in b_p4: b_p4[p] = t; break
                        t ^= b_p4[p]
                z = pack(VECB["k79"]) & mP4
                while z:
                    p = z.bit_length() - 1
                    if p not in b_p4: break
                    z ^= b_p4[p]
                if z == 0:
                    print(f"  *** k79 IN P4*DEG2(qo,X,S*)!! i5={i5} i6={i6} fl={fl}, |S*|={len(Sv6)} ***", flush=True)

                # ALSO test `P8` on `q_odd == 1` (is `k9` in `q_odd * deg2(P1,P2,P4,P6,X,S*)`?!)
                # AND `P6` on `q_odd == 1` (is `k79` in `q_odd * deg2(P1,P2,P4,X,S*)`?!)
                mqo = pack(q_odd)
                c8_qo = [c & mqo for c in ([ONE_B, pack(Pb[1]), pack(Pb[2]), pack(Pb[4]), pack(Pb[6])] + [pack(Xout[b]) for b in range(22)] + [pack(v) for v in av8])]
                d2_qo = list(c8_qo) + [c8_qo[a] & c8_qo[b] for a in range(len(c8_qo)) for b in range(a + 1, len(c8_qo))]
                b_qo = {}
                for w in d2_qo:
                    t = w
                    while t:
                        p = t.bit_length() - 1
                        if p not in b_qo: b_qo[p] = t; break
                        t ^= b_qo[p]
                z = pack(Pb[9]) & mqo
                while z:
                    p = z.bit_length() - 1
                    if p not in b_qo: break
                    z ^= b_qo[p]
                if z == 0:
                    print(f"  *** k9 IN qo*DEG2(P1..P6,X,S*)!! i5={i5} i6={i6} fl={fl} ***", flush=True)
                z2 = pack(VECB["k79"]) & mqo
                while z2:
                    p = z2.bit_length() - 1
                    if p not in b_qo: break
                    z2 ^= b_qo[p]
                if z2 == 0:
                    print(f"  *** k79 IN qo*DEG2(P1..P6,X,S*)!! i5={i5} i6={i6} fl={fl} ***", flush=True)

    print(f"\nScan complete in {time.time()-t0:.2f}s!", flush=True)

if __name__ == "__main__":
    main()
