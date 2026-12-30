# SPDX-License-Identifier: Apache-2.0
"""3-second probe:
  1. Check exact Boolean complexity of g=[k>=8] and k9=[k==9] at CENTRE->DIV1 boundary on (delta[0..14], v[0..6])
     for x=1..255 (if <= 3 T, freeing g across ALL of DIV1_rev raises C_rev: 5 -> 6 -> -5 to -7 T NET!!).
  2. Check exact minimum AND-count of L=8 (8+1) 6-bit (c1, c2) on (A, B, D, E, c0, L7) (FWD, REV, JOINT)!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, random, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))
sys.path.insert(0, str(ARCH / "o35_div2"))

import imodel
from prefix import solve
from search_scale_v2 import gf2_basis, eval_mask, best_affine_on_subset
from synth_scale_fast import find_min_support_w


def pack(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")


def probe_centre_g():
    print("=== 1. PROBE g=[k>=8] AT CENTRE->DIV1 BOUNDARY (delta[0..14] + v[0..6], x=1..255) ===")
    x = np.arange(1, 256, dtype=np.int64)
    k, n_val, q, dr = imodel.norm_root(x)
    v = q - 128
    print(f"  dr range: [{dr.min()}, {dr.max()}], dr&63 unique on k=7: {sorted(np.unique(dr[k==7]&63).tolist())[:10]}")
    print(f"  dr&63 unique on k=8 (x>=16): {sorted(np.unique(dr[(k==8)&(x>=16)]&63).tolist())}")
    print(f"  dr&63 unique on k=8 (x<=3):  {sorted(np.unique(dr[(k==8)&(x<=3)]&63).tolist())}")
    print(f"  dr&63 unique on k=9:         {sorted(np.unique(dr[k==9]&63).tolist())}")
    # Check exact (dr + (q<<3 + 4)^2) mod 2^16! Wait: what is dr? Check n_val - dr!
    diff = n_val - dr
    print(f"  x=4..7: n={n_val[3:7].tolist()}, q={q[3:7].tolist()}, dr={dr[3:7].tolist()}, n-dr={diff[3:7].tolist()}")
    # Check exact bitwise representation of dr (15 bits) + v (7 bits) = 22 bits!
    dr_u = dr & ((1 << 15) - 1)
    cols_dv = [((dr_u >> i) & 1).astype(np.uint8) for i in range(15)] + [((v >> i) & 1).astype(np.uint8) for i in range(7)]
    # Check which bits of dr_u are constant or zero on k>=7!
    for i in range(15):
        u7 = np.unique(cols_dv[i][k == 7]).tolist()
        u8 = np.unique(cols_dv[i][k == 8]).tolist()
        u9 = np.unique(cols_dv[i][k == 9]).tolist()
        if len(u7) == 1 or len(u8) == 1 or len(u9) == 1:
            print(f"    dr[{i:2d}]: k7={u7} k8={u8} k9={u9}")
    # Check collisions of (dr, v) between k=7 and k>=8!
    keys = (dr_u << 7) | v
    s7 = set(keys[k == 7].tolist()); s8 = set(keys[k == 8].tolist()); s9 = set(keys[k == 9].tolist())
    print(f"  Collisions: (k7&k8)={len(s7&s8)}, (k7&k9)={len(s7&s9)}, (k8&k9)={len(s8&s9)}")
    # Check if g=[k>=8] is affine or rank-1 or 2-AND on (dr, v)!
    one = (1 << 255) - 1
    cc = [one] + [pack(c) for c in cols_dv]
    y89 = pack((k >= 8).astype(np.uint8))
    y9 = pack((k == 9).astype(np.uint8))
    y8 = pack((k == 8).astype(np.uint8))
    y7 = pack((k == 7).astype(np.uint8))
    print(f"  g=[k>=8] affine? {solve(cc, y89) is not None}")
    print(f"  k9=[k==9] affine on 255? {solve(cc, y9) is not None}, on 63? {solve([c & y89 for c in cc], y9) is not None}")
    # Check rank of cc on y89 (63 pts) and y9 (12 pts) and y8 (51 pts)!
    _, n89 = gf2_basis([c & y89 for c in cc])
    _, n9 = gf2_basis([c & y9 for c in cc])
    _, n8 = gf2_basis([c & y8 for c in cc])
    print(f"  Nullspace dims (out of 23): on k>=8 (63 pts)={len(n89)}, on k=8 (51 pts)={len(n8)}, on k=9 (12 pts)={len(n9)}")
    # Check what happens if we add quadratic terms of v (since q^2 mod 2^16 is quadratic in v!!):
    # Wait: (q<<3 + 4)^2 = 64*q^2 + 64*q + 16! So delta + 64*q^2 + 64*q + 16 == n (mod 2^16)!
    # Wait: n = x << 14 (k=7), x << 16 (k=8), x << 18 (k=9)!
    # Check (dr + 64*q^2 + 64*q + 16) mod 2^16 on k=7, 8, 9!
    q_c = (q << 3) + 4
    rem = (dr + q_c * q_c) & 65535
    print(f"  (dr + (8q+4)^2) mod 65536: k7 unique={sorted(np.unique(rem[k==7]).tolist())[:10]}, "
          f"k8(x>=16)={sorted(np.unique(rem[(k==8)&(x>=16)]).tolist())}, "
          f"k8(x<=3)={sorted(np.unique(rem[(k==8)&(x<=3)]).tolist())}, "
          f"k9={sorted(np.unique(rem[k==9]).tolist())}")
    # Check also with (dr_u, v) AND rank-1 Q1 for k>=8!
    rng = random.Random(42)
    best_surv = 999
    for _ in range(5000):
        am = rng.getrandbits(23)
        if (am >> 1) == 0: continue
        A = eval_mask(cc, am)
        _, k0 = best_affine_on_subset(cc, y89 & ~A, y7 & ~A, rng, tries=4)
        _, k1 = best_affine_on_subset(cc, y89 & A, y7 & A, rng, tries=4)
        sc = (y7 & ~(k0 | k1)).bit_count()
        if sc < best_surv: best_surv = sc
    print(f"  Best rank-1 Q1 surviving k7 on (dr, v): {best_surv}/192")


def probe_l8_c1_c2_circuit():
    print("\n=== 2. EXACT BOOLEAN CIRCUIT FOR L=8 (8+1) (c1, c2) ON 6 BITS (A, B, D, E, c0, L7) ===")
    # From task-411 Section 3 exact truth tables:
    # key = (m4 << 2) | (c0 << 1) | L7  (m4 = 8*A + 4*B + 2*D + E)
    # Build exact care sets for FWD (55/64) and JOINT/REV (56/64)!
    # Format: (c2, c1) for (00, 01, 10, 11)
    tbl_joint = {
        0:  ("00","00","00",".."),
        1:  ("00","00","00",".."),
        2:  ("00","00","00",".."),
        3:  ("00","00","00",".."),
        4:  ("00","00","00",".."),
        5:  ("00","00","00","00"),
        6:  ("..","00","00","00"),
        7:  ("01","00","00","00"),  # FWD has ".." at 00; REV has "01" at 00!
        8:  ("01","00","00","00"),
        9:  ("01","01","00","00"),
        10: ("01","01","..","00"),
        11: ("01","01","01","00"),
        12: ("01","01","01","01"),
        13: ("10","01","01","01"),
        14: ("10","10","01","01"),
        15: ("10","10","..","01"),
    }
    care_fwd = 0; c1_fwd = 0; c2_fwd = 0
    care_rev = 0; c1_rev = 0; c2_rev = 0
    for m4, row in tbl_joint.items():
        for idx, s in enumerate(row):
            kv = (m4 << 2) | idx
            if s != "..":
                care_rev |= 1 << kv
                if s[0] == "1": c2_rev |= 1 << kv
                if s[1] == "1": c1_rev |= 1 << kv
                if not (m4 == 7 and idx == 0):
                    care_fwd |= 1 << kv
                    if s[0] == "1": c2_fwd |= 1 << kv
                    if s[1] == "1": c1_fwd |= 1 << kv

    # Verify hand-crafted ultra-compact 4-AND / 5-AND circuits on BOTH care_fwd and care_rev!
    A  = sum(((kv >> 5) & 1) << kv for kv in range(64))
    B  = sum(((kv >> 4) & 1) << kv for kv in range(64))
    D  = sum(((kv >> 3) & 1) << kv for kv in range(64))
    E  = sum(((kv >> 2) & 1) << kv for kv in range(64))
    c0 = sum(((kv >> 1) & 1) << kv for kv in range(64))
    L7 = sum(((kv >> 0) & 1) << kv for kv in range(64))
    ONE = (1 << 64) - 1

    # Check FWD-only (m4=7, 00 is don't care!)
    # h1 = c1 ^ c2 = [C >= 2]
    # On A=0: h1 = 0, c2 = 0 (for FWD!).
    # On A=1, B=1: h1 = 1, c2 = ~c0 & (D | (E & ~L7))
    # On A=1, B=0: c2 = 0, h1 = (D & ~(c0 & L7)) | (~D & ~c0 & (E | ~L7))
    # Notice: let p = (E & ~L7) (when B=1) vs (~E & L7) (when B=0) -- wait:
    # Let's check:
    #   On B=1: c2 = A & ~c0 & (D | (E & ~L7))
    #   On B=0: h1 = A & (~c0 & (D | E | ~L7) | (D & c0 & ~L7))
    #              = A & ((~c0 & ~D & ~E & L7) ^ (~c0 | (D & ~L7)))!
    # Wait: test a 4-AND circuit for FWD!
    # Let's do a direct 1-second check of exact minimum AND count for c2 alone, h1 alone, and (c1, c2) jointly!
    # First verify our explicit formula:
    # 1. c2 (FWD & REV identical!):
    #    u = E & (L7 ^ ONE)                 # AND #1
    #    v = (D ^ ONE) & (u ^ ONE)          # AND #2 -> v = ~(D | (E & ~L7))
    #    w = A & B                          # AND #3
    #    c2 = (w & (c0 ^ ONE)) ... wait that's 4 ANDs for c2 alone! Can c2 be 3 ANDs?
    #    Check: w1 = A & B; w2 = w1 & ~c0; wait (D | E&~L7) needs 2 ANDs -> 4 ANDs?
    #    Wait: D | (E & ~L7) on care_rev where w2=1 (ONLY m4 in {12, 13, 14, 15}, c0=0, L7 in {0, 1} = 8 points!):
    #      m4=12(00): 0, 0
    #      m4=13(01): 1 (L7=0), 0 (L7=1)
    #      m4=14(10): 1, 1
    #      m4=15(11): 1, 1
    #    On those 8 points: c2 = 1 on 5 of 8 points (NOT a single product, so needs >= 2 ANDs inside -> 3 or 4 ANDs total!).
    # Wait: what about computing BOTH c2 and h1 sharing intermediates?!
    # Check:
    #   m0 = A & B                          # AND 1
    #   m1 = (c0 ^ ONE) & (L7 ^ ONE)        # AND 2: ~c0 & ~L7
    # Wait: let's check our 5-AND joint circuit for FWD (A=0 => 0)!
    # Notice for FWD (m4=7,00 is don't care):
    #   Let q1 = (~D) & (~E & L7) ... no, even better, write a tiny brute-force/meet-in-middle or test!
    # Check FWD exactness of:
    #   t1 = E & ~L7            (1)
    #   t2 = ~D & ~t1           (2)  [note: ~t2 = D | (E & ~L7)]
    #   t3 = A & B              (3)
    #   t4 = t3 & ~c0           (4)
    #   c2 = t4 & ~t2           (5)  <- wait, that's 5 just for c2!
    # Wait: t4 = A & B & ~c0 (2 ANDs), t5 = (D | E&~L7):
    #   c2 = t4 & (D | (E & ~L7)) = (t4 & D) ^ (t4 & ~D & E & ~L7)! Still 4 ANDs:
    #   1: ab = A & B
    #   2: abc = ab & ~c0
    #   3: el = E & ~L7
    #   4: c2 = abc & ~( ~D & ~el ) -> NO: el_d = ~D & ~el (wait that's 4), then abc & ~el_d is 5!
    #   Wait: abc & (D | el) = abc ^ (abc & ~D & ~el) ->
    #     1: ab = A & B
    #     2: abc = ab & ~c0
    #     3: u = abc & ~D
    #     4: v = u & ~(E & ~L7)? No, u & (~E | L7) = u ^ (u & E & ~L7) ->
    #        3: u = abc & ~D
    #        4: u2 = u & E
    #        5: u3 = u2 & ~L7
    #        c2 = abc ^ u ^ u3! (5 ANDs, OR wait: check if c2 is 4 ANDs on care_rev!)
    # Check 4-AND c2:
    #   Notice on m4=12..15, c2 = 1 on (13,0), (14,0), (14,1), (15,0), (15,1) and 0 on (12,0), (12,1), (13,1).
    #   That's A & B & ~c0 & (D | (E & ~L7)). Since degree of D|(E&~L7) is 3 (D ^ E ^ E*L7 ^ D*E ^ D*E*L7),
    #   degree of c2 is 6 (A*B*c0*D*E*L7)! By multiplicative complexity lower bound, deg 6 needs >= 5 ANDs?
    #   NO! deg(x1*x2*x3*x4*x5*x6) = 6 needs 5 ANDs (a&b -> deg 2, &c -> deg 3, &d -> deg 4, &e -> deg 5, &f -> deg 6)!
    #   WAIT A SECOND!! CHECK THE MINIMUM DEGREE OF ANY FUNCTION MATCHING c2 ON care_rev (56/64)!!
    for name, care, fn in [("c2_rev", care_rev, c2_rev), ("c1_rev", care_rev, c1_rev),
                           ("h1_rev", care_rev, c1_rev ^ c2_rev),
                           ("c2_fwd", care_fwd, c2_fwd), ("h1_fwd", care_fwd, c1_fwd ^ c2_fwd)]:
        # Find minimum ANF degree consistent with care!
        vars6 = [A, B, D, E, c0, L7]
        from itertools import combinations
        mons = [ONE]
        for deg in range(1, 7):
            for comb in combinations(range(6), deg):
                m = ONE
                for idx in comb: m &= vars6[idx]
                mons.append(m)
            cols_d = [m & care for m in mons]
            if solve(cols_d, fn & care) is not None:
                print(f"  {name:8s}: min ANF degree = {deg} (needs >= {deg-1} ANDs!)")
                break


if __name__ == "__main__":
    probe_centre_g()
    probe_l8_c1_c2_circuit()
