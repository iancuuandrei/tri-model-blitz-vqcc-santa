# SPDX-License-Identifier: Apache-2.0
"""Find exact 4-AND joint XOR-AND DAG (and minimum temp wires!) for L=7 5-var (c2, a0, a1, a2, a3) -> (h0^h2, h1_sat),
AND check L=6 (A5[0..4], c2) -> (h0, h1, h2) [BOTH-SIDES, NO s, NO c0, NO c1?!]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
CURVE = ROOT / "o35_curve"
SHORT = ROOT / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))
sys.path.insert(0, str(CURVE))

from verify_full_domain_taps import load_front_db


def pack_bits(arr):
    v = 0
    for i, b in enumerate(arr):
        if b: v |= (1 << i)
    return v


def gf2_solve(basis, target, mask):
    piv = {}
    for i, v in enumerate(basis):
        x = v & mask; cm = 1 << i
        while x:
            b = x.bit_length() - 1
            if b not in piv: piv[b] = (x, cm); break
            px, pm = piv[b]; x ^= px; cm ^= pm
    x = target & mask; am = 0
    while x:
        b = x.bit_length() - 1
        if b not in piv: return None
        px, pm = piv[b]; x ^= px; am ^= pm
    return am


def one_and_solve(cur, tp, mask):
    k = len(cur)
    vals_lin = [0] * (1 << k)
    for i in range(k):
        bit = 1 << i; vi = cur[i]
        for m in range(bit): vals_lin[m | bit] = vals_lin[m] ^ vi
    am0 = gf2_solve(cur, tp, mask)
    if am0 is not None: return (0, 0, am0)
    for mL in range(1, 1 << k):
        vL = vals_lin[mL]
        if vL == 0 or vL == mask: continue
        am = gf2_solve(cur, tp, mask ^ vL)
        if am is None: continue
        bm = gf2_solve(cur, tp ^ vals_lin[am], vL)
        if bm is not None: return (mL, bm, am)
    return None


def main():
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    H7 = np.load(CURVE / "H_j61_L7_h5_4q2and_Hge0_cap60.npy")
    T = p7 >> 7; L = p7 & 127
    h = H7[T + 4096]; C = (L + h) >> 7; T_new = T + C
    M = np.where(T < 0, ~T, T); Mn = np.where(T_new < 0, ~T_new, T_new)
    A4o, A4n = M >> 8, Mn >> 8
    c2 = (C >> 2) & 1
    q3 = C >> 3
    h0x = (q3 & 1) ^ (q3 == 4).astype(np.int64)
    h1s = (q3 >= 2).astype(np.int64)

    k5 = np.r_[(A4o << 1) | c2, (A4n << 1) | c2]
    uk5, idx5 = np.unique(k5, return_index=True)
    h0x_u = np.r_[h0x, h0x][idx5]
    h1s_u = np.r_[h1s, h1s][idx5]
    care5 = (1 << len(uk5)) - 1
    names5 = ["c2", "a0", "a1", "a2", "a3"]
    inps5 = [pack_bits(((uk5 >> b) & 1) != 0) for b in range(5)]
    base6 = [care5] + inps5
    h0x_p = pack_bits(h0x_u != 0)
    h1s_p = pack_bits(h1s_u != 0)

    def fmt5(m, ex=None):
        ps = []
        if m & 1: ps.append("1")
        for i in range(5):
            if (m >> (i + 1)) & 1: ps.append(names5[i])
        if ex:
            for i, en in enumerate(ex):
                if (m >> (6 + i)) & 1: ps.append(en)
        return "(" + "^".join(ps) + ")" if len(ps) > 1 else (ps[0] if ps else "0")

    def eval_m(cur, m):
        v = 0
        for i in range(len(cur)):
            if (m >> i) & 1: v ^= cur[i]
        return v

    # Collect all 1-AND products over base6
    aff5 = [(m, eval_m(base6, m)) for m in range(1, 64)]
    seen5 = set(); p5 = []
    for i in range(len(aff5)):
        m1, v1 = aff5[i]
        if v1 == 0 or v1 == care5: continue
        for j in range(i + 1, len(aff5)):
            m2, v2 = aff5[j]
            if v2 == 0 or v2 == care5: continue
            p = v1 & v2
            if p not in seen5 and gf2_solve(base6, p, care5) is None:
                seen5.add(p); p5.append((p, m1, m2))
    print(f"L=7 5-var distinct deg-2 prods: {len(p5)}")

    # Find ALL 2-AND solutions for h1s (there are 32), then test adding 1 more AND g3 (either pure deg-2 OR using g1, g2!)
    # to make h0x 1-AND solvable -> TOTAL 4 ANDs for BOTH (h1s, h0x)!!
    h1s_2 = []
    for pv, m1, m2 in p5:
        r = one_and_solve(base6 + [pv], h1s_p, care5)
        if r is not None:
            mL, bm, am = r
            g2 = eval_m(base6 + [pv], mL) & eval_m(base6 + [pv], bm)
            h1s_2.append((pv, m1, m2, g2, r))
    print(f"h1_sat 2-AND solutions: {len(h1s_2)}")

    # Also check: can h1_sat be computed WITH ONLY 2 WIRES (g1, h1_sat) -> erase g1 -> 1 wire h1_sat,
    # AND THEN h0x computed using h1_sat + 1 temp wire g3 + h0x (ONLY 3 WIRES PEAK!!)?!
    # That means g3 can use base6 + [h1s_p] (so g1 is ALREADY ERASED before g3!!)!
    print("\n--- SEARCHING ZERO-TEMP-OVERLAP 4-AND DAGS (g1->h1s, erase g1; g3->h0x, erase g3 -> PEAK ONLY 3 WIRES!!) ---")
    cur_h1 = base6 + [h1s_p]
    aff7 = [(m, eval_m(cur_h1, m)) for m in range(1, 128)]
    seen7 = set(); p7_list = []
    for i in range(len(aff7)):
        m1, v1 = aff7[i]
        if v1 == 0 or v1 == care5: continue
        for j in range(i + 1, len(aff7)):
            m2, v2 = aff7[j]
            if v2 == 0 or v2 == care5: continue
            p = v1 & v2
            if p not in seen7 and gf2_solve(cur_h1, p, care5) is None:
                seen7.add(p); p7_list.append((p, m1, m2))
    hits_clean4 = []
    for pv, m1, m2 in p7_list:
        r = one_and_solve(cur_h1 + [pv], h0x_p, care5)
        if r is not None:
            hits_clean4.append((m1, m2, r))
            if len(hits_clean4) >= 10: break
    print(f"  PEAK-3-WIRE 4-AND (g1->h1_sat, erase g1; g3->h0^h2, erase g3) HITS: {len(hits_clean4)}!!")
    for m1, m2, (mL, bm, am) in hits_clean4[:6]:
        print(f"    g3 = {fmt5(m1,['h1s'])} & {fmt5(m2,['h1s'])}")
        print(f"    h0x = {fmt5(am,['h1s','g3'])} ^ ({fmt5(mL,['h1s','g3'])} & {fmt5(bm,['h1s','g3'])})")

    # ALSO check if h0x ALONE has a 3-AND solution (without h1s) or 4-AND sharing g1,g2!
    if not hits_clean4:
        print("  Checking 4-AND with g1 still live (peak 4 wires)...")
        hits_4live = []
        for pv, m1, m2, g2, r1 in h1s_2[:10]:
            cur8 = base6 + [pv, g2]
            for p3v, n1, n2 in p5:
                r0 = one_and_solve(cur8 + [p3v], h0x_p, care5)
                if r0 is not None:
                    hits_4live.append((m1, m2, r1, n1, n2, r0))
                    break
            if len(hits_4live) >= 5: break
        print(f"  4-AND (g1 live) hits: {len(hits_4live)}")
        for x in hits_4live[:3]:
            print("   ", x)

    # Check L=6 (A5[0..4], c2) without c1!
    print("\n=== L=6 (j61_L6_h6_4q2and_Hge0_cap60) CHECK q_hi3 = q >> 3 ON (A5[0..4], c2) [NO c1, NO c0, NO s!] ===")
    H6 = np.load(CURVE / "H_j61_L6_h6_4q2and_Hge0_cap60.npy")
    T6 = p7 >> 6; L6 = p7 & 63
    h6 = H6[T6 + 8192]; q6 = (L6 + h6) >> 6; T6n = T6 + q6
    M6 = np.where(T6 < 0, ~T6, T6); M6n = np.where(T6n < 0, ~T6n, T6n)
    A5o, A5n = M6 >> 8, M6n >> 8
    c2_6 = (q6 >> 2) & 1; c1_6 = (q6 >> 1) & 1
    q3_6 = q6 >> 3  # 0..8
    for lbl, kk, vv in [
        ("(A5, c2) -> q>>3", np.r_[(A5o<<1)|c2_6, (A5n<<1)|c2_6], np.r_[q3_6, q3_6]),
        ("(A5, c2) -> (q>>3) sat7", np.r_[(A5o<<1)|c2_6, (A5n<<1)|c2_6], np.r_[np.minimum(q3_6, 7), np.minimum(q3_6, 7)]),
        ("(A5, c1, c2) -> q>>3", np.r_[(A5o<<2)|(c2_6<<1)|c1_6, (A5n<<2)|(c2_6<<1)|c1_6], np.r_[q3_6, q3_6]),
    ]:
        o = np.argsort(kk, kind="mergesort")
        conf = int(np.sum((kk[o[1:]] == kk[o[:-1]]) & (vv[o[1:]] != vv[o[:-1]])))
        print(f"  L=6 {lbl}: conflicts={conf}")

if __name__ == "__main__":
    main()
