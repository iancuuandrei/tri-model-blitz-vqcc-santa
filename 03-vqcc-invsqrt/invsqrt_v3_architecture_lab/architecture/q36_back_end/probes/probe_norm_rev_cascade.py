# SPDX-License-Identifier: Apache-2.0
"""Fast structural probe of Reverse NORM:
  1. Check EVERY single HMR erasure cost in skip's own norm_root.py (2.75 T for p6,p5,p4,p2)
     to see if reordering / postponing 1-2 more switches / adding aux records cuts 2.75 T -> <= 1.75 T!
  2. Search across diverse U5 (1.0 T), U6 (2.0 T), U7_std (3.0 T) mod-2-split AND non-mod-2 routes
     for ANY route with build_U + HMR < 5.75 T (skip's baseline)!
  3. Also check if U5/U6/U7 reverse shift can beat 17 swaps on even OR odd lane via 2-stage LNS!
"""
import os, sys, time
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

NEON_NORM = Path(__file__).resolve().parents[2] / "neon58_norm"
sys.path.insert(0, str(NEON_NORM))

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

f0 = mask_of(lambda k: k & 1)
f1 = mask_of(lambda k: (k >> 1) & 1)
f2 = mask_of(lambda k: (k >> 2) & 1)
f3 = mask_of(lambda k: (k >> 3) & 1)
P10 = {j: mask_of(lambda k, j=j: int(k >= j)) for j in range(1, 10)}
one_10 = 0x3FF

U5     = [f0, f1, f2, f3, f1 & f2]
U6_a   = [f0, f1, f2, f3, f1 & f2, f0 & f1]
U6_b   = [f0, f1, f2, f3, f1 & f2, f0 & f2]
U6_c   = [f0, f1, f2, f3, f1 & f2, f0 & f1 & f2]
U7_std = [f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]

def sym_diffs_lane(rt):
    sw_sym = [[0]*10 for _ in range(len(rt))]
    for k in range(10):
        st = [0]*k + [1 << i for i in range(11 - k)]
        for i in range(len(rt)-1, -1, -1):
            a, b, m = rt[i]
            if (m >> k) & 1:
                sw_sym[i][k] = st[a] ^ st[b]
                st[a], st[b] = st[b], st[a]
    x_sym = [[(1 << p) if p < 11 - k else 0 for k in range(10)] for p in range(11)]
    return x_sym, sw_sym

def cascade_closure_sym(rt_e, rt_o, b10_list):
    ex, es = sym_diffs_lane(rt_e)
    ox, os_ = sym_diffs_lane(rt_o)
    active = 0
    for k in range(10):
        for b in range(22):
            if (b // 2) < 11 - k:
                active |= (1 << (22*k + b))
    def encode_lane(sym_list, lane):
        out = []
        for col in sym_list:
            v = 0
            for k in range(10):
                for p in range(11):
                    if (col[k] >> p) & 1:
                        v |= (1 << (22*k + 2*p + lane))
            out.append(v & active)
        return out
    X_enc = encode_lane(ex, 0) + encode_lane(ox, 1)
    SW_enc = encode_lane(es, 0) + encode_lane(os_, 1)
    def mul_p(p10, vec220):
        res = 0
        for k in range(10):
            if (p10 >> k) & 1:
                res |= (vec220 & (0x3FFFFF << (22*k)))
        return res & active

    S_vecs = []
    S_piv = {}
    target_piv = {}
    def add_target(v):
        while v:
            p = v.bit_length() - 1
            if p not in target_piv: target_piv[p] = v; return
            v ^= target_piv[p]
    for w in X_enc:
        for p10 in b10_list:
            add_target(mul_p(p10, w))

    for depth in range(10):
        rems = []
        for w in SW_enc:
            v = w
            for p in sorted(target_piv.keys(), reverse=True):
                if (v >> p) & 1:
                    v ^= target_piv[p]
            rems.append(v)
        piv = {}
        new_masks = []
        for i, r in enumerate(rems):
            x = r; mm = 1 << i
            while x:
                p = x.bit_length() - 1
                if p not in piv: piv[p] = (x, mm); break
                a, b = piv[p]; x ^= a; mm ^= b
            else:
                new_masks.append(mm)
        added = 0
        for mm in new_masks:
            v = 0
            for i in range(len(SW_enc)):
                if (mm >> i) & 1: v ^= SW_enc[i]
            t = v
            while t:
                p = t.bit_length() - 1
                if p not in S_piv:
                    S_piv[p] = t
                    S_vecs.append((v, mm, depth))
                    for p10 in b10_list:
                        add_target(mul_p(p10, v))
                    added += 1
                    break
                t ^= S_piv[p]
        if added == 0:
            break
    return S_vecs

def make_ds(seed=77, per_k=400):
    rng = np.random.default_rng(seed)
    xs_list = [np.arange(1, 256, dtype=np.int64)]
    for k in range(0, 7):
        lo = 1 << (20 - 2*k); hi = min(3133453, 1 << (22 - 2*k))
        xs_list.append(rng.integers(lo, hi, size=per_k, dtype=np.int64))
    xs = np.unique(np.concatenate(xs_list))
    ki = np.array([9 if xv <= 15 else (22 - int(xv).bit_length()) // 2 for xv in xs], dtype=np.int64)
    Xin = np.array([((xs << (2*ki)) >> b) & 1 for b in range(22)], dtype=np.uint8)
    Xout = np.array([(xs >> b) & 1 for b in range(22)], dtype=np.uint8)
    Pb = {j: (ki >= j).astype(np.uint8) for j in range(1, 10)}
    return xs, ki, Xin, Xout, Pb

xs, ki, Xin, Xout, Pb = make_ds()
N = len(xs)

def pack(a):
    return int.from_bytes(np.packbits(a, bitorder='little'), 'little')

def run_lane(rt, lane):
    cur = Xin.copy()
    diffs = [None]*len(rt)
    for i in range(len(rt)-1, -1, -1):
        a, b, m = rt[i]
        c = ((m >> ki) & 1).astype(np.uint8)
        ya, yb = 2*a + lane, 2*b + lane
        d = c & (cur[ya] ^ cur[yb])
        diffs[i] = d; cur[ya] ^= d; cur[yb] ^= d
    for p in range(11):
        assert np.array_equal(cur[2*p+lane], Xout[2*p+lane])
    return diffs

def is_deg2(pvecs, aux_vecs, target):
    base = pvecs + [Xout[b] for b in range(22)] + aux_vecs
    m = len(base)
    pk = [pack(v) for v in base]
    one = (1 << N) - 1
    bas = {}
    def add(w):
        while w:
            p = w.bit_length() - 1
            if p not in bas: bas[p] = w; return
            w ^= bas[p]
    add(one)
    for w in pk: add(w)
    for i in range(m):
        for j in range(i+1, m):
            add(pk[i] & pk[j])
    z = pack(target)
    while z:
        p = z.bit_length() - 1
        if p not in bas: return False
        z ^= bas[p]
    return True

def main():
    t0 = time.time()
    # First check ALL valid 5-swap L=5 and 7-swap L=6 routes in U7_std using DIFFERENT mod-2 pairings!
    # Wait: in fusion36, fus_r0 uses m2_0 = [(0,7),(2,5),(4,3),(6,1),(8,9)] (with 8,9 mask f0^f0&f2!),
    # and fus_r1 uses m2_1 = [(2,1),(4,5),(6,9),(8,7),(10,3)] (with 2,1 and 4,5 custom masks!).
    # Wait: WHAT IF WE ALSO ALLOW POSTPONING SWITCHES WITH P1 (like switch (8,9) in fus_r0)??
    # In cascade_closure_sym, we ALREADY include P1 in b10_list! Wait: let's check what happens on fus_r0, fus_r1
    # when we ALSO include ALL 2-stage switch diffs (including postponed switches) AND check why P6 failed!
    def to_mask(inds, U):
        m = 0
        for j in inds: m ^= U[j]
        return m
    fus_r0 = [(a, b, to_mask(inds, U7_std)) for a, b, inds in [
        (0, 7, [0]), (2, 5, [0]), (4, 3, [0]), (6, 1, [0]), (8, 9, [0, 5]),
        (0, 4, [2]), (0, 8, [0, 1, 2, 3, 4, 5]), (0, 10, [0, 1, 4, 5]),
        (2, 6, [0, 1, 2]), (2, 8, [1]), (2, 10, [2, 3, 4, 6]), (4, 6, [1]),
        (1, 3, [0, 1]), (5, 7, [0, 1]), (1, 5, [0, 1, 2]), (1, 9, [1, 2, 3, 6]), (3, 7, [0, 2]),
    ]]
    fus_r1 = [(a, b, to_mask(inds, U7_std)) for a, b, inds in [
        (7, 3, [2, 4]), (9, 1, [1, 2, 3, 6]), (9, 5, [0, 1, 2, 4]), (5, 3, [0, 1]), (9, 7, [1]),
        (4, 0, [1, 2]), (6, 2, [2]), (4, 2, [1]), (8, 0, [1, 2, 3, 6]), (8, 6, [0, 1]),
        (10, 0, [0, 1, 5, 6]), (10, 2, [0, 2, 3]),
        (2, 1, [0, 5]), (4, 5, [0, 6]), (6, 9, [0]), (8, 7, [0]), (10, 3, [0]),
    ]]
    # Check what happens in fus_r0, fus_r1 if we check P2, P3, P4, Q5, P6, Q7, P8, Q9!
    ed0 = run_lane(fus_r0, 0); od1 = run_lane(fus_r1, 1)
    Q5_10 = P10[5]^P10[3]; Q7_10 = P10[7]^P10[3]; Q9_10 = P10[9]^P10[3]
    Q5_b = Pb[5]^Pb[3]; Q7_b = Pb[7]^Pb[3]; Q9_b = Pb[9]^Pb[3]
    print("=== 1. Exact cascade hits on skip's fus_r0, fus_r1 ===", flush=True)
    for nm, b10, pvecs, tgt in [
        ("Q9 @ 1,2,4,Q5,6,Q7,8", [one_10,P10[1],P10[2],P10[4],Q5_10,P10[6],Q7_10,P10[8]], [Pb[1],Pb[2],Pb[4],Q5_b,Pb[6],Q7_b,Pb[8]], Q9_b),
        ("P8 @ 1,2,4,Q5,6,Q7",   [one_10,P10[1],P10[2],P10[4],Q5_10,P10[6],Q7_10],        [Pb[1],Pb[2],Pb[4],Q5_b,Pb[6],Q7_b],        Pb[8]),
        ("Q7 @ 1,2,4,Q5,6",      [one_10,P10[1],P10[2],P10[4],Q5_10,P10[6]],              [Pb[1],Pb[2],Pb[4],Q5_b,Pb[6]],              Q7_b),
        ("P6 @ 1,2,4,Q5",        [one_10,P10[1],P10[2],P10[4],Q5_10],                     [Pb[1],Pb[2],Pb[4],Q5_b],                    Pb[6]),
        ("P6 @ 1,2,3,4,5 (with P3!)", [one_10,P10[1],P10[2],P10[3],P10[4],P10[5]],        [Pb[1],Pb[2],Pb[3],Pb[4],Pb[5]],             Pb[6]),
        ("P5 @ 1,2,3,4 (with P3!)",   [one_10,P10[1],P10[2],P10[3],P10[4]],               [Pb[1],Pb[2],Pb[3],Pb[4]],                   Pb[5]),
        ("P4 @ 1,2,3 (with P3!)",     [one_10,P10[1],P10[2],P10[3]],                      [Pb[1],Pb[2],Pb[3]],                         Pb[4]),
        ("P2 @ 1",               [one_10,P10[1]],                                         [Pb[1]],                                     Pb[2]),
    ]:
        Sv = cascade_closure_sym(fus_r0, fus_r1, b10)
        av = [np.bitwise_xor.reduce([ed0[i] if i<17 else od1[i-17] for i in range(34) if (mm>>i)&1]) for _, mm, _ in Sv]
        ok = is_deg2(pvecs, av, tgt)
        print(f"  {nm:28s}: |S*|={len(Sv):2d} -> deg2={ok}", flush=True)

    # 2. CHECK DIFFERENT PAIRINGS FOR U7_std (e.g. BOTH lanes using fus_r0, BOTH using fus_r1, flipped, shifted mod-2!)
    # AND check if P6, P5, P4, P2 become deg2 on ANY (r0, r1) pair!
    print("\n=== 2. Check flipped / mirrored / diverse U7_std (r0, r1) pairs ===", flush=True)
    def flip_rt(rt):
        # Time & wire reversal: (a,b,m) -> (10-b, 10-a, m) in reversed order!
        return [(10 - b, 10 - a, m) for a, b, m in reversed(rt)]

    # Generate 20 distinct U7_std routes from hunt_sub575!
    from hunt_sub575 import solve_sub, dual_checks, build_rt
    cands = [("fus0", fus_r0), ("fus1", fus_r1), ("fus0_F", flip_rt(fus_r0)), ("fus1_F", flip_rt(fus_r1))]
    _, chk7 = dual_checks(U7_std)
    # Try 3 different mod-2 pairings!
    m2_list = [
        ("std", [(0,1,f0),(2,3,f0),(4,5,f0),(6,7,f0),(8,9,f0)]),
        ("rev", [(0,9,f0),(2,7,f0),(4,5,f0),(6,3,f0),(8,1,f0)]),
        ("sh1", [(1,2,f0),(3,4,f0),(5,6,f0),(7,8,f0),(9,10,f0)]),
    ]
    for mnm, m2 in m2_list:
        r6 = {}; r5 = {}
        ok_m2 = True
        for k in range(1, 10):
            st = list(range(11 - k)) + [None] * k
            for a, b, m in m2:
                if (m >> k) & 1: st[a], st[b] = st[b], st[a]
            # Check parity preservation
            e_map = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
            o_map = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
            if any(((v + k) % 2) != (p % 2) for p, v in enumerate(st) if v is not None):
                ok_m2 = False; break
            r6[k] = e_map; r5[k] = o_map
        if not ok_m2:
            continue
        s5 = solve_sub(5, r5, 3, 5, chk7, max_sols=4)
        s6 = solve_sub(6, r6, 3, 7, chk7, max_sols=4)
        print(f"  m2={mnm}: |s5|={len(s5)}, |s6|={len(s6)}", flush=True)
        for i5 in range(min(2, len(s5))):
            for i6 in range(min(2, len(s6))):
                rt = build_rt(m2, s5[i5], s6[i6], False)
                cands.append((f"{mnm}_{i5}_{i6}", rt))
                cands.append((f"{mnm}_{i5}_{i6}_F", flip_rt(rt)))

    # Screen all pairs (re, ro) for hitting Q9, P8, Q7, P6, Q5, P4, P2!
    # Wait: even faster — for a single candidate route, check which classes k in {8,7,6,5,4,3,2,1} have
    # an even/odd leading-bit witness in S*!
    # Even simpler: test (c_e, c_o) pairs on P6, Q5, P4, P2!
    b_P6 = [one_10, P10[1], P10[2], P10[4], Q5_10]
    p_P6 = [Pb[1], Pb[2], Pb[4], Q5_b]
    b_P5 = [one_10, P10[1], P10[2], P10[4]]
    p_P5 = [Pb[1], Pb[2], Pb[4]]
    b_P4 = [one_10, P10[1], P10[2]]
    p_P4 = [Pb[1], Pb[2]]
    b_P2 = [one_10, P10[1]]
    p_P2 = [Pb[1]]
    b_Q7 = [one_10, P10[1], P10[2], P10[4], Q5_10, P10[6]]
    p_Q7 = [Pb[1], Pb[2], Pb[4], Q5_b, Pb[6]]
    b_P8 = [one_10, P10[1], P10[2], P10[4], Q5_10, P10[6], Q7_10]
    p_P8 = [Pb[1], Pb[2], Pb[4], Q5_b, Pb[6], Q7_b]
    b_Q9 = [one_10, P10[1], P10[2], P10[4], Q5_10, P10[6], Q7_10, P10[8]]
    p_Q9 = [Pb[1], Pb[2], Pb[4], Q5_b, Pb[6], Q7_b, Pb[8]]

    # Precompute lane diffs
    c_diffs_e = {nm: run_lane(rt, 0) for nm, rt in cands}
    c_diffs_o = {nm: run_lane(rt, 1) for nm, rt in cands}

    best_hits = []
    for nme, rte in cands:
        for nmo, rto in cands:
            ed, od = c_diffs_e[nme], c_diffs_o[nmo]
            hits = []
            for label, b10, pv, tgt in [
                ("Q9", b_Q9, p_Q9, Q9_b), ("P8", b_P8, p_P8, Pb[8]), ("Q7", b_Q7, p_Q7, Q7_b),
                ("P6", b_P6, p_P6, Pb[6]), ("Q5", b_P5, p_P5, Q5_b), ("P4", b_P4, p_P4, Pb[4]),
                ("P3", b_P4, p_P4, Pb[3]), ("P2", b_P2, p_P2, Pb[2]),
            ]:
                Sv = cascade_closure_sym(rte, rto, b10)
                av = [np.bitwise_xor.reduce([ed[i] if i<17 else od[i-17] for i in range(34) if (mm>>i)&1]) for _, mm, _ in Sv]
                if is_deg2(pv, av, tgt):
                    hits.append(label)
            if len(hits) >= 4 or any(h in hits for h in ("P6", "Q5", "P4", "P2")):
                best_hits.append((len(hits), nme, nmo, hits))
    best_hits.sort(reverse=True)
    print(f"  Found {len(best_hits)} pairs with >=4 hits or low-class hit! Top 15:", flush=True)
    for cnt, nme, nmo, hits in best_hits[:15]:
        print(f"    ({nme:14s}, {nmo:14s}): {cnt} hits -> {hits}", flush=True)
    print(f"Done in {time.time()-t0:.2f}s", flush=True)

if __name__ == "__main__":
    main()
